import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

from axl.backend_verify import compare
from axl.dataset import load, save
from axl.ir import Fault

from axl.cli import command, options
from axl.portable_init import initial_values
from axl.runtime import initialize, load_torch

EX = Path(__file__).resolve().parents[1] / "examples"


def call(*args):
    return command(options(list(map(str,args))))


class PortableXorTests(unittest.TestCase):
    def test_unchanged_recipe(self):
        run = call("verify",EX/"xor_classifier.axl","--recipe","classify","--backends","stdlib-cpu","torch-cpu")
        self.assertEqual((run["selected_epoch"],run["model_step"],run["stop_step"]), (16,16,46))
        self.assertEqual([row.index(max(row)) for row in run["predictions"]], [0,1,1,0])
        self.assertEqual(run["first_update"]["learning_rates"], {"p.input":.05,"p.bias":.05,"p.head":.05*.75})
        self.assertTrue(run["fresh_process_resume"])

    def test_xavier_stream_across_twist(self):
        for seed in (42,43,2**64-1):
            spec = dict(init="xavier_uniform",seed=seed)
            actual = initial_values((33,13),spec)
            expected = initialize("w",(33,13),spec,load_torch()).flatten().tolist()
            self.assertLessEqual(max(abs(x-y) for x,y in zip(actual,expected)),2e-16)

    def test_shared_acceptance(self):
        report = call("verify",EX/"thermostat/model.axl","--recipe","regulate","--case","unseen_actions",
                      "--prediction-entry","choose_action","--backends","torch-cpu","stdlib-cpu")
        self.assertEqual(report["test_case"],"unseen_actions")
        self.assertTrue(report["passed"])

    def test_shared_operands_and_zero_relu(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/"shared.axl"
            src.write_text("module trial.shared @v0_2\n"
                "fn inner(x:Tensor[3;f64]) { return x*x }\n"
                "fn loss(w:Tensor[3;f64]) { return tensor_to_scalar(sum_all(inner(w)+relu(w))) }")
            inp=Path(tmp)/"in.json"
            inp.write_text('{"w":[-2,0,3]}')
            args = ["train",src,"--inputs",inp,"--entry","loss","--trainable","w","--lr",".1","--target","stdlib-cpu"]
            before = call(*args,"--gradient-mode","forward")
            after = call(*args,"--gradient-mode","reverse")
            self.assertEqual(after["steps"][0]["gradients"]["w"],[-4.,0.,7.])
            self.assertEqual(before,after)

    def test_gradient_modes_agree_and_selected_weights_are_validated(self):
        with TemporaryDirectory() as tmp:
            ck = Path(tmp)/"restart.json"
            model = Path(tmp)/"trained.json"
            args = ["build", EX/"xor_classifier.axl","--target","stdlib-cpu","--model-out",model,
                    "--max-steps","3","--audit-updates"]
            a = call(*args,"--gradient-mode","forward")
            b = call(*args,"--checkpoint",ck)
            compare(a["updates"],b["updates"],SimpleNamespace(atol=1e-12,rtol=1e-12),"gradient modes")
            kind = "axl-stdlib-recipe-adamw-1"
            state = load(ck,kind)
            state["selection"]["weights"]["p.input"] = {"init":"zeros"}
            save(ck,kind,state)
            with self.assertRaises(Fault) as failure:
                call(*args,"--resume",ck)
            self.assertEqual(failure.exception.data["code"],"E-CHECKPOINT")

    def test_all_static_blockers(self):
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/"blocked.axl"
            src.write_text((EX/"xor_classifier.axl").read_text().replace("lr 0.05","clip_norm 1\n    accumulate 2 lr 0.05"))
            target=Path(tmp)/"target.json"
            target.write_text(json.dumps({"backend":"stdlib-cpu","without":["forward:relu","backward:matmul"]}))
            run=call("plan",src,"--target",target)
            blocked={b["capability"]:b["location"] for b in run["blockers"]}
            self.assertEqual(set(blocked),{"recipe:accumulate","recipe:clip_norm","forward:relu","backward:matmul"})
            lines=src.read_text().splitlines()
            for cap, token in (("recipe:clip_norm","clip_norm"),("recipe:accumulate","accumulate"),("forward:relu","relu")):
                loc=blocked[cap]
                self.assertTrue(lines[loc["line"]-1][loc["column"]-1:].startswith(token))
