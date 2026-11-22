import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from platform_fixtures import published
from pathlib import Path

from axl.cli import command, options
from axl.dataset import load, save
from axl.ir import Fault
from examples.external_tiny import TinyDecoder, batch, torch

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


def call(*args):
    return command(options(list(map(str,args))))


def fresh(*args):
    proc = subprocess.run([sys.executable,"-m","axl",*map(str,args)],cwd=ROOT,capture_output=True,text=True)
    if proc.returncode:
        raise AssertionError(proc.stderr)
    return json.loads(proc.stdout)


def unpack(item):
    return torch.tensor(item["data"],dtype=torch.float64).reshape(item["shape"])


class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for name in ("tiny_lora.axl","tiny_core.axl","tiny.imported.model.json","tiny.train.txt",
                     "tiny.lora.validation.txt","tiny.pytorch.logits.json"):
            shutil.copyfile(EX/name,self.folder/name)
        self.src = self.folder/"tiny_lora.axl"
        self.base = self.folder/"tiny.imported.model.json"
        self.zero = self.folder/"tiny.zero.adapter.json"
        self.short = self.folder/"tiny.short.adapter.json"
        self.ck = self.folder/"state.json"
        self.inp = self.folder/"inputs.json"
        self.inp.write_text('{"tokens":[[256,65,66]]}')
        self.predict = ["predict",self.src,"--model",self.base,"--entry","Tiny.forward","--inputs",self.inp]
        torch.set_num_threads(1)

    def build(self,out,steps,*extra):
        return call("build",self.src,"--adapter-out",out,"--max-steps",steps,*extra)

    def test_zero_and_all_base_logits(self):
        self.build(self.zero,0)
        plan = call("inspect",self.src)["adapters"]["task_delta"]
        self.assertEqual((plan["rank"],plan["scale"],plan["trainable_count"]), (2,1,64))
        verify = call("test",self.src,"--case","initial_logits")
        self.assertTrue(verify["passed"],verify)
        self.assertEqual(verify["tests"][0]["assertions"][0]["elements"],2590)
        for row in json.loads((EX/"tiny.pytorch.logits.json").read_bytes())["cases"]:
            self.inp.write_text(json.dumps(row["inputs"]))
            self.assertEqual(call(*self.predict)["result"],call(*self.predict,"--adapter",self.zero)["result"])

    def oracle(self,alpha):
        # Independent nn.Linear orientation and PyTorch optimizer against AXL's typed decoder.
        original = self.base.read_bytes()
        self.src.write_text(self.src.read_text().replace("alpha 2",f"alpha {alpha}"))
        self.build(self.zero,0)
        zero = load(self.zero,"axl-adapter-1")
        params = {name:unpack(value).requires_grad_() for name,value in zero["factors"].items()}
        model = TinyDecoder().double().eval().requires_grad_(False)
        model.load_state_dict(torch.load(EX/"external_tiny.pt",weights_only=True,map_location="cpu"))
        x,y = batch(["BAB","CDC"],16)
        def reference_logits(ids):
            weights = {}
            for short,layer in [("q","query"),("v","value")]:
                a,b = [params[f"p.block.{short}.{k}"] for k in ("A","B")]
                weight = getattr(model.block,layer).weight
                weights[f"block.{layer}.weight"] = weight + (alpha/2) * (b.T @ a.T)
            return torch.func.functional_call(model,weights,(ids,))
        logits = reference_logits(x)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten())
        opt = torch.optim.SGD(params.values(),lr=.2,momentum=.8)
        loss.backward()
        state = self.build(self.short,1,"--checkpoint",self.ck)
        first_velocity = load(self.ck,"axl-fit-1")["velocity"]
        gradient_error = 0.
        for key,t in params.items():
            grad = unpack(first_velocity[key])
            torch.testing.assert_close(grad,t.grad,atol=1e-12,rtol=1e-12)
            gradient_error = max(gradient_error,(grad-t.grad).abs().max().item())
            self.assertEqual(grad.count_nonzero().item()==0,key.endswith(".A"))
        opt.step()
        updated = load(self.short,"axl-adapter-1")
        self.assertEqual(set(updated),{"name","base_digest","contract","environment","step","factors"})
        for key,t in params.items():
            torch.testing.assert_close(unpack(updated["factors"][key]),t,atol=1e-12,rtol=1e-12)
        expected = reference_logits(x).detach()
        self.inp.write_text(json.dumps({"tokens":x.tolist()}))
        actual = torch.tensor(call(*self.predict,"--adapter",self.short)["result"],dtype=torch.float64)
        torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
        after = torch.nn.functional.cross_entropy(expected.flatten(0,1),y.flatten()).item()
        self.assertAlmostEqual(state["metrics"][0]["training_loss"],after,places=12)
        self.assertEqual(self.base.read_bytes(),original)
        print(json.dumps(dict(alpha=alpha,initial_loss=loss.item(),first_loss=after,
                              max_gradient_error=gradient_error,max_logit_error=(actual-expected).abs().max().item())))

    def test_independent_pytorch_step(self):
        self.oracle(2)

    def test_nonunit_scaling(self):
        self.oracle(3.5)

    def test_training_and_retention(self):
        self.build(self.zero,0)
        self.assertEqual(load(self.zero,"axl-adapter-1")["step"],0)
        result = self.build(self.short,80)
        metrics = result["metrics"]
        self.assertLess(metrics[-1]["training_loss"],metrics[0]["training_loss"])
        published(self,self.short,EX/self.short.name,"axl-adapter-1")
        published(self,self.zero,EX/self.zero.name,"axl-adapter-1")
        case = call("compare",self.src,"--case","adaptation")["tasks"]["completions"]
        self.assertEqual((case["parent_correct"],case["total"]),(1,2))
        self.assertEqual(case["children"]["short"],dict(correct=1,gained=[1],lost=[2]))
        standalone = call("evaluate",self.src,"--case","completions","--adapter",self.short)
        self.assertEqual((standalone["correct"],standalone["failed_rows"]),(1,[2]))
        print(json.dumps(dict(steps=result["step"],final_training_loss=metrics[-1]["training_loss"],
                              final_validation_loss=metrics[-1]["validation_loss"],gained=[1],lost=[2])))

    def test_fresh_process_reload_resume(self):
        self.build(self.short,3,"--checkpoint",self.ck)
        self.assertEqual(fresh(*self.predict,"--adapter",self.short),call(*self.predict,"--adapter",self.short))
        resumed = self.folder/"resumed.adapter.json"
        resumed_ck = self.folder/"resumed.ckpt"
        fresh("build",self.src,"--resume",self.ck,"--adapter-out",resumed,"--checkpoint",resumed_ck,"--max-steps",1)
        self.build(self.short,4,"--checkpoint",self.ck)
        self.assertEqual(self.short.read_bytes(),resumed.read_bytes())
        self.assertEqual(self.ck.read_bytes(),resumed_ck.read_bytes())

    def test_mismatch_and_artifact_guards(self):
        self.build(self.short,1,"--checkpoint",self.ck)
        original = self.base.read_bytes()
        with self.assertRaises(Fault) as err:
            self.build(self.base,1)
        self.assertEqual(err.exception.data["code"],"E-ARTIFACT")
        self.assertEqual(original,self.base.read_bytes())
        base = load(self.base,"axl-model-2")
        base["step"] += 1
        save(self.base,"axl-model-2",base)
        with self.assertRaises(Fault) as err:
            call(*self.predict,"--adapter",self.short)
        self.assertEqual(err.exception.data["code"],"E-ADAPTER-BASE")
        with self.assertRaises(Fault) as err:
            self.build(self.short,1,"--resume",self.ck)
        self.assertEqual(err.exception.data["code"],"E-CHECKPOINT")
        self.base.write_bytes(original)
        payload = load(self.short,"axl-adapter-1")
        payload["factors"]["p.block.q.A"]["shape"] = [2,8]
        save(self.short,"axl-adapter-1",payload)
        with self.assertRaises(Fault) as err:
            call(*self.predict,"--adapter",self.short)
        self.assertEqual(err.exception.data["code"],"E-ADAPTER")

    def test_declaration_errors(self):
        original = self.src.read_text()
        for old,new in [("rank 2","rank 9"),("alpha 2","alpha 0"),("p.block.v","p.block.q"),
                        ("p.block.v","p.block.attn_scale"),("from_model \"tiny.imported.model.json\"","parameters native"),
                        ("adapter task_delta\n","adapter task_delta trainable [p.*]\n")]:
            self.src.write_text(original.replace(old,new))
            with self.subTest(new=new),self.assertRaises(Fault) as err:
                call("check",self.src)
            self.assertEqual(err.exception.data["code"],"E-ADAPTER")

    def test_rectangular_target_and_changed_source(self):
        self.src.write_text(self.src.read_text().replace("p.block.q, p.block.v","p.block.up").replace("rank 2","rank 3"))
        self.build(self.short,2)
        payload = load(self.short,"axl-adapter-1")
        shapes = {key:v["shape"] for key,v in payload["factors"].items()}
        self.assertEqual(shapes,{"p.block.up.A":[8,3],"p.block.up.B":[3,16]})
        self.assertNotEqual(call(*self.predict,"--adapter",self.short)["result"],call(*self.predict)["result"])
        self.src.write_text(self.src.read_text().replace("alpha 2","alpha 4"))
        with self.assertRaises(Fault) as err:
            call(*self.predict,"--adapter",self.short)
        self.assertEqual(err.exception.data["code"],"E-ADAPTER")
