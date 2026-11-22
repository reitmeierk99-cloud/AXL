"""Public entry points and independent numerical checks for standalone LoRA weights."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from platform_fixtures import published
from unittest.mock import patch

from axl.cli import command, digest, options
from axl.dataset import load, save
from axl.ir import Fault
from examples.external_tiny import TinyDecoder, torch

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


def call(*args):
    return command(options(list(map(str,args))))


def leaves(fields, prefix=""):
    for name, value in fields.items():
        path = f"{prefix}.{name}" if prefix else name
        if "data" in value:
            yield path, value
        else:
            yield from leaves(value,path)


def unpack(raw):
    return torch.tensor(raw["data"],dtype=torch.float64).reshape(raw["shape"])


class MergeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        for name in ("tiny_core.axl","tiny_lora.axl","tiny_standalone.axl","tiny.imported.model.json",
                     "tiny.short.adapter.json","tiny.zero.adapter.json","tiny.merge.inputs.json",
                     "tiny.train.txt","tiny.lora.validation.txt"):
            shutil.copyfile(EX/name,self.dir/name)
        self.src = self.dir/"tiny_lora.axl"
        self.base = self.dir/"tiny.imported.model.json"
        self.adapter = self.dir/"tiny.short.adapter.json"
        self.out = self.dir/"tiny.short.merged.model.json"
        self.fixture = self.dir/"tiny.merge.inputs.json"
        torch.set_num_threads(1)

    def merge(self,*args):
        return call("merge",self.src,"--case","short_model","--out",self.out,*args)

    def test_payload_receipt_and_dirty_targets(self):
        original = (self.base.read_bytes(),self.adapter.read_bytes())
        base = load(self.base,"axl-model-2")
        receipt = self.merge()
        self.assertEqual(receipt["verification"]["elements"],1554)
        self.assertEqual(receipt["verification"]["max_abs_error"],0.)
        published(self,self.out,EX/self.out.name,"axl-model-2")
        self.assertEqual(receipt,self.merge())
        merged = load(self.out,"axl-model-2")
        self.assertEqual(receipt["model_digest"],digest(merged))
        self.assertEqual(merged["lineage"]["parent_digest"],digest(base))
        self.assertEqual(merged["lineage"]["adapter_digest"],digest(load(self.adapter,"axl-adapter-1")))
        self.assertEqual(merged["step"],80)
        for field in ("identity","roots","text_contract","environment"):
            self.assertEqual(base[field],merged[field])
        before,after = [dict(leaves(m["parameters"])) for m in (base,merged)]
        self.assertEqual(before.keys(),after.keys())
        self.assertEqual({k for k in before if before[k]!=after[k]},{"p.block.q","p.block.v"})
        self.assertEqual((self.base.read_bytes(),self.adapter.read_bytes()),original)
        zero = self.merge("--adapter",self.dir/"tiny.zero.adapter.json")
        self.assertTrue(zero["verification"]["exact"])
        self.assertEqual(load(self.out,"axl-model-2")["parameters"],base["parameters"])

    def test_independent_pytorch_and_attached_logits(self):
        self.merge()
        model = TinyDecoder().double().eval()
        model.load_state_dict(torch.load(EX/"external_tiny.pt",map_location="cpu",weights_only=True))
        adapter = load(self.adapter,"axl-adapter-1")
        merged = dict(leaves(load(self.out,"axl-model-2")["parameters"]))
        with torch.no_grad():
            for path,layer in [("p.block.q",model.block.query),("p.block.v",model.block.value)]:
                a,b = [unpack(adapter["factors"][path+"."+k]) for k in ("A","B")]
                layer.weight.add_(b.T @ a.T,alpha=adapter["contract"]["alpha"]/adapter["contract"]["rank"])
                torch.testing.assert_close(layer.weight.T,unpack(merged[path]),atol=1e-12,rtol=1e-12)
            total,maximum = 0,0.
            for record in json.loads((EX/"tiny.pytorch.logits.json").read_bytes())["cases"]:
                args = record["inputs"]
                self.fixture.write_text(json.dumps(args))
                cmd = ["predict", self.src,"--entry","Tiny.forward","--inputs",self.fixture]
                attached = call(*cmd,"--model",self.base,"--adapter",self.adapter)["result"]
                standalone = call(*cmd,"--model",self.out)["result"]
                self.assertEqual(attached,standalone)
                gold = model(torch.tensor(args["tokens"]))
                actual = torch.tensor(standalone,dtype=torch.float64)
                torch.testing.assert_close(actual,gold,atol=1e-12,rtol=1e-12)
                maximum = max(maximum,(actual-gold).abs().max().item())
                total += actual.numel()
        self.assertEqual(total,2590)
        print(json.dumps(dict(logits=total,attached_max_abs_error=0.,pytorch_max_abs_error=maximum)))

    def test_fresh_process_standalone(self):
        self.merge()
        expected = [call("generate",self.src,"--adapter",self.adapter,"--prompt",prompt)
                    for prompt in ("AB","B","CD","")]
        self.base.unlink()
        self.adapter.unlink()
        self.src.unlink()
        deployment = self.dir/"deployment"
        deployment.mkdir()
        for name in ("tiny_standalone.axl","tiny_core.axl",self.out.name):
            (self.dir/name).rename(deployment/name)
        for reference in expected:
            proc = subprocess.run([sys.executable,"-m","axl","generate",str(deployment/"tiny_standalone.axl"),
                                   "--prompt",reference["prompt"]],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            actual = json.loads(proc.stdout)
            for key in ("generated_ids","stop_reason","continuation"):
                self.assertEqual(reference[key],actual[key])
        print(json.dumps(dict(fresh_process_prompts=len(expected),matched_token_decisions=sum(
            len(r["generated_ids"]) for r in expected))))

    def test_heldout_and_inspection(self):
        self.merge()
        report = call("compare",self.src,"--case","published")["tasks"]["completions"]
        self.assertEqual(report["children"]["attached"],report["children"]["standalone"])
        self.assertEqual(report["children"]["standalone"],dict(correct=1,gained=[1],lost=[2]))
        view = call("inspect",self.src,"--entry","Tiny.forward","--model",self.out,"--inputs",self.fixture)
        from axl.inspection import render
        self.assertIn("merged task_delta at step 80",render(view))

    def test_invalid_inputs_do_not_publish(self):
        self.out.write_bytes(b"previous output")
        def fails(code,*args):
            with self.assertRaises(Fault) as error:
                self.merge(*args)
            self.assertEqual(error.exception.data["code"],code)
            self.assertEqual(self.out.read_bytes(),b"previous output")
        for path in (self.src,self.dir/"tiny_core.axl",self.base,self.adapter,self.fixture):
            original = path.read_bytes()
            fails("E-ARTIFACT","--out",path)
            self.assertEqual(path.read_bytes(),original)
        bad = self.dir/"bad.json"
        bad.write_text('{"tokens":[[9999]]}')
        with self.assertRaises(Fault):
            self.merge("--verify-inputs",bad)
        self.assertEqual(self.out.read_bytes(),b"previous output")
        base = load(self.base,"axl-model-2")
        base["step"] += 1
        save(bad,"axl-model-2",base)
        fails("E-ADAPTER-BASE","--model",bad)
        payload = load(self.adapter,"axl-adapter-1")
        for factor in payload["factors"].values():
            factor["data"] = [1e308]*len(factor["data"])
        save(bad,"axl-adapter-1",payload)
        fails("E-NUMERIC","--adapter",bad)
        # Inject a valid but incorrect serialized payload to exercise the prepublication reload.
        def wrong_save(path,kind,payload):
            save(path,kind,dict(payload,parameters=load(self.base,"axl-model-2")["parameters"]))
        with patch("axl.merge.save",side_effect=wrong_save):
            fails("E-MERGE-PARITY")
        self.merge()
        with self.assertRaises(Fault) as err:
            self.merge("--model",self.out,"--out",bad)
        self.assertEqual(err.exception.data["code"],"E-ADAPTER-BASE")

    def test_rectangular_target_and_direct_merge(self):
        source = self.src.read_text().split("merge short_model")[0]
        self.src.write_text(source.replace("p.block.q, p.block.v","p.block.up").replace("rank 2 alpha 2","rank 3 alpha 1.5"))
        call("build",self.src,"--max-steps",2,"--adapter-out",self.adapter)
        receipt = call("merge",self.src,"--model",self.base,"--adapter",self.adapter,"--out",self.out)
        self.assertIsNone(receipt["verification"])
        base,merged = [dict(leaves(load(p,"axl-model-2")["parameters"])) for p in (self.base,self.out)]
        a,b = [unpack(load(self.adapter,"axl-adapter-1")["factors"]["p.block.up."+k]) for k in ("A","B")]
        self.assertEqual(merged["p.block.up"]["shape"],[8,16])
        torch.testing.assert_close(unpack(merged["p.block.up"]),unpack(base["p.block.up"])+0.5*(a@b),rtol=0,atol=0)

    def test_invalid_declarations(self):
        original = self.src.read_text()
        for old,new in [('merge short_model for task_delta','merge short_model for unknown'),
                        ('verify_inputs "tiny.merge.inputs.json"','base "duplicate"'),
                        ('base "tiny.imported.model.json"','base ""')]:
            self.src.write_text(original.replace(old,new))
            with self.subTest(new=new),self.assertRaises(Fault) as err:
                call("check",self.src)
            self.assertEqual(err.exception.data["code"],"E-MERGE")
