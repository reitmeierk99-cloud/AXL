"""Opt-in eager factorized training through real AXL CLI and runtime."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import test_qwen35_lora as tiny_fixture
from test_qwen35_lora import cli
from axl.ir import Fault
from axl.runtime import execution_precision, execute, load_torch

ROOT = Path(__file__).resolve().parents[1]


class FactorizedRuntimeTests(unittest.TestCase):
    setUp = tiny_fixture.QwenLoraTests.setUp

    def build(self, label, *flags, factorized=True):
        return cli("build", self.src, "--recipe", "adapt",
                   "--adapter-out", self.root / (label + ".json"),
                   "--checkpoint", self.root / (label + ".ckpt"),
                   *(("--factorized-lora",) if factorized else ()), *flags)

    def rejected(self, *args, code):
        r = subprocess.run([sys.executable, "-B", "-m", "axl", *map(str, args)],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertEqual(json.loads(r.stderr)["code"], code, r.stderr)

    def test_cli_training_resume_and_dense_merge(self):
        root = self.root
        base = root / "base.axlw"
        cli("import-weights", self.src, "--out", base)
        original = base.read_bytes()
        probe = cli("probe", self.src, "--recipe", "adapt", "--factorized-lora")
        self.assertEqual(probe["lora_execution"], "factorized-v1")
        self.assertTrue(probe["frozen_unchanged"])
        for name in ("p.l0.qkv", "p.l3.q", "p.l3.v", "p.l31.q", "p.l31.v"):
            self.assertFalse(probe["parameters"][name]["changed"])
            self.assertFalse(probe["parameters"][name + ".A"]["changed"])
            self.assertTrue(probe["parameters"][name + ".B"]["changed"])
        self.build("first", "--max-steps", 1)
        direct = self.build("direct", "--max-steps", 2, "--audit-updates")
        self.build("resumed", "--resume", root / "first.ckpt", "--max-steps", 1)
        self.assertEqual(direct["lora_execution"], "factorized-v1")
        self.assertEqual((root / "direct.json").read_bytes(), (root / "resumed.json").read_bytes())
        self.assertEqual((root / "direct.ckpt").read_bytes(), (root / "resumed.ckpt").read_bytes())
        ck = json.loads((root / "direct.ckpt").read_text())["payload"]
        self.assertEqual(ck["signature"]["lora_execution"], "factorized-v1")
        dense = self.build("dense", "--max-steps", 2, "--audit-updates", factorized=False)
        self.assertNotIn("lora_execution", dense)
        torch = load_torch()
        def compare(x, y):
            torch.testing.assert_close(torch.tensor(x, dtype=torch.float32),
                                       torch.tensor(y, dtype=torch.float32), atol=2e-6, rtol=2e-5)
        for d, f in zip(dense["updates"], direct["updates"], strict=True):
            for name in ("loss", "after"):
                compare(d[name], f[name])
            for group in ("gradients", "weights"):
                for key in d[group]:
                    compare(d[group][key], f[group][key])
            for group in d["moments"]:
                for key in d["moments"][group]:
                    compare(d["moments"][group][key]["data"], f["moments"][group][key]["data"])
        # Both training paths save ordinary factor artifacts and dense inference/merge.
        inputs = root / "tokens.json"
        inputs.write_text(json.dumps({"tokens": [[0,5,5,31,17,1,42]]}))
        args = ("predict", self.src, "--entry", "QwenText.forward", "--model", base, "--inputs", inputs)
        factor_logits = cli(*args, "--adapter", root / "direct.json")["result"]
        compare(cli(*args, "--adapter", root / "dense.json")["result"], factor_logits)
        self.assertNotEqual(cli(*args)["result"], factor_logits)
        merged = root / "merged.json"
        cli("merge", self.src, "--model", base, "--adapter", root / "direct.json",
            "--verify-inputs", inputs, "--out", merged)
        self.assertEqual(cli("predict", self.src, "--entry", "QwenText.forward",
                             "--model", merged, "--inputs", inputs)["result"], factor_logits)
        # Prove the native factorized inference expression itself agrees with
        # the saved factors' ordinary dense inference, not only two dense paths.
        from axl.compiler import Reader
        from axl.dataset import bind_model_payload, load
        from axl.cli import environment
        from axl.factorized_lora import FactorizedPlan
        from axl.runtime import tensor
        reader = Reader(self.src.read_text(), self.src)
        program = reader.compile()
        adapter = reader.adapters["attention_delta"]
        fn = program[adapter.entry]
        with execution_precision("f32"), torch.no_grad():
            _, env = environment()
            args, _, _ = bind_model_payload(load(base,"axl-model-2"),json.loads(inputs.read_text()),
                                             reader,fn,torch,env)
            raw = load(root / "direct.json","axl-adapter-1")["factors"]
            factors = {k:tensor(v,torch) for k,v in raw.items()}
            bound = FactorizedPlan(program,fn,adapter).bind(args,factors,torch)
            live = execute(program,fn,args,torch,reader,factorized=bound)
            compare(live.tolist(), factor_logits)
            merge_delta = (live - torch.tensor(factor_logits)).abs().max().item()
        self.assertEqual(base.read_bytes(), original)
        print(json.dumps({"dense_metrics": dense["metrics"], "factorized_metrics": direct["metrics"],
                          "exact_resume": True, "frozen_unchanged": True, "merged_reload_exact": True, "live_factorized_vs_merged_max_abs": merge_delta}))

    def test_cross_mode_resume_rejected_and_no_output(self):
        cli("import-weights", self.src, "--out", self.root / "base.axlw")
        self.build("dense-first", "--max-steps", 1, factorized=False)
        self.build("factor-first", "--max-steps", 1)
        for label, flags in (("dense-first", ["--factorized-lora"]), ("factor-first", [])):
            self.rejected("build", self.src, "--recipe", "adapt", "--adapter-out", self.root / "bad.json",
                          "--resume", self.root / (label + ".ckpt"), "--max-steps", 1, *flags, code="E-CHECKPOINT")
            self.assertFalse((self.root / "bad.json").exists())

    def test_ineligible_options_and_graph_rejected(self):
        self.rejected("build", ROOT / "examples/starter-numeric/model.axl", "--factorized-lora",
                      "--model-out", self.root / "bad.json", code="E-FACTOR-GATE")
        self.rejected("build", self.src, "--recipe", "adapt", "--target", "stdlib-cpu",
                      "--factorized-lora", code="E-FACTOR-GATE")
        self.src.write_text(self.src.read_text().replace(
            "p.l0.qkv,p.l3.q,p.l3.v,p.l31.q,p.l31.v", "p.embed"))
        self.rejected("build", self.src, "--recipe", "adapt", "--factorized-lora", code="E-FACTOR-GATE")

    def test_eager_projection_is_checked_and_uses_original_rhs(self):
        from axl.adapter import Adapter
        from axl.compiler import Reader
        from axl.factorized_lora import FactorizedPlan
        source = self.root / "simple.axl"
        source.write_text("""module trial @v0_2
model M {
 params { w:Tensor[2,2;f64], other:Tensor[2,2;f64] }
 forward(p:Self.params,x:Tensor[2,2;f64]) {
   return (x @ p.w) + (x @ p.other)
 }
}""")
        reader = Reader(source.read_text(), source)
        program = reader.compile()
        fn = program["M.forward"]
        torch = load_torch()
        with execution_precision("f64"):
            w = torch.tensor([[.5,-.25],[.8,.6]], dtype=torch.float64)
            other = torch.ones_like(w)
            x = torch.tensor([[1.,2.],[3.,4.]], dtype=torch.float64, requires_grad=True)
            a = torch.tensor([[.4],[.3]], dtype=torch.float64, requires_grad=True)
            b = torch.tensor([[.2,-.1]], dtype=torch.float64, requires_grad=True)
            factors = {"p.w.A": a, "p.w.B": b}
            adapter = Adapter(fn.name, 1, 2., {"p.w": (2,2)})
            plan = FactorizedPlan(program, fn, adapter)
            args = [{"w":w, "other":other}, x]
            call = plan.bind(args, factors, torch)
            result = execute(program, fn, args, torch, reader, factorized=call)
            reference = x @ (w+2*(a@b)) + x @ other
            torch.testing.assert_close(result, reference, atol=2e-6, rtol=2e-5)
            actual = torch.autograd.grad(result.sum(), (x,a,b))
            expected = torch.autograd.grad(reference.sum(), (x,a,b))
            for y,z in zip(actual, expected):
                torch.testing.assert_close(y,z,atol=2e-6,rtol=2e-5)
            with self.assertRaises(Fault):
                plan.bind([{"w":w,"other":w.view(2,2)},x], factors, torch)
            with self.assertRaises(Fault):
                plan.bind(args, {"p.w.A":a, "p.w.B":b*float("nan")}, torch)
            with self.assertRaises(Fault):
                execute(program,fn,[{"w":w.clone(),"other":other},x],torch,reader,factorized=call)
            with self.assertRaises(Fault):
                execute(program,fn,args,torch,reader,factorized=call,cache=object())
            # A stale proof cannot silently skip a promised projection.
            plan.sites[(9999,)] = "p.w"
            with self.assertRaises(Fault):
                execute(program,fn,args,torch,reader,factorized=call)
            plan.sites.pop((9999,))
            # Mutating a bound record cannot let a replacement silently use the proof.
            args[0]["w"] = w.clone()
            with self.assertRaises(Fault):
                execute(program,fn,args,torch,reader,factorized=call)


if __name__ == "__main__":
    unittest.main()
