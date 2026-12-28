"""Offline shape accounting and AXL-native synthetic Qwen adapter exercise."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

EX = Path(__file__).resolve().parents[1] / "examples/qwen35-text"
ROOT = EX.parents[1]


def cli(*args):
    result = subprocess.run([sys.executable, "-m", "axl", *map(str,args)],
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


class QwenLoraTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for path in (EX / "tiny").iterdir():
            if path.is_file():
                shutil.copyfile(path, self.root / path.name)
        for name in ("text.axl",):
            if (EX / name).exists():
                shutil.copyfile(EX / name, self.root / name)
        if (EX / "lora-fixture/dataset.json").exists():
            shutil.copytree(EX / "lora-fixture",self.root / "lora-fixture")
        self.src = self.root / "text.axl"

    def test_shape_only_full_and_tiny_storage(self):
        full = cli("inspect",EX / "text.axl")["adapters"]["attention_delta"]["storage"]
        tiny = cli("inspect",self.src)["adapters"]["attention_delta"]["storage"]
        for item in (full,tiny):
            self.assertEqual(item["precision"],"f32")
            self.assertEqual(item["bytes_per_element"],4)
            self.assertFalse(item["peak_memory_verified"])
            self.assertFalse(item["device_fit_verified"])
            self.assertEqual(item["dense_effective_weight_bytes"],sum(row["dense_effective_bytes"] for row in item["targets"].values()))
            self.assertEqual(item["factor_weight_bytes"],sum(row["factor_bytes"] for row in item["targets"].values()))
            self.assertEqual(item["largest_dense_delta_bytes"],max(row["dense_effective_bytes"] for row in item["targets"].values()))
        self.assertEqual(full["base_weight_bytes"],4*4_205_751_296)
        self.assertEqual(tiny["targets"]["p.l0.qkv"]["dense_effective_bytes"],16*32*4)
        self.assertEqual(tiny["targets"]["p.l0.qkv"]["factor_bytes"],4*(16+32)*4)
        self.assertGreater(full["dense_effective_weight_bytes"],full["factor_weight_bytes"])

    def test_import_plan_labels_dense_adapter_cost_separately(self):
        src = EX.parent / "hybrid13/hybrid.axl"
        storage = cli("inspect",src)["adapters"]["tune"]["storage"]
        recipes = cli("import-weights",src,"--plan")["training_bytes_by_recipe"]
        self.assertEqual(storage["precision"],"f64")
        self.assertEqual(recipes["low_rank"]["weights_gradients_optimizer_bytes"],39936)
        self.assertEqual(recipes["low_rank"]["dense_effective_weight_bytes"],storage["dense_effective_weight_bytes"])
        self.assertEqual(recipes["low_rank"]["largest_dense_delta_bytes"],storage["largest_dense_delta_bytes"])
        self.assertFalse(recipes["low_rank"]["peak_memory_verified"])
        self.assertNotIn("dense_effective_weight_bytes",recipes["adapt"])

    def test_training_reload_and_merge(self):
        base = self.root / "base.axlw"
        cli("import-weights",self.root / "text.axl","--out",base)
        original = base.read_bytes()
        inp = self.root / "inputs.json"
        inp.write_text(json.dumps({"tokens":[[0,5,5,31,17,1,42]]}))
        args = ("predict",self.src,"--model",base,"--entry","QwenText.forward","--inputs",inp)
        before = cli(*args)["result"]
        zero, one, final, resumed = [self.root / n for n in ("zero.json","one.json","final.json","resumed.json")]
        ck, full_ck, resumed_ck = [self.root / n for n in ("one.ckpt","full.ckpt","resumed.ckpt")]
        build = ("build",self.src,"--recipe","adapt")
        probe = cli("probe",self.src,"--recipe","adapt")
        self.assertTrue(probe["frozen_unchanged"])
        for target in ("p.l0.qkv", "p.l3.q", "p.l3.v", "p.l31.q", "p.l31.v"):
            self.assertFalse(probe["parameters"][target]["changed"])
            self.assertFalse(probe["parameters"][target+".A"]["changed"])
            self.assertTrue(probe["parameters"][target+".B"]["changed"])
        cli(*build,"--adapter-out",zero,"--max-steps",0)
        self.assertEqual(before,cli(*args,"--adapter",zero)["result"])
        cli(*build,"--adapter-out",one,"--checkpoint",ck,"--max-steps",1)
        trained = cli(*build,"--adapter-out",final,"--checkpoint",full_ck,"--max-steps",2)
        cli(*build,"--adapter-out",resumed,"--checkpoint",resumed_ck,"--resume",ck,"--max-steps",1)
        self.assertEqual(final.read_bytes(),resumed.read_bytes())
        self.assertEqual(full_ck.read_bytes(),resumed_ck.read_bytes())
        after = cli(*args,"--adapter",final)["result"]
        self.assertNotEqual(before,after)
        self.assertEqual(base.read_bytes(),original)
        merged = self.root / "merged.json"
        cli("merge",self.src,"--model",base,"--adapter",final,"--verify-inputs",inp,"--out",merged)
        self.assertEqual(after,cli("predict",self.src,"--model",merged,"--entry","QwenText.forward","--inputs",inp)["result"])
        self.assertEqual(base.read_bytes(),original)
        print(json.dumps({"synthetic_training_metrics":trained["metrics"],
                          "frozen_unchanged":probe["frozen_unchanged"],
                          "nonzero_logit_delta_max_abs":max(abs(a-b) for x,y in zip(before,after)
                            for u,v in zip(x,y) for a,b in zip(u,v)),
                          "exact_resume":True,"exact_merged_logits":True}))


if __name__ == "__main__":
    unittest.main()
