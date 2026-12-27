import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from axl.cli import command, environment, options
from axl.dataset import load
from axl.ir import Fault
from axl.rows import PORTABLE_SAMPLER, TORCH_SAMPLER, portable_order


def call(*argv):
    return command(options(list(map(str,argv))))


class RecipeParity(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        call("init",self.root)
        self.src=self.root/"model.axl"
        self.verify=["verify",self.src,"--recipe","fit_data","--backends","torch-cpu","stdlib-cpu"]
        self.native=["build",self.src,"--target","stdlib-cpu","--model-out",self.root/"result.json"]

    def test_partial_batch_and_mid_epoch_restart(self):
        with (self.root/"train.jsonl").open("a") as f:
            f.write('{"row":"last","features":[2,1],"label":[7]}\n')
        self.src.write_text(self.src.read_text().replace("epochs 10","epochs 2"))
        report=call(*self.verify)
        self.assertTrue(report["passed"])
        self.assertEqual(report["updates_checked"],6)
        self.assertEqual(report["sampler"],PORTABLE_SAMPLER)
        self.assertEqual(len(report["final_update"]["ids"]),1)
        self.assertEqual(report["validation_ids"],["v1"])
        for batch in range(3):
            prev=call("preview",self.src,"--batch",batch+1)
            audit=call(*self.native,"--audit-updates")["updates"][batch]
            self.assertEqual([r["id"] for r in prev["rows"]],audit["ids"])

    def test_first_row_mismatch_precedes_numeric_mismatch(self):
        with patch("axl.portable_recipe.portable_order",
                   side_effect=lambda n,s,e:list(reversed(portable_order(n,s,e)))):
            with self.assertRaises(Fault) as failure:
                call(*self.verify)
        error=failure.exception.data
        self.assertEqual((error["epoch"],error["batch"],error["step"],error["field"]),(1,1,1,"ids"))
        self.assertEqual(error["expected"],["2","0"])
        self.assertEqual((error["row_in_batch"],error["expected_id"]),(1,"2"))
        self.assertEqual(error["actual_id"],error["actual"][0])
        self.assertNotEqual(error["actual"],error["expected"])

    def test_original_checkpoint_and_old_sampler(self):
        baseline=Path(__file__).parent/"fixtures/numeric-036-step1.json"
        if environment()[1]!=json.loads(baseline.read_bytes())["payload"]["signature"]["environment"]:
            self.skipTest("The original checkpoint requires its recorded runtime.")
        out=self.root/"legacy-model.json"
        r=call("build",self.src,"--resume",baseline,"--model-out",out)
        self.assertEqual(r["sampler"],TORCH_SAMPLER)
        golden = baseline.with_name("numeric-036-final.json")
        expected = load(golden, "axl-model-2")
        actual = load(out, "axl-model-2")
        # The recorded Windows and Linux CPU builds differ by one ULP per weight.
        expected_values = expected["parameters"]["p"]["w"].pop("data")
        actual_values = actual["parameters"]["p"]["w"].pop("data")
        self.assertEqual(actual, expected)
        for observed, reference in zip(actual_values, expected_values, strict=True):
            self.assertAlmostEqual(observed, reference, delta=math.ulp(reference))

    def test_probe_frozen_resume_and_file_guards(self):
        self.src.write_text(self.src.read_text().replace("w:Tensor","fixed:Tensor[2,1;f64] = ones, w:Tensor")
                            .replace("return x @ p.w","return (x @ p.w) + (x @ p.fixed)"))
        ck=self.root/"resume.json"
        call(*self.native,"--max-steps","1","--checkpoint",ck)
        checkpoint=ck.read_bytes()
        a=call("probe",self.src,"--target","stdlib-cpu","--resume",ck)
        self.assertEqual(checkpoint,ck.read_bytes())
        self.assertEqual(a["changed_trainable"],["p.w"])
        self.assertTrue(a["frozen_unchanged"])
        self.assertEqual(a["step"],2)
        with self.assertRaises(Fault):
            call(*self.native,"--checkpoint",self.root/"validation.jsonl")
        self.src.write_text(self.src.read_text().replace("lr 0.1","lr 0.2"))
        with self.assertRaises(Fault) as e:
            call(*self.native,"--resume",ck)
        self.assertEqual(e.exception.data["code"],"E-CHECKPOINT")

    def test_plan_rejects_unsupported_controls(self):
        self.src.write_text(self.src.read_text().replace("lr 0.1","momentum 0.5 lr 0.1"))
        for action in ("plan","build","probe"):
            r=call(action,self.src,"--target","stdlib-cpu")
            self.assertFalse(r["passed"])
            self.assertEqual(r["blocker"]["code"],"E-CAPABILITY")

