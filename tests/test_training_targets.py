import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axl.cli import command, options

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SOURCE = """module local.calibration @v0_2
model Calibration {
    params { w: Tensor[2,1;f64], fixed: Tensor[2,1;f64] }
    forward[B:dim](p:Self.params,x:Tensor[B,2;f64]) {
        return (x @ p.w) + (x @ p.fixed)
    }
}
fn loss[B:dim](p:Calibration.params,x:Tensor[B,2;f64],target:Tensor[B,1;f64]) {
    return tensor_to_scalar(mse(Calibration.forward(p,x),target))
}
training calibrate {
    dataset "data.json" loss loss trainable [p.w] lr 0.25
    batch_size 2 epochs 3 shuffle false
}
"""


def invoke(*args):
    return command(options(list(map(str,args))))


class TrainingTargetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "model.axl"
        self.source.write_text(SOURCE)
        self.target = EXAMPLES / "no_matmul_gradient.json"

    def data(self):
        columns = {"x":[[1,0],[0,1]],"target":[[0],[0]]}
        for name in ("train","validation"):
            (self.root / (name+".json")).write_text(json.dumps(
                {"ids":[name+"-a",name+"-b"],"inputs":columns}))
        (self.root/"data.json").write_text(json.dumps({"format":"axl-dataset-1",
            "train":"train.json","validation":"validation.json",
            "parameters":{"p":{"w":[[1],[2]],"fixed":[[0],[0]]}}}))

    def test_doctor(self):
        report = invoke("doctor")
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["probes"]),{"f32","f64"})
        for trial in report["probes"].values():
            self.assertEqual((trial["device"],trial["gradient"],trial["updated_weight"]),("cpu",-4.,1.))

    def test_block_before_dataset_is_available(self):
        for action in ("plan","probe","build"):
            r = invoke(action,self.source,"--target",self.target)
            self.assertFalse(r["passed"])
            self.assertEqual(r["blocker"]["capability"],"backward:matmul")
            self.assertEqual(r["blocker"]["location"]["definition"],"Calibration.forward")
            self.assertEqual(r["blocker"]["location"]["line"],5)
        self.assertEqual(invoke("plan",self.source,"--target","missing-provider")["blocker"]["code"],"E-BACKEND")

    def test_dead_branch_has_only_forward_requirements(self):
        self.source.write_text(SOURCE.replace("return (x @ p.w) + (x @ p.fixed)",
            "let unused = relu(x @ p.w)\n        return (x @ p.w) + (x @ p.fixed)"))
        r = invoke("plan",self.source,"--target","torch-cpu")
        self.assertIn("forward:relu",r["requirements"])
        self.assertNotIn("backward:relu",r["requirements"])

    def test_isolated_probe_and_checkpoint_resume(self):
        self.data()
        files = {p:p.read_bytes() for p in self.root.iterdir()}
        run = invoke("probe",self.source)
        self.assertEqual((run["loss_before"],run["loss_after"]),(2.5,1.40625))
        self.assertTrue(run["parameters"]["p.w"]["changed"])
        self.assertFalse(run["parameters"]["p.fixed"]["changed"])
        self.assertAlmostEqual(run["parameters"]["p.w"]["gradient_norm"],5**0.5)
        self.assertEqual(run["sample"]["target"]["first_row_prefix"],[0.])
        self.assertEqual(files,{p:p.read_bytes() for p in self.root.iterdir()})
        ck = self.root/"saved.json"
        invoke("build",self.source,"--target","torch-cpu","--checkpoint",ck,"--model-out",self.root/"out.json","--max-steps","1")
        saved = ck.read_bytes()
        second = invoke("probe",self.source,"--resume",ck)
        self.assertEqual(saved,ck.read_bytes())
        self.assertEqual((second["step"],second["loss_before"],second["loss_after"]),(2,1.40625,0.791015625))

    def test_accumulation_observes_applied_gradient(self):
        self.data()
        self.source.write_text(SOURCE.replace("batch_size 2","accumulate 2 batch_size 1"))
        r = invoke("probe",self.source)
        self.assertEqual((r["microbatches"],r["rows"],r["step"]),(2,2,1))
        self.assertAlmostEqual(r["parameters"]["p.w"]["gradient_norm"],5**0.5)

    def test_frozen_branch_needs_forward_only(self):
        self.source.write_text(SOURCE.replace("(x @ p.fixed)", "relu(x @ p.fixed)"))
        report = invoke("plan",self.source,"--target","torch-cpu")
        self.assertIn("forward:relu", report["requirements"])
        self.assertNotIn("backward:relu", report["requirements"])

    def test_zero_update_is_visible(self):
        self.data()
        path = self.root/"train.json"
        split = json.loads(path.read_bytes())
        split["inputs"]["target"] = [[1],[2]]
        path.write_text(json.dumps(split))
        result = invoke("probe", self.source)
        self.assertEqual(result["changed_trainable"], [])
        self.assertEqual(result["parameters"]["p.w"]["gradient_norm"], 0.)
        self.assertTrue(result["warnings"])

    def test_text_adapter_reports_actual_frozen_base(self):
        src = EXAMPLES/"tiny_lora.axl"
        r = invoke("probe",src)
        self.assertTrue(r["frozen_unchanged"])
        self.assertIn("targets",r["sample"])
        self.assertTrue(r["parameters"]["p.block.q.B"]["changed"])
        self.assertFalse(r["parameters"]["p.block.q"]["changed"])

