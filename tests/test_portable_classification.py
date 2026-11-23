import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from axl.backend_verify import compare
from axl.cli import command, options
from axl.ir import Fault


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("stdlib-cpu", "torch-cpu")
OPERATIONS = """module trial.labels @v0_2
fn loss[B:dim,C:dim](scores:Tensor[B,C;f64], labels:Tensor[B;i64]) {
    return cross_entropy(scores,labels)
}
fn rate[B:dim,C:dim](scores:Tensor[B,C;f64], labels:Tensor[B;i64]) {
    return accuracy(scores,labels)
}
fn ids[B:dim,C:dim](scores:Tensor[B,C;f64]) { return argmax_class(scores) }
fn identity[B:dim](ids:Tensor[B;i64]) { return ids }
"""


def call(*argv):
    return command(options(list(map(str, argv))))


class PortableClassification(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.src = self.dir / "ops.axl"
        self.src.write_text(OPERATIONS)
        self.inputs = self.dir / "inputs.json"

    def run_op(self, target, entry, inputs, *train):
        self.inputs.write_text(json.dumps(inputs))
        return call("train" if train else "run", self.src, "--entry", entry,
                    "--inputs", self.inputs, "--target", target, *train)

    def test_loss_gradient_ties_and_extreme_scores(self):
        inputs = dict(scores=[[0, 0, 0], [0, 0, 0]], labels=[0, 2])
        for target in BACKENDS:
            with self.subTest(target=target):
                step = self.run_op(target, "loss", inputs, "--trainable", "scores", "--lr", ".1")["steps"][0]
                self.assertAlmostEqual(step["loss"], math.log(3), places=14)
                for row, label in zip(step["gradients"]["scores"], inputs["labels"]):
                    for i, value in enumerate(row):
                        self.assertAlmostEqual(value, (1/3 - (i == label))/2, places=14)
                extreme = [[10000, 10000, -10000], [-10000, 10000, 10000]]
                result = self.run_op(target, "ids", dict(scores=extreme))["result"]
                self.assertEqual(result, [0, 1])
                self.assertTrue(all(type(i) is int for i in result))
                self.assertEqual(self.run_op(target, "rate", dict(scores=extreme, labels=[0, 2]))["result"], 0.5)
                loss = self.run_op(target, "loss", dict(scores=extreme, labels=[2, 1]))["result"]
                self.assertAlmostEqual(loss, 10000 + math.log(2), places=10)

    def test_reject_invalid_labels(self):
        for target in BACKENDS:
            for entry in ("loss", "rate"):
                for labels, code in (([-1], "E-INDEX"), ([3], "E-INDEX"), ([1.0], "E-DTYPE"),
                                     ([True], "E-DTYPE"), ([2**63], "E-DTYPE"), ([0, 1], "E-SHAPE")):
                    with self.subTest(target=target, entry=entry, labels=labels), self.assertRaises(Fault) as e:
                        self.run_op(target, entry, dict(scores=[[1, 2, 3]], labels=labels))
                    self.assertEqual(e.exception.data["code"], code)
            with self.assertRaises(Fault) as e:
                self.run_op(target, "loss", dict(scores=[[1, 2, 3]], labels=[0]),
                            "--trainable", "scores", "--observe-grad", "labels", "--lr", ".1")
            self.assertEqual(e.exception.data["code"], "E-GRAD-DTYPE")

    def test_integer_assertions_preserve_all_bits(self):
        self.src.write_text(OPERATIONS + """
test one_apart for identity {
    given ids = [9007199254740993]
    assert result == [9007199254740992]
}
""")
        for target in BACKENDS:
            report = call("test", self.src, "--target", target)
            self.assertFalse(report["passed"])
            failure = report["tests"][0]["assertions"][0]
            self.assertEqual((failure["actual"], failure["expected"]), (2**53+1, 2**53))
        for other in ([1], [0.0]):
            with self.assertRaises(Fault):
                compare([0], other, SimpleNamespace(atol=2, rtol=2), "ids", class_ids=True)

    def test_fixture_resume_reload_and_wrong_expectation(self):
        for asset in ("model.axl","dataset.json","train.json","validation.json","unseen.json"):
            shutil.copyfile(ROOT / "examples/three-class" / asset, self.dir / asset)
        model = self.dir / "model.axl"
        saved = self.dir / "trained.json"
        parity = call("verify", model, "--recipe", "sensors", "--prediction-entry", "classify",
                      "--backends", *BACKENDS)
        self.assertEqual((parity["updates_checked"], parity["checkpoint_after"]), (36, 1))
        self.assertTrue(parity["fresh_process_resume"])
        self.assertEqual(parity["predictions"], [2, 0, 1])
        for target in BACKENDS:
            flags = ["-S"] if target == "stdlib-cpu" else []
            def cli(*argv):
                proc = subprocess.run([sys.executable, *flags, "-m", "axl", *map(str, argv)],
                                      cwd=ROOT, check=True, text=True, capture_output=True)
                return json.loads(proc.stdout)
            cli("build", model, "--target", target, "--model-out", saved, "--brief")
            output = cli("predict", model, "--entry", "classify", "--inputs", self.dir/"unseen.json",
                         "--model", saved, "--target", target)
            self.assertEqual(output["result"], [2, 0, 1])
            self.assertTrue(cli("test", model, "--case", "held_out", "--target", target)["passed"])
            source = model.read_text()
            model.write_text(source.replace("== [2,0,1]", "== [1,0,1]"))
            failure = call("test", model, "--target", target)["tests"][0]["assertions"][0]
            self.assertEqual((failure["code"], failure["index"]), ("E-ASSERT", [0]))
            model.write_text(source)
