import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from axl.cli import command, options
from axl.dataset import save
from axl.ir import Fault
from axl.recipe_verify import compare_updates


def call(*args):
    return command(options([str(arg) for arg in args]))


class PortableAdamWTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        call("init", self.root)
        self.src = self.root / "model.axl"
        source = self.src.read_text().replace(
            "w:Tensor[2,1;f64] = zeros",
            "w:Tensor[2,1;f64] = ones, fixed:Tensor[2,1;f64] = ones"
        ).replace("return x @ p.w", "return (x @ p.w) + (x @ p.fixed)")
        self.src.write_text(source.replace("lr 0.1", "optimizer adamw lr 0.1 weight_decay 0.15 "
                                          "beta1 0.7 beta2 0.8 epsilon 0.001").replace("epochs 10", "epochs 2"))

    def build(self, backend, *extra):
        return call("build", self.src, "--target", backend, "--model-out", self.root / "model.json",
                    "--audit-updates", *extra)

    def test_nonzero_decay_freeze_and_bias_correction(self):
        rows = [json.loads(line) for line in (self.root / "train.jsonl").read_text().splitlines()]
        by_id = {row["row"]: row for row in rows}
        for backend in ("stdlib-cpu", "torch-cpu"):
            with self.subTest(backend=backend):
                weights = [1., 1.]
                first, second = [0., 0.], [0., 0.]
                updates = self.build(backend)["updates"]
                self.assertEqual(len(updates), 4)
                for step, update in enumerate(updates, 1):
                    batch = [by_id[key] for key in update["ids"]]
                    gradient = [0., 0.]
                    for row in batch:
                        x = row["features"]
                        residual = sum(v*(w+1) for v, w in zip(x, weights)) - row["label"][0]
                        for j in range(2):
                            gradient[j] += 2*x[j]*residual / len(batch)
                    self.assertEqual(update["weights"]["p.fixed"], [[1.], [1.]])
                    self.assertEqual(set(update["gradients"]), {"p.w"})
                    for j, g in enumerate(gradient):
                        first[j] = 0.7*first[j] + 0.3*g
                        second[j] = 0.8*second[j] + 0.2*g*g
                        m = first[j] / (1 - 0.7**step)
                        v = second[j] / (1 - 0.8**step)
                        weights[j] = 0.985*weights[j] - 0.1*m / (math.sqrt(v) + 0.001)
                        self.assertAlmostEqual(update["gradients"]["p.w"][j][0], g, places=12)
                        self.assertAlmostEqual(update["weights"]["p.w"][j][0], weights[j], places=12)
                        for field, expected in (("first", first[j]), ("second", second[j])):
                            moments = update["moments"][field]
                            self.assertEqual(set(moments), {"p.w"})
                            self.assertAlmostEqual(moments["p.w"]["data"][j], expected, places=12)
        parity = call("verify", self.src, "--recipe", "fit_data", "--backends", "torch-cpu", "stdlib-cpu")
        self.assertTrue(parity["fresh_process_resume"])
        self.assertEqual(parity["updates_checked"], 4)

    def test_checkpoint_rejects_corrupt_moments(self):
        checkpoint = self.root / "checkpoint.json"
        self.build("stdlib-cpu", "--max-steps", 1, "--checkpoint", checkpoint)
        original = json.loads(checkpoint.read_bytes())
        for field, invalid in (("second", {"shape": [2, 1], "data": [0, -1]}),
                               ("first", {"shape": [1, 2], "data": [0, 0]}),
                               ("first", {"shape": [2, 1], "data": [0]})):
            state = copy.deepcopy(original["payload"])
            state["moments"][field]["p.w"] = invalid
            save(checkpoint, original["format"], state)
            with self.assertRaises(Fault) as error:
                self.build("stdlib-cpu", "--resume", checkpoint)
            self.assertEqual(error.exception.data["code"], "E-CHECKPOINT")
            self.assertEqual(error.exception.data["parameter"], "p.w")

    def test_first_divergent_moment_diagnostic(self):
        updates = self.build("stdlib-cpu")["updates"]
        broken = copy.deepcopy(updates)
        broken[1]["moments"]["second"]["p.w"]["data"][1] += 1
        with self.assertRaises(Fault) as fault:
            compare_updates(updates, broken, SimpleNamespace(atol=0., rtol=0.), "test")
        err = fault.exception.data
        self.assertEqual((err["code"], err["step"], err["epoch"], err["batch"]), ("E-VERIFY", 2, 1, 2))
        self.assertEqual((err["field"], err["parameter"]), ("second", "p.w"))
        self.assertEqual(err["path"], ["moments", "second", "p.w", "data", 1])
