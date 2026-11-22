import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axl.cli import command, options
from axl.compiler import Reader
from axl.inspection import render
from axl.ir import Fault
from axl.rows import PORTABLE_SAMPLER


EX = Path(__file__).resolve().parents[1] / "examples"
SOURCE = EX / "jobs.axl"


def invoke(*args):
    return command(options(list(map(str, args))))


class AuthoringTests(unittest.TestCase):
    def test_source_build_matches_explicit_fit_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, ref = Path(tmp) / "native", Path(tmp) / "manual"
            build = invoke("build", SOURCE, "--model-out", model)
            fit = invoke("fit", SOURCE, "--entry", "objective", "--dataset", EX / "jobs.dataset.json",
                         "--trainable", "p.w", "--lr", ".065", "--momentum", ".6", "--epochs", 25,
                         "--batch-size", 4, "--seed", 19, "--sampler", PORTABLE_SAMPLER, "--model-out", ref)
            self.assertEqual(build["metrics"], fit["metrics"])
            self.assertEqual(model.read_bytes(), ref.read_bytes())
            opts = [SOURCE, "--entry", "JobTime.forward", "--model", model, "--inputs", EX / "jobs.new.json"]
            report = invoke("inspect", *opts)
            body = report["definitions"]["JobTime.forward"]
            self.assertEqual(report["model_step"], 75)
            self.assertEqual(body["operations"][-1]["names"], ["minutes"])
            self.assertEqual(body["operations"][-1]["observed"]["shape"], [2, 1])
            predictions = invoke("predict", *opts)["result"]
            self.assertEqual(body["observed_result"]["first"], [r[0] for r in predictions])
            self.assertIn("parameter p.w", render(report))

    def test_static_inspection_and_invalid_recipes(self):
        with patch("axl.inspection.load_torch", side_effect=AssertionError):
            report = invoke("inspect", SOURCE)
        self.assertEqual(report["training"]["jobs"]["trainable"], ("p.w",))
        view = report["definitions"]["objective"]
        self.assertEqual(view["operations"][0]["op"], "JobTime.forward")
        for old, new in (("p.w]", "p.bad]"), ("epochs 25", "epochs 0"), ("lr 0.065", "lr 1e999"),
                         ("loss objective", "loss missing"), ("seed 19", "seed 19 seed 12")):
            with self.subTest(new=new), self.assertRaises(Fault) as caught:
                Reader(SOURCE.read_text().replace(old, new), "bad.axl").compile()
            self.assertEqual(caught.exception.data["location"]["definition"], "jobs")

    def test_source_edit_and_recipe_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "edited.axl"
            program, recipe = SOURCE.read_text().split("training jobs")
            recipe = recipe.replace('"jobs.dataset.json"', json.dumps(str(EX / "jobs.dataset.json")))
            src.write_text(program + "training jobs" + recipe + "training fast" + recipe.replace("epochs 25", "epochs 1"))
            path = Path(tmp) / "model"
            with self.assertRaises(Fault):
                invoke("build", src, "--model-out", path)
            self.assertFalse(path.exists())
            self.assertEqual(invoke("build", src, "--recipe", "fast", "--model-out", path)["step"], 3)

    def test_empty_tensor_trace_and_identity_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "identity.axl"
            src.write_text("module test @v0_2 fn f[N: dim](x: Tensor[N; f64]) -> Tensor[N; f64] { return x }")
            inputs = Path(tmp) / "empty.json"
            inputs.write_text('{"x":[]}')
            body = invoke("inspect", src, "--entry", "f", "--inputs", inputs)["definitions"]["f"]
            self.assertEqual(body["return_slot"], 0)
            self.assertEqual(body["observed_result"], {"shape":[0], "count":0, "first":[], "min":None, "max":None})
