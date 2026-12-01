import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from axl.cli import command, options
from axl.compiler import Reader
from axl.dataset import load
from axl.ir import Fault

ROOT = Path(__file__).resolve().parents[1] / "examples/inventory-spec"
PROJECT = ROOT / "capabilities/project.axl"


def run(*args):
    return command(options([str(a) for a in args]))


class ExperimentAuthoring(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder/"model.axl").write_text((ROOT/"tool-training/model.axl").read_text().replace("Width = 336", "Width = 12"))
        self.source = self.folder/"project.axl"
        text = PROJECT.read_text().replace("../tool-training/model.axl", "model.axl")
        text = text.replace("[6,67,268,804]", "[1,2]").replace("test acceptance updates 804", "test acceptance updates 2")
        self.source.write_text(text.replace(">= 1 cases 2", ">= 0 cases 2"))

    def test_inheritance_and_effective_plan(self):
        self.source.write_text(self.source.read_text() +
                               "\ntraining third extends candidate { lr 0.002 epochs 13 }")
        candidate = run("plan", self.source, "--recipe", "candidate")
        self.assertEqual(candidate["rows"], 351)
        self.assertEqual(candidate["differences"], {"corpus": {"before": "original", "after": "expanded"}})
        target = run("plan", self.source, "--recipe", "candidate", "--target", "torch-cpu")
        self.assertEqual(target["differences"], candidate["differences"])
        third = run("plan", self.source, "--recipe", "third")
        self.assertEqual(third["extends"], "candidate")
        self.assertEqual(third["differences"], {"lr": {"before": 0.001, "after": 0.002}})
        self.assertEqual(run("plan", self.source, "--recipe", "baseline")["rows"], 132)
        for change in ("extends unknown {", "extends candidate {", "extends baseline { lr 0.1 lr 0.2"):
            with self.subTest(change=change), self.assertRaises(Fault):
                Reader(self.source.read_text().replace("extends baseline {", change, 1), self.source).compile()

    def test_recipe_and_study_phase_breakdown(self):
        short = run("profile", self.source, "--recipe", "candidate", "--breakdown", "--steps", 2)
        self.assertEqual((short["updates"], short["weight_scans"], short["weight_reuses"]), (2, 30, 34))
        self.assertEqual(short["seconds"], sum(short["phase_seconds"].values()))
        for key in ("forward", "backward", "optimizer", "validation", "checkpoint_io"):
            self.assertGreater(short["phase_seconds"][key], 0)
        self.assertEqual(short["phase_seconds"]["evaluation"], 0)
        study = run("profile", self.source, "--study", "candidate_study", "--breakdown")
        self.assertEqual(study["updates"], 2)
        self.assertGreater(study["phase_seconds"]["evaluation"], 0)
        with self.assertRaises(Fault):
            run("profile", self.source, "--study", "candidate_study", "--breakdown", "--steps", 1)

    def test_seed_receipts_checkpoints_and_consistency(self):
        self.source.write_text(self.source.read_text().replace("acceptance updates 2", "acceptance updates 2 seeds [0,29]"))
        dest = self.folder/"sweep"
        summary = run("experiment", self.source, "--case", "inventory_ab", "--out", dest)
        self.assertEqual(summary, json.loads((dest/"comparison.json").read_text()))
        self.assertEqual(summary["seeds"], [0, 29])
        expected_gains = None
        for run_info in summary["runs"]:
            seed = run_info["seed"]
            pair = json.loads((dest/run_info["comparison"]).read_text())
            self.assertEqual((pair["seed"], pair["environment"]["threads"]), (seed, 1))
            self.assertTrue(pair["environment"]["cpu"])
            self.assertTrue(pair["environment"]["axl"])
            for arm in ("baseline", "candidate"):
                checkpoint = dest/f"seed-{seed}"/arm/"selected.axlc"
                self.assertEqual(load(checkpoint, "axl-fit-1")["signature"]["seed"], seed)
            gains = {r["row"] for r in pair["rows"] if r["status"] == "gained"}
            expected_gains = gains if expected_gains is None else expected_gains & gains
            for row in pair["rows"]:
                self.assertIn(seed, summary["cases"][row["row"]][row["status"]])
        self.assertEqual(set(summary["consistent_gains"]), expected_gains)
        with self.assertRaises(Fault):
            run("experiment", self.source, "--case", "inventory_ab", "--out", dest)
        with self.assertRaises(Fault):
            run("experiment", self.source, "--case", "inventory_ab", "--out", self.folder/"bad", "--seeds", 4, 4)

    def test_failed_sweep_does_not_publish_partial_directory(self):
        from axl import experiment
        original = experiment.single_pair
        def stop_second(*args, seed):
            if seed == 8:
                raise RuntimeError("interrupted")
            return original(*args, seed=seed)
        dest = self.folder/"partial"
        with patch.object(experiment, "single_pair", side_effect=stop_second), self.assertRaises(RuntimeError):
            run("experiment", self.source, "--case", "inventory_ab", "--out", dest, "--seeds", 7, 8)
        self.assertFalse(dest.exists())
