import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from verification import inventory_qualification as q


class InventoryQualificationTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.train, self.seal = q.preflight()

    def stage(self, seed, *, selected=True, regression=True):
        folder = self.out / f"seed-{seed}"
        folder.mkdir()
        digest = f"model-{seed}"
        metrics = {"end_to_end": {"correct": 11 if selected else 3, "total": 11}}
        check = dict(step=804, qualifies=selected, model_digest=digest, metrics=metrics)
        q.write(folder / "study.json", dict(
            study=f"qualify{seed}", source_digest=self.train.source_digest(), environment={},
            selected_step=804 if selected else None, selected_model="selected.model.json",
            development=[check], final=dict(model_digest=digest, metrics=metrics, passed=regression)))
        (folder / "selected.model.json").write_text(digest)

    def test_either_seed_can_block_opening(self):
        self.stage(17)
        self.stage(29, selected=False)
        with patch.object(q, "axl", side_effect=AssertionError("opened acceptance")):
            result = q.qualify(self.out, self.train, self.seal)
        self.assertEqual(result["status"], "development_failed")
        self.assertFalse(result["sealed_opened"])

    def test_regression_failure_blocks_both(self):
        self.stage(17, regression=False)
        self.stage(29)
        with patch.object(q, "axl", side_effect=AssertionError("opened acceptance")):
            result = q.qualify(self.out, self.train, self.seal)
        self.assertEqual(result["status"], "regression_failed")

    def test_locked_seeds_must_both_pass_reloaded_models(self):
        self.stage(17)
        self.stage(29)
        case_id = q.Graph(self.seal).cases["sealed"]

        def reload_case(*args):
            lock = json.loads((self.out / "locked-models.json").read_text())
            self.assertEqual(set(lock), {"17", "29"})
            model = Path(args[-1]).read_text()
            success = model == "model-17"
            return {"tests": [dict(model_digest=model, model_step=804, case_id=case_id,
                                   total_rows=32, passed=success, metrics={"end_to_end": {
                                       "correct": 32 if success else 31, "total": 32}})]}

        with patch.object(q, "axl", side_effect=reload_case) as run:
            result = q.qualify(self.out, self.train, self.seal)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(result["status"], "sealed_failed")
        self.assertTrue(result["sealed_opened"])

    def test_model_namespace_mismatch_detected_before_training(self):
        source = self.out / "seen.axl"
        source.write_text(q.SEEN.read_text().replace('inventory.release_test', 'inventory.other')
                          .replace('"../tool-training/model.axl"', '"model.axl"'))
        (self.out / "model.axl").write_bytes(
            (q.PROJECT.parent.parent / "tool-training/model.axl").read_bytes())
        with patch.object(q, "SEEN", source), self.assertRaisesRegex(ValueError, "same saved model"):
            q.preflight()
