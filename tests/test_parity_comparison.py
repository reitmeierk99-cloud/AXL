import json
import shutil
import tempfile
import unittest
from platform_fixtures import published
from pathlib import Path

from axl.cli import command, options
from axl.ir import Fault
from examples.external_tiny import torch, write_reference


EX = Path(__file__).resolve().parents[1] / "examples"


def call(*args):
    return command(options(list(map(str, args))))


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.copy("tiny_core.axl")
        torch.set_num_threads(1)

    def copy(self, name):
        return Path(shutil.copyfile(EX / name, self.folder / name))

    def parity_files(self):
        self.copy("external_tiny.pt")
        self.copy("tiny.imported.model.json")
        return self.copy("import_tiny.axl"), self.copy("tiny.pytorch.logits.json")

    def parity(self, source):
        return call("test", source, "--case", "import_logits")["tests"][0]

    def test_independent_fixture_and_native_success(self):
        ref = self.folder / "gold.json"
        write_reference(EX / "external_tiny.pt", ref)
        published(self,ref,EX/"tiny.pytorch.logits.json")
        case = self.parity(EX / "import_tiny.axl")
        self.assertTrue(case["passed"], case)
        check = case["assertions"][0]
        self.assertEqual((check["cases"], check["elements"]), (3, 2590))
        self.assertLess(check["max_abs_error"], 1e-12)
        self.assertLess(len(json.dumps(case)), 1800)

    def test_missing_square_transpose_has_coordinate(self):
        source, _ = self.parity_files()
        source.write_text(source.read_text().replace('"block.query.weight" transpose', '"block.query.weight"'))
        call("import-weights", source, "--case", "external", "--out", self.folder / "tiny.imported.model.json")
        case = self.parity(source)
        self.assertFalse(case["passed"])
        check = case["assertions"][0]
        self.assertEqual((check["case"], check["index"]), ("paired", [0, 1, 0]))
        self.assertGreater(check["abs_error"], check["allowed_error"])
        self.assertNotEqual(check["expected"], check["actual"])

    def test_reference_validation(self):
        source, path = self.parity_files()
        reference = json.loads(path.read_bytes())
        for field, value, code in [
            ("source_sha256", "0" * 64, "E-REFERENCE-ORIGIN"),
            ("entry", "loss", "E-REFERENCE"),
            ("cases", [], "E-REFERENCE"),
            ("cases", [reference["cases"][0]] * 2, "E-REFERENCE"),
            ("cases", [dict(reference["cases"][0], logits=[float("nan")])], "E-INPUT"),
        ]:
            with self.subTest(field=field, code=code):
                path.write_text(json.dumps(dict(reference, **{field: value})))
                self.assertEqual(self.parity(source)["error"]["code"], code)
        path.write_text(json.dumps(dict(reference, cases=[dict(reference["cases"][0], logits=[0])])))
        check = self.parity(source)["assertions"][0]
        self.assertEqual((check["code"], check["expected_shape"], check["actual_shape"]),
                         ("E-ASSERT-SHAPE", [1], [1, 1, 259]))

    def test_tolerances(self):
        source = self.copy("import_tiny.axl")
        original = source.read_text()
        for tolerances in ("", "atol -1", "rtol 0 rtol 1"):
            with self.subTest(tolerances=tolerances), self.assertRaises(Fault) as err:
                source.write_text(original.replace("atol 1e-12 rtol 1e-12", tolerances))
                call("check", source)
            self.assertEqual(err.exception.data["code"], "E-TOLERANCE")

    def test_comparison_matches_task_scores_and_rows(self):
        report = call("compare", EX / "transfer.axl", "--case", "adaptation")
        route, pack = report["tasks"]["route"], report["tasks"]["pack"]
        self.assertEqual((route["parent_correct"], pack["parent_correct"]), (0, 16))
        ids = list(range(1, 17))
        for child, r, p in [("head", 0, 0), ("full", 16, 0), ("replay", 16, 16)]:
            self.assertEqual(route["children"][child], dict(correct=r, gained=ids if r else [], lost=[]))
            self.assertEqual(pack["children"][child], dict(correct=p, gained=[], lost=[] if p else ids))
            self.assertEqual(report["children"][child]["parent_digest"], report["parent"]["digest"])
        self.assertNotEqual(route["split_digest"], pack["split_digest"])

    def test_wrong_parent_rejected_before_tasks_are_opened(self):
        source = self.copy("transfer.axl")
        self.copy("docks.head.model.json")
        source.write_text(source.read_text().replace("orders.model.json", "docks.head.model.json"))
        with self.assertRaises(Fault) as err:
            call("compare", source, "--case", "adaptation")
        self.assertEqual(err.exception.data["code"], "E-LINEAGE")
        self.assertNotEqual(err.exception.data["expected"], err.exception.data["actual"])

    def test_unique_task_labels(self):
        source = self.copy("transfer.axl")
        source.write_text(source.read_text().replace("task pack", "task route"))
        with self.assertRaises(Fault) as err:
            call("check", source)
        self.assertEqual(err.exception.data["code"], "E-COMPARISON")
