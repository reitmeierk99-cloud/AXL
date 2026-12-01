from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import json

from axl.cli import command, options
from axl.ir import Fault

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "inventory-spec"


class ModelSpecTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "inventory.axl"
        for filename in ("inventory.axl","dimensions.axl"):
            shutil.copy(EXAMPLE/filename, self.folder/filename)
        self.original = self.source.read_text()

    def plan(self, *extra):
        return command(options(["plan",str(self.source),"--spec","stock_assistant",*extra]))

    def test_static_plan_without_torch_or_corpora(self):
        proc = subprocess.run([sys.executable,"-BS","-m","axl","plan",str(self.source),
                               "--spec","stock_assistant"],cwd=ROOT,capture_output=True,text=True,check=True)
        result = json.loads(proc.stdout)
        self.assertEqual(result["parameters"]["total"],1012368)
        self.assertEqual(result["parameters"]["by_leaf"]["p.embed"],259*336)
        self.assertEqual(result["unverified"],["training","task_quality","tool_behavior"])
        self.assertEqual(result["tools"]["lookup_stock"]["arguments"],{"sku":"string"})
        self.assertFalse(self.plan("--target","stdlib-cpu")["passed"])

    def test_budget_boundary_and_trainable_selection(self):
        self.source.write_text(self.original.replace("tolerance 25000","tolerance 12368")
                               .replace("trainable [p.*]","trainable [p.up]"))
        params = self.plan()["parameters"]
        self.assertEqual((params["total"],params["trainable"]),(1012368,225792))
        self.source.write_text(self.source.read_text().replace("12368","12367"))
        with self.assertRaises(Fault) as error:
            self.plan()
        self.assertEqual(error.exception.data["code"],"E-SPEC-BUDGET")
        self.assertEqual(error.exception.data["actual"],1012368)

    def test_unused_operation_cannot_satisfy_architecture_requirement(self):
        self.source.write_text(self.original.replace("let x =","let unused = sigmoid(p.q)\n        let x =")
                               .replace("requires_ops [embedding","requires_ops [sigmoid,embedding"))
        with self.assertRaises(Fault) as error:
            self.plan()
        self.assertEqual(error.exception.data["code"],"E-SPEC-OP")

    def test_invalid_contracts(self):
        for before, after, code in (
                ("sku:string","sku:float","E-TOOL-TYPE"),
                ("sku:string","sku:string,sku:i64","E-TOOL"),
                ("tools [lookup_stock]","tools [find_item]","E-TOOL"),
                ("start native","start from_model","E-SPEC-START"),
                ("embedding,causal_weights","gated_delta,causal_weights","E-SPEC-OP")):
            with self.subTest(after=after):
                self.source.write_text(self.original.replace(before,after))
                with self.assertRaises(Fault) as error:
                    self.plan()
                self.assertEqual(error.exception.data["code"],code)
