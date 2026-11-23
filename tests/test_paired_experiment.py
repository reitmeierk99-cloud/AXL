import json
from pathlib import Path
import tempfile
import unittest

from axl.cli import command, options
from axl.exposure import Exposure
from axl.ir import Fault

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT/"examples/inventory-spec/capabilities/project.axl"


class PairedExperiments(unittest.TestCase):
    def test_archived_reports_and_bad_budget(self):
        paths = [PROJECT.parent/"evidence"/s/"endpoint.json" for s in ("baseline","candidate")]
        def compare(paths):
            return command(options(["experiment",str(PROJECT),"--case","inventory_ab","--reports",*map(str,paths)]))
        result = compare(paths)
        self.assertEqual(result["counts"],dict(gained=4,lost=2,unchanged_pass=18,unchanged_fail=8))
        for row in result["rows"]:
            if row["status"]=="lost":
                side = row["candidate"]
                self.assertEqual(side["call"]["arguments"],row["expected"]["expected_args"])
                self.assertEqual(side["outcome"],dict(kind="result",value=0))
                self.assertEqual(side["stage"],"answer")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.json"
            data = json.loads(paths[0].read_bytes())
            data["model_step"] -= 1
            path.write_text(json.dumps(data))
            with self.assertRaises(Fault):
                compare([path,paths[1]])

    def test_visits_are_actual_and_snapshots_are_immutable(self):
        from types import SimpleNamespace
        e = Exposure()
        e.bind([SimpleNamespace(group="zero"),SimpleNamespace(group="more")],
               {"ids":["1:0:a","2:0:b"],"inputs":{"mask":[[0,1],[1,1]]}})
        e.observe([1,1])
        old = e.snapshot()
        e.observe([0])
        self.assertEqual(old["zero"]["examples"],0)
        self.assertEqual(e.snapshot(),dict(zero=dict(examples=1,scored_tokens=1),more=dict(examples=2,scored_tokens=4)))
