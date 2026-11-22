import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, options
from axl.dataset import load, save
from axl.ir import Fault


ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


def run(*args):
    return command(options(list(map(str,args))))


class FromScratch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.folder = Path(directory.name)
        inputs = cls.folder/"input"
        inputs.mkdir()
        for name in ("train_dispatch.axl","order_model.axl","orders.train.txt","orders.validation.txt"):
            shutil.copy(EX/name,inputs/name)
        cls.source = inputs/"train_dispatch.axl"
        cls.report = run("workflow",cls.source,"--case","train_and_release","--runs-dir",cls.folder/"runs")
        cls.stages = cls.report["stages"]

    def test_validated_release_runs_alone_in_fresh_process(self):
        checked = self.stages["checked"]["result"]
        self.assertTrue(self.report["passed"])
        self.assertEqual((checked["correct"],checked["total"]),(16,16))
        self.assertEqual(checked["model_digest"],self.stages["trained"]["output"]["digest"])
        isolated = self.folder/"standalone"
        isolated.mkdir()
        path = isolated/"dispatch.json"
        shutil.copy(self.stages["ready"]["output"]["path"],path)
        proc = subprocess.run([sys.executable,"-m","axl","infer",str(path),"--prompt","PACK PIN/1/EAST -> "],
                              cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        result = json.loads(proc.stdout)
        self.assertEqual(result["generated_ids"],[69,65,83,84,257])
        self.assertEqual(result["model_digest"],checked["model_digest"])
        self.assertEqual(list(isolated.iterdir()),[path])

    def test_failed_gate_withholds_bundle(self):
        source = self.source.with_name("undertrained.axl")
        source.write_text(self.source.read_text().replace("epochs 120","epochs 1"))
        report = run("workflow",source,"--case","train_and_release","--runs-dir",self.folder/"runs")
        self.assertFalse(report["passed"])
        self.assertEqual(report["stages"]["ready"]["status"],"withheld")
        self.assertFalse(list(Path(report["receipt"]).parent.glob("*.bundle.json")))

    def test_gate_type_and_validation_split(self):
        for old,new in [("after checked","after trained"),("orders.validation\n","orders.train\n"),
                        ("checked = evaluate","other = build orders\n    checked = evaluate"),
                        ("using trained.model","using trained.adapter")]:
            source = self.source.with_name("invalid.axl")
            changed = self.source.read_text().replace(old,new)
            if "other = build" in changed:
                changed = changed.replace("release dispatch using trained.model","release dispatch using other.model")
            source.write_text(changed)
            with self.subTest(new=new),self.assertRaises(Fault) as err:
                run("check",source)
            self.assertIn(err.exception.data["code"],("E-WORKFLOW-TYPE","E-WORKFLOW-GATE"))

    def test_bundle_never_fills_missing_sources_from_disk(self):
        body = load(Path(self.stages["ready"]["output"]["path"]),"axl-inference-1")
        del body["sources"]["order_model.axl"]
        path = self.source.with_name("damaged.json")
        save(path,"axl-inference-1",body)
        with self.assertRaises(Fault) as err:
            run("infer",path,"--prompt","x")
        self.assertEqual(err.exception.data["code"],"E-BUNDLE")

    def test_validation_split_drift_is_reported(self):
        from unittest.mock import patch
        from axl.generation import score_evaluation
        source = self.source.with_name("quick.axl")
        source.write_text(self.source.read_text().replace("epochs 120","epochs 1"))
        valid = self.source.with_name("orders.validation.txt")
        original = valid.read_bytes()
        self.addCleanup(valid.write_bytes,original)
        def change_split(*args,**kwargs):
            valid.write_bytes(original+b"PACK NEW/3/WEST -> WEST\n")
            return score_evaluation(*args,**kwargs)
        with patch("axl.generation.score_evaluation",side_effect=change_split),self.assertRaises(Fault) as err:
            run("workflow",source,"--case","train_and_release","--runs-dir",self.folder/"runs")
        self.assertEqual(err.exception.data["code"],"E-WORKFLOW-DATA")
