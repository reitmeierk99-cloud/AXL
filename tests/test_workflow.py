import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from platform_fixtures import published as check_published
from unittest.mock import patch

from axl.cli import command, digest, options
from axl.dataset import load
from axl.ir import Fault
from axl.workflow import Artifact

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


def call(*args):
    return command(options(list(map(str,args))))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name in ("tiny_core.axl","tiny_workflow.axl","tiny.imported.model.json",
                     "tiny.train.txt","tiny.lora.validation.txt","tiny.short.adapter.json"):
            shutil.copy(EX/name,self.folder/name)
        self.src = self.folder/"tiny_workflow.axl"
        self.original = self.src.read_text()
        self.runs = self.folder/"runs"

    def workflow(self):
        return call("workflow",self.src,"--case","adapt_and_check","--runs-dir",self.runs)

    def test_two_runs_are_bound_to_their_own_artifacts(self):
        first = self.workflow()
        bundled = self.folder/"tiny.short.adapter.json"
        old_digest = digest(load(bundled,"axl-adapter-1"))
        first_artifact = first["stages"]["trained"]["output"]
        check_published(self,Path(first_artifact["path"]),bundled,"axl-adapter-1")
        self.assertEqual(first_artifact["digest"],digest(load(Path(first_artifact["path"]),"axl-adapter-1")))
        # Deliberately keep a stale fallback in the new merge declaration and on disk.
        self.src.write_text(self.original.replace("epochs 80","epochs 1").replace(
            "verify_suite release_checks",'adapter "tiny.short.adapter.json"\n    verify_suite release_checks'))
        second = self.workflow()
        steps = second["stages"]
        trained,published = steps["trained"]["output"],steps["published"]["output"]
        self.assertNotEqual(old_digest,trained["digest"])
        self.assertNotEqual(first["run_id"],second["run_id"])
        self.assertEqual(steps["attached"]["input"],trained)
        self.assertEqual(steps["published"]["input"],trained)
        self.assertEqual(steps["published"]["lineage"]["adapter_digest"],trained["digest"])
        self.assertEqual(steps["attached"]["result"]["candidate_digest"],trained["digest"])
        self.assertEqual(steps["standalone"]["input"],published)
        self.assertEqual(steps["standalone"]["result"]["candidate_digest"],published["digest"])
        self.assertEqual(old_digest,digest(load(bundled,"axl-adapter-1")))
        self.assertEqual(digest(load(Path(trained["path"]),"axl-adapter-1")),trained["digest"])
        self.assertTrue(call("inspect",self.src,"--receipt",second["receipt"])["source_matches_run"])
        self.assertFalse(call("inspect",self.src,"--receipt",first["receipt"])["source_matches_run"])
        print(json.dumps(dict(first_adapter=old_digest,second_adapter=trained["digest"],
                              merged_from=steps["published"]["lineage"]["adapter_digest"])))

    def test_named_behavior_and_real_fresh_publication(self):
        proc = subprocess.run([sys.executable,"-m","axl","workflow",str(self.src),"--case","adapt_and_check",
                               "--runs-dir",str(self.runs)],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(proc.returncode,1,proc.stderr)
        self.assertFalse(proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["status"],"completed")
        self.assertFalse(report["passed"])
        self.assertEqual(load(Path(report["receipt"]),"axl-run-1"),report)
        stages = report["stages"]
        cases = stages["attached"]["result"]["cases"]
        self.assertTrue(cases["stop_after_ab"]["passed"])
        self.assertFalse(cases["stop_after_ab"]["parent_correct"])
        fail = cases["complete_b"]
        self.assertEqual((fail["parent_correct"],fail["candidate_correct"],fail["side"]),(True,False,"candidate"))
        self.assertEqual(fail["first_difference"],dict(offset=2,expected_id=65,actual_id=257))
        self.assertEqual(cases,stages["standalone"]["result"]["cases"])
        suite = stages["published"]["verification"]
        self.assertEqual((suite["elements"],suite["generation_cases"],suite["token_decisions"]),(2590,4,10))
        self.assertTrue(suite["fresh_process"] and suite["exact"])

    def test_required_baseline_and_passing_run(self):
        self.src.write_text(self.original.replace('retain complete_b prompt "B" expect "ABA"',
                                                 'retain complete_b prompt "AB" expect ""'))
        r = self.workflow()
        failure = r["stages"]["attached"]["result"]["cases"]["complete_b"]
        self.assertEqual((failure["passed"],failure["candidate_correct"],failure["side"]),(False,True,"parent"))
        self.src.write_text(self.original.replace('retain complete_b prompt "B" expect "ABA"',
                                                 'pass complete_b prompt "B" expect "AB"'))
        self.assertTrue(self.workflow()["passed"])

    def test_bad_references_and_declarations(self):
        for old,new,code in [
            ("assess goals using trained.adapter","assess goals using trained.model","E-WORKFLOW-TYPE"),
            ("using trained.adapter","using standalone.model","E-WORKFLOW-TYPE"),
            ("using published.model","using attached.assessment","E-WORKFLOW-TYPE"),
            ("standalone =","trained =","E-WORKFLOW"),
            ("verify_suite release_checks","verify_suite typo","E-MERGE"),
            ("logits batch","logits bos","E-SUITE"),
            ("retain complete_b","retain stop_after_ab","E-BEHAVIOR")]:
            self.src.write_text(self.original.replace(old,new))
            with self.subTest(new=new),self.assertRaises(Fault) as err:
                call("check",self.src)
            self.assertEqual(err.exception.data["code"],code)
        self.assertFalse(self.runs.exists())

    def test_suite_errors_preserve_previous_output(self):
        out = self.folder/"output.json"
        out.write_bytes(b"previous")
        args = ["merge",self.src,"--case","publish","--adapter",self.folder/"tiny.short.adapter.json","--out",out]
        from axl.publication import fresh_decode
        def altered(*values):
            rows = fresh_decode(*values)
            rows["empty"][0][0] = -1
            return rows
        with patch("axl.publication.fresh_decode",side_effect=altered),self.assertRaises(Fault) as caught:
            call(*args)
        self.assertEqual(caught.exception.data["case"],"empty")
        self.assertEqual(caught.exception.data["first_difference"]["offset"],0)
        self.assertEqual(out.read_bytes(),b"previous")
        from axl.merge import materialize
        def incorrect(*values):
            payload = materialize(*values)
            head = payload["parameters"]["p"]["head"]
            payload["parameters"]["p"]["head"] = dict(head,data=[0.]*len(head["data"]))
            return payload
        with patch("axl.merge.materialize",side_effect=incorrect),self.assertRaises(Fault) as caught:
            call(*args)
        self.assertEqual(caught.exception.data["case"],"bos")
        self.assertEqual(caught.exception.data["index"],[0,0,0])
        self.assertEqual(out.read_bytes(),b"previous")

    def test_changed_output_and_error_receipt(self):
        path = self.folder/"tiny.short.adapter.json"
        with self.assertRaises(Fault) as err:
            Artifact("adapter",str(path),"wrong").read()
        self.assertEqual(err.exception.data["code"],"E-RUN-ARTIFACT")
        self.src.write_text(self.original.replace('generate alternate "CD"','generate alternate "'+"C"*50+'"'))
        with self.assertRaises(Fault) as err:
            self.workflow()
        run = load(Path(err.exception.data["receipt"]),"axl-run-1")
        self.assertEqual(run["status"],"error")
        self.assertEqual(run["stages"]["published"]["error"]["case"],"alternate")
        self.assertNotIn("standalone",run["stages"])
        self.assertNotIn("output",run["stages"]["published"])
        self.assertTrue(Path(run["stages"]["trained"]["output"]["path"]).exists())
