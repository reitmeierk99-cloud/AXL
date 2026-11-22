import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axl.cli import command, options
from axl.ir import Fault

EX = Path(__file__).resolve().parents[1]/"examples"


def call(*args):
    return command(options(list(map(str,args))))


class PortabilityTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_backend_checkpoint_signature_and_changed_source(self):
        ck = self.root/"step.json"
        src = self.root/"linear.axl"
        src.write_bytes((EX/"linear.axl").read_bytes())
        args = ["train",src,"--entry","loss","--inputs",EX/"linear.json","--trainable","p.w",
                "--lr",".25","--target","stdlib-cpu"]
        first = call(*args,"--checkpoint",ck)
        self.assertEqual(first["values"]["p.w"],[[.75],[1.5]])
        updated = call(*args,"--resume",ck)
        self.assertEqual(updated["steps"][0]["after"],.791015625)
        src.write_text(src.read_text().replace("return x @ p.w","return (x @ p.w) + (x @ p.w)"))
        self.assertEqual(call(*args)["steps"][0]["loss"],10.)
        with self.assertRaises(Fault) as failure:
            call(*args,"--resume",ck)
        self.assertEqual(failure.exception.data["code"],"E-CHECKPOINT")

    def test_linear_backends_and_fresh_processes(self):
        r = call("verify",EX/"linear.axl","--inputs",EX/"linear.json","--entry","loss",
                 "--backends","torch-cpu","stdlib-cpu","--trainable","p.w","--atol","0","--rtol","0")
        self.assertTrue(r["fresh_process_resume"])
        self.assertEqual(r["backends"]["stdlib-cpu"],r["backends"]["torch-cpu"])
        self.assertEqual(r["forward_intermediates"],5)

    def test_both_projects_preview_matches_probe_and_publication(self):
        for kind in ("numeric","text"):
            with self.subTest(kind=kind):
                folder=self.root/kind
                call("init",folder,"--template",kind)
                src=folder/"model.axl"
                preview=call("preview",src,"--batch","1")
                result=call("probe",src)
                for key,values in preview["rows"][0]["inputs"].items():
                    self.assertEqual(values,result["sample"][key]["first_row_prefix"])
                self.assertTrue(result["changed_trainable"])
                ck=folder/"state.json"
                model=folder/"out.json"
                call("build",src,"--checkpoint",ck,"--model-out",model,"--max-steps","1")
                resumed=call("build",src,"--resume",ck,"--model-out",model,"--max-steps","1")
                self.assertEqual(resumed["step"],2)
                self.assertTrue(model.is_file())
                if kind=="numeric":
                    prediction=call("predict",src,"--entry","Linear.forward","--model",model,"--inputs",folder/"inputs.json")
                    self.assertEqual(prediction["model_step"],2)
                else:
                    completion=call("generate",src,"--generation","complete","--model",model,"--prompt","bin")
                    self.assertTrue(completion["generated_ids"])
                with self.assertRaises(Fault):
                    call("init",folder)

    def test_edited_mapping_and_invalid_row_diagnostic(self):
        call("init",self.root)
        src=self.root/"model.axl"
        src.write_text(src.read_text().replace('"features"','"measurements"'))
        with self.assertRaises(Fault) as failure:
            call("preview",src,"--batch","1")
        self.assertEqual(failure.exception.data["field"],"measurements")
        self.assertEqual(failure.exception.data["line"],1)
        for name in ("train","validation"):
            path=self.root/(name+".jsonl")
            path.write_text(path.read_text().replace('"features"','"measurements"'))
        self.assertTrue(call("probe",src)["passed"])
        self.assertEqual(call("plan",src)["rows"],4)
        with self.assertRaises(Fault):
            call("preview",src,"--batch","5")

    def test_mapping_rejects_overlap_and_missing_target(self):
        call("init",self.root)
        src=self.root/"model.axl"
        valid=self.root/"validation.jsonl"
        row=json.loads(valid.read_text())
        row["row"]="0"
        valid.write_text(json.dumps(row))
        with self.assertRaises(Fault) as failure:
            call("probe",src)
        self.assertEqual(failure.exception.data["code"],"E-SPLIT")
        src.write_text(src.read_text().replace('target "label"',''))
        with self.assertRaises(Fault) as failure:
            call("check",src)
        self.assertEqual(failure.exception.data["code"],"E-FIELD")

