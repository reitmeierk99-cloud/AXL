import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, options
from axl.dataset import save
from axl.ir import Fault

EX = Path(__file__).resolve().parents[1]/"examples"


def call(*args):
    return command(options(list(map(str,args))))


class TextAuthoringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.src = self.folder/"orders.axl"
        self.source = (EX/"orders.axl").read_text().replace(
            'import "order_model.axl"', (EX/"order_model.axl").read_text().split("\n",1)[1])
        self.src.write_text(self.source)
        for name in ("orders.train.txt","orders.validation.txt","orders.model.json"):
            (self.folder/name).write_bytes((EX/name).read_bytes())

    def test_resolved_native_parameters_match_legacy_and_update(self):
        view = call("inspect",self.src)
        resolved = view["training"]["orders"]["initializers"]
        self.assertEqual(resolved,json.loads((EX/"orders.params.json").read_bytes()))
        def build(tag):
            out = self.folder/(tag+".model")
            call("build",self.src,"--max-steps",1,"--model-out",out)
            return json.loads(out.read_bytes())["payload"]
        native = build("native")
        self.assertEqual(native["text_contract"],view["text_specs"]["order_bytes"])
        self.src.write_text(self.source.replace("parameters native",'parameters "legacy.json"'))
        (self.folder/"legacy.json").write_text(json.dumps(resolved))
        self.assertEqual(build("legacy")["parameters"],native["parameters"])
        self.src.write_text(self.source.replace("seed_offset 100","seed_offset 101"))
        self.assertNotEqual(build("edited")["parameters"],native["parameters"])

    def test_missing_and_overflowing_initializers(self):
        for old,new in [("default ones",""),("seed_offset 90","seed_offset 18446744073709551615"),
                        ("xavier_uniform(0)","unknown_init(0)")]:
            self.src.write_text(self.source.replace(old,new))
            with self.subTest(old=old),self.assertRaises(Fault) as exc:
                call("check",self.src)
            self.assertEqual(exc.exception.data["code"],"E-INIT")

    def test_non_text_model_uses_native_defaults_and_explicit_overrides(self):
        source = (EX/"jobs.axl").read_text().replace("Tensor[2, 1; f64] }","Tensor[2, 1; f64] = ones }")
        self.src.write_text(source.replace('dataset "jobs.dataset.json"','dataset "jobs.dataset.json" parameters native'))
        for name in ("jobs.train.json","jobs.validation.json"):
            (self.folder/name).write_bytes((EX/name).read_bytes())
        manifest = json.loads((EX/"jobs.dataset.json").read_bytes())
        del manifest["parameters"]
        (self.folder/"jobs.dataset.json").write_text(json.dumps(manifest))
        built = call("build",self.src,"--max-steps",1,"--model-out",self.folder/"job.model")
        self.assertEqual(built["step"],1)
        inputs = self.folder/"inputs.json"
        for raw,expected in [({"x":[[2,3]]},5),({"x":[[2,3]],"p":{"w":[[0],[2]]}},6)]:
            inputs.write_text(json.dumps(raw))
            for cmd in ("run","verify"):
                self.assertEqual(call(cmd,self.src,"--entry","JobTime.forward","--inputs",inputs)["result"],[[expected]])

    def test_generation_without_training_and_contract_mismatch(self):
        standalone = self.source.split("training orders")[0]+"generation dispatch"+self.source.split("generation dispatch")[1].split("test route_east")[0]
        self.src.write_text(standalone)
        for name in ("orders.train.txt","orders.validation.txt"):
            (self.folder/name).unlink()
        def generate():
            return call("generate",self.src,"--prompt","PACK PIN/1/EAST -> ")
        self.assertEqual(generate()["continuation"],"EAST")
        self.src.write_text(standalone.replace("context Context","context 31"))
        with self.assertRaises(Fault) as exc:
            generate()
        self.assertEqual(exc.exception.data["code"],"E-TEXT-CONTRACT")
        self.src.write_text(standalone)
        model = self.folder/"orders.model.json"
        artifact = json.loads(model.read_bytes())
        del artifact["payload"]["text_contract"]
        save(model,artifact["format"],artifact["payload"])
        with self.assertRaises(Fault) as exc:
            generate()
        self.assertEqual(exc.exception.data["code"],"E-TEXT-CONTRACT")
        self.src.write_text(self.source.replace("text order_bytes\n    model","recipe orders\n    model"))
        self.assertEqual(generate()["continuation"],"EAST")

    def test_summary_row_trace_first_divergence_and_exit_code(self):
        args = ["evaluate",str(self.src),"--case","routes"]
        result = call(*args)
        self.assertEqual((result["correct"],result["total"],result["stops"],result["failed_rows"]),(16,16,{"eos":16},[]))
        self.assertNotIn("rows",result)
        self.src.write_text(self.source.replace("max_new_tokens 12","max_new_tokens 3"))
        self.assertEqual(call(*args)["failed_rows"],list(range(1,17)))
        row = call(*args,"--row",1)["row"]
        self.assertEqual(row["continuation"],"EAS")
        self.assertEqual(row["first_difference"],dict(offset=3,expected_id=84,actual_id=None))
        self.assertEqual([s["token"] for s in row["trace"]],[69,65,83])
        p = subprocess.run([sys.executable,"-m","axl",*args],cwd=EX.parent,capture_output=True,text=True)
        self.assertEqual(p.returncode,1)
        self.assertFalse(json.loads(p.stdout)["passed"])
        with self.assertRaises(Fault):
            call(*args,"--row",17)

    def test_invalid_evaluation_and_text_spec(self):
        for old,new,code in [('through first " -> "', 'through first ""',"E-EVALUATION"),
                             ("split orders.validation","split absent.validation","E-EVALUATION"),
                             ("padding right","padding right eos 23","E-RECIPE"),
                             ("text order_bytes\n    loss","text order_bytes\n    padding right\n    loss","E-RECIPE")]:
            self.src.write_text(self.source.replace(old,new))
            with self.subTest(new=new),self.assertRaises(Fault) as exc:
                call("check",self.src)
            self.assertEqual(exc.exception.data["code"],code)
