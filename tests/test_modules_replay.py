import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, options
from axl.compiler import Reader
from axl.corpus import read_documents
from axl.ir import Fault

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def call(*args):
    return command(options(list(map(str,args))))


class ModuleReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def module(self, name, body):
        path = self.folder / (name + ".axl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("module fixture @v0_2\n" + body)
        return path

    def data(self):
        for name in ("docks.axl","order_model.axl","orders.model.json","docks.train.txt","orders.train.txt",
                     "docks.validation.txt"):
            shutil.copyfile(EX/name, self.folder/name)
        return self.folder/"docks.axl"

    def test_diamond_nested_relative_imports_and_location(self):
        base = self.module("lib/core", "fn times(x:f64) { return x * 2 }")
        self.module("lib/left", 'import "core.axl"\nfn a(x:f64) { return times(x) }')
        self.module("right", 'import "lib/core.axl"\nfn b(x:f64) { return times(x) }')
        root = self.module("main", 'import "lib/left.axl"\nimport "right.axl"\nfn total(x:f64) { return a(x) + b(x) }')
        inp = self.folder/"args.json"
        inp.write_text('{"x":3}')
        self.assertEqual(call("run",root,"--entry","total","--inputs",inp)["result"],12.)
        view = call("inspect",root)
        self.assertEqual(set(view["imports"]),{"lib/core.axl","lib/left.axl","right.axl"})
        self.assertNotIn("return:times",view["editable"])
        self.assertEqual(Path(view["definitions"]["times"]["source"]),base)
        self.assertEqual(call("verify",root,"--entry","times","--inputs",inp)["result"],6.)
        base.write_text(base.read_text().replace("* 2","* 3"))
        self.assertEqual(call("run",root,"--entry","total","--inputs",inp)["result"],18.)
        self.assertNotEqual(view["imports"],call("inspect",root)["imports"])

    def test_import_failure_identifies_defining_source(self):
        library = self.module("shared", "fn lookup[B:dim,T:dim](x:Tensor[B,T,2;f64]) {\n    return time_at(x,7)\n}")
        root = self.module("main",'import "shared.axl"')
        inputs = self.folder/"inputs.json"
        inputs.write_text('{"x":[[[1,2]]]}')
        with self.assertRaises(Fault) as err:
            call("run",root,"--entry","lookup","--inputs",inputs)
        location = err.exception.data["location"]
        self.assertEqual((Path(location["source"]),location["line"]),(library,3))

    def test_import_errors(self):
        self.module("left", "fn twice(x:f64) { return x + x }")
        self.module("right", "fn twice(x:f64) { return x + x }")
        self.module("cycle", 'import "main.axl"')
        self.module("experiment", 'comparison run { parent "a" child b "c" task t "d.axl" e }')
        for body,code in [
            ('import "left.axl"\nimport "right.axl"', "E-IMPORT-NAME"),
            ('import "left.axl"\nfn twice(x:f64) { return x }', "E-IMPORT-NAME"),
            ('import "left.axl"\nimport "./left.axl"', "E-IMPORT"),
            ('import "absent.axl"', "E-IMPORT"), ('import "cycle.axl"', "E-IMPORT-CYCLE"),
            ('import "experiment.axl"', "E-IMPORT"), ('import "https://example.org/a.axl"', "E-IMPORT")]:
            with self.subTest(body=body), self.assertRaises(Fault) as err:
                call("check",self.module("main",body))
            self.assertEqual(err.exception.data["code"],code)

    def test_mixed_documents_match_historical_fixture(self):
        source = EX/"docks.axl"
        reader = Reader(source.read_text(),source)
        reader.compile()
        actual,valid,_ = read_documents(source,reader.recipes["dock_replay"])
        self.assertEqual(actual,(EX/"docks.replay.txt").read_text().splitlines())
        self.assertTrue(set(actual).isdisjoint(valid))
        rows = call("preview",source,"--recipe","dock_replay","--limit",4)["rows"]
        self.assertEqual([(r["component"],r["source_line"]) for r in rows],
                         [("pack",1),("route",1),("pack",2),("route",2)])

    def test_weighted_unequal_streams_and_validation(self):
        source = self.data()
        source.write_text(source.read_text().replace('pack "orders.train.txt"', 'pack "orders.train.txt" take 2'))
        (self.folder/"orders.train.txt").write_bytes(b"A\r\nB\nC\nD")
        (self.folder/"docks.train.txt").write_text("a\nb\nc\nd\ne")
        reader = Reader(source.read_text(),source)
        reader.compile()
        recipe = reader.recipes["dock_replay"]
        self.assertEqual(read_documents(source,recipe)[0],["A","B","a","C","D","b","c","d","e"])
        (self.folder/"docks.validation.txt").write_text("C")
        with self.assertRaises(Fault) as err:
            call("preview",source,"--recipe","dock_replay")
        self.assertEqual(err.exception.data["code"],"E-SPLIT")

    def test_invalid_mixes(self):
        source = self.data()
        original = source.read_text()
        for old,new in [('pack "orders.train.txt"', 'pack "orders.train.txt" take 0'),
                        ('route "docks.train.txt"', 'pack "docks.train.txt"'),
                        ('route "docks.train.txt"', 'route "./orders.train.txt"'),
                        ("corpus replay\n", "corpus missing\n")]:
            source.write_text(original.replace(old,new))
            with self.subTest(new=new), self.assertRaises(Fault) as err:
                call("preview",source,"--recipe","dock_replay")
            self.assertEqual(err.exception.data["code"],"E-CORPUS")

    def test_checkpoint_dependencies_and_protected_inputs(self):
        src = self.data()
        args = ["build",src,"--recipe","dock_replay","--max-steps","1"]
        ck = self.folder/"state.json"
        out = self.folder/"new.model"
        call(*args,"--model-out",out,"--checkpoint",ck)
        for name in ("order_model.axl","orders.train.txt","docks.train.txt"):
            path = self.folder/name
            original = path.read_bytes()
            with self.subTest(name=name), self.assertRaises(Fault) as err:
                call(*args,"--model-out",path)
            self.assertEqual(err.exception.data["code"],"E-ARTIFACT")
            self.assertEqual(path.read_bytes(),original)
            path.write_bytes(original + (b"\n// edit" if name.endswith(".axl") else b"extra row\n"))
            with self.assertRaises(Fault) as err:
                call(*args,"--model-out",out,"--resume",ck)
            self.assertEqual(err.exception.data["code"],"E-CHECKPOINT")
            path.write_bytes(original)
        subprocess.run([sys.executable,"-m","axl",*map(str,args),"--model-out",str(out),"--resume",str(ck)],
                       cwd=ROOT,check=True,capture_output=True)
        resumed = out.read_bytes()
        call(*args,"--max-steps",2,"--model-out",out)
        self.assertEqual(resumed,out.read_bytes())
