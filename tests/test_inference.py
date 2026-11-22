import json
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

from axl.cli import command, options
from axl.compiler import Reader
from axl.identity import Graph
from axl.ir import Fault, OPS
from axl.runtime import execute, load_torch

EX = Path(__file__).resolve().parents[1] / "examples"


class InferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "program.axl"
        self.inputs = self.src.with_suffix(".json")

    def source(self, body):
        self.src.write_text("module demo @v0_2\n"+body)

    def run_axl(self, action, *args):
        return command(options(list(map(str,[action,self.src,*args]))))

    def execute(self, action, entry, inputs):
        self.inputs.write_text(json.dumps(inputs))
        return self.run_axl(action,"--entry",entry,"--inputs",self.inputs)

    def test_omitted_and_explicit_return_are_identical_for_saved_weights(self):
        text = (EX/"xor.axl").read_text()
        self.src.write_text(text)
        ids = self.run_axl("inspect","--canonical")["canonical"]["entries"]
        text = text.replace(" -> Tensor[B, O; f64]","").replace(" -> Tensor[B, 1; f64]","").replace(" -> f64","")
        self.src.write_text(text)
        self.assertEqual(self.run_axl("inspect","--canonical")["canonical"]["entries"], ids)
        pred = self.run_axl("predict","--entry","XorNet.forward","--inputs",EX/"xor-forward.json",
                            "--model",EX/"xor-step400.model.json")
        self.assertEqual([round(v[0]) for v in pred["result"]],[0,1,1,0])
        self.source("fn f(x:f64)->Tensor[; f64]{return x}")
        with self.assertRaises(Fault) as err:
            self.run_axl("check")
        self.assertEqual(err.exception.data["code"],"E-RETURN")

    def test_symbolic_quotient_nested_calls_and_pytorch_order(self):
        body = """fn fold[N:dim](x:Tensor[N;f64]) {return reshape(x,[2,-1])}
fn chain[M:dim](x:Tensor[M;f64]) {return transpose(fold(x),[1,0])}
fn known(x:Tensor[6;f64])->Tensor[3,2;f64] {return chain(x)}"""
        self.source(body)
        view = self.run_axl("inspect","--entry","chain")
        self.assertIn("M/2",view["definitions"]["chain"]["result"])
        torch = load_torch()
        for n in (0,2,6,10):
            x = list(range(n))
            report = self.execute("verify","chain",{"x":x})
            expected = torch.tensor(x,dtype=torch.float64).reshape(2,-1).T
            self.assertEqual(report["shape"],list(expected.shape))
            self.assertEqual(report["result"],expected.tolist())
        with self.assertRaises(Fault) as err:
            self.execute("run","chain",{"x":[1,2,3]})
        self.assertEqual((err.exception.data["code"],err.exception.data["location"]["definition"]),("E-SHAPE","fold"))

    def test_named_reshape_extents_from_record_and_zero_ambiguity(self):
        self.source("""model R[B:dim] {
            params { w:Tensor[B;f64] }
            forward(p:Self.params,x:Tensor[6;f64]) { return reshape(x,[B,-1]) }
        }""")
        for n in (2,3):
            report = self.execute("inspect","R.forward",{"p":{"w":[0]*n},"x":[1,2,3,4,5,6]})
            self.assertEqual(report["definitions"]["R.forward"]["observed_result"]["shape"],[n,6//n])
        for n in (0,4):
            with self.assertRaises(Fault) as err:
                self.execute("verify","R.forward",{"p":{"w":[0]*n},"x":[1,2,3,4,5,6]})
            self.assertEqual(err.exception.data["code"],"E-SHAPE")
        self.source("fn f[B:dim](x:Tensor[B,3;f64])->Tensor[B,3;f64]{return reshape(x,[B,-1])}")
        with self.assertRaises(Fault):
            self.execute("run","f",{"x":{"shape":[0,3],"data":[]}})

    def test_invalid_static_extents_and_unbound_dimension(self):
        for target,code in [("[-1,-1]","E-SHAPE"),("[4,-1]","E-SHAPE"),("[0,-1]","E-SHAPE"),("[B,-1]","E-DIM")]:
            self.source(f"fn f[B:dim](x:Tensor[6;f64]) {{return reshape(x,{target})}}")
            with self.subTest(target=target), self.assertRaises(Fault) as err:
                self.run_axl("check")
            self.assertEqual(err.exception.data["code"],code)
            self.assertEqual(err.exception.data["location"]["line"],2)

    def test_product_dimension_alpha_rename(self):
        body = "fn f[A:dim,Z:dim](x:Tensor[A,Z;f64]) {return reshape(x,[-1])}"
        def identity(src):
            r = Reader(src,"flat")
            r.compile()
            return Graph(r).entries
        prefix = "module flat @v0_2 "
        self.assertEqual(identity(prefix+body), identity(prefix+body.replace("A","Y").replace("Z","B")))

    def test_reshape_grid_matches_pytorch(self):
        torch = load_torch()
        targets = [(),(-1,),("B","C"),("C","B"),("B",-1),(-1,"C"),(2,-1),(-1,2),(0,-1),(-1,-1)]
        accepted = 0
        for target in targets:
            axes = ",".join(map(str,target))
            reader = Reader("module audit @v0_2 fn f[B:dim,C:dim](x:Tensor[B,C;f64])"
                            "{return reshape(x,["+axes+"])}","grid.axl")
            try:
                program = reader.compile()
            except Fault:
                program = None
            for b,c in product(range(5),repeat=2):
                with self.subTest(shape=(b,c),target=target):
                    x = torch.arange(b*c,dtype=torch.float64).reshape(b,c)
                    dims = {"B":b,"C":c}
                    try:
                        expected = x.reshape([dims.get(n,n) for n in target])
                    except RuntimeError:
                        if program is not None:
                            with self.assertRaises(Fault):
                                execute(program,program["f"],[x],torch,reader)
                    else:
                        self.assertIsNotNone(program)
                        actual = execute(program,program["f"],[x],torch,reader)
                        self.assertTrue(torch.equal(actual,expected))
                        accepted += 1
        self.assertEqual(accepted,158)

    def test_native_trained_gradient_count_and_oracles(self):
        out = command(options(["test",str(EX/"xor.axl"),"--case","trained_gradients"]))
        checks = [c for c in out["tests"][0]["assertions"] if "checked" in c]
        self.assertTrue(out["passed"])
        self.assertEqual([c["checked"] for c in checks],[16,8,8,1])
        self.assertLess(max(c["max_central_error"] for c in checks),1e-8)

    def test_coordinate_failure_names_parameter_and_divergent_expression(self):
        spec = OPS["transpose"]
        with patch.dict(OPS,transpose=replace(spec,eager=lambda x,axes:x.permute(axes).detach())):
            out = command(options(["test",str(EX/"layout.axl"),"--case","pullback"]))
        check = out["tests"][0]["assertions"][-1]
        self.assertFalse(out["passed"])
        self.assertEqual((check["parameter"],check["coordinate"],check["op"]),("x",[1,2],"transpose"))
        self.assertEqual((check["location"]["definition"],check["index"]),("layout",[2,1]))
        self.assertEqual(check["verification_location"]["definition"],"pullback")

    def test_selector_validation_and_scalar(self):
        prefix = "fn f[B:dim](x:Tensor[B;f64]){return tensor_to_scalar(sum_all(x))}\n"
        for select,code in [("grad(x)","E-GRAD-INDEX"),("grad(x[0,1])","E-GRAD-INDEX"),
                            ("each grad(x[0])","E-GRAD-INDEX"),("grad(y[0])","E-PARAM")]:
            self.source(prefix+"test t for f {given x=[1] verify "+select+"}")
            with self.subTest(select=select), self.assertRaises(Fault) as err:
                self.run_axl("check")
            self.assertEqual(err.exception.data["code"],code)
        self.source(prefix+"test t for f {given x=[1] verify grad(x[1])}")
        self.assertFalse(self.run_axl("test")["passed"])
        self.source(prefix+"test t for f {given x=[] verify each grad(x)}")
        self.assertFalse(self.run_axl("test")["passed"])
        self.source("fn square(x:f64){return x*x} test t for square {given x=3 verify grad(x)}")
        check = self.run_axl("test")["tests"][0]["assertions"][0]
        self.assertEqual(check["derivative"]["reference_forward"],6)
