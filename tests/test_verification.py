import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault, OPS

EX = Path(__file__).resolve().parents[1] / "examples"


class VerificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def fixture(self, name, value):
        path = self.tmp / (name + ".json")
        path.write_text(json.dumps(value))
        return path

    def verify(self, src, inputs, entry="loss", direction=None, model=None, *extra):
        args = ["verify", src, "--entry", entry, "--inputs", inputs, *extra]
        if direction is not None:
            args.extend(["--direction", direction])
        if model is not None:
            args.extend(["--model", model])
        return command(options(list(map(str,args))))

    def test_trained_xor_predictions_and_all_33_parameter_derivatives(self):
        src, model = EX/"xor.axl", EX/"xor-step400.model.json"
        predictions = self.verify(src, EX/"xor-forward.json", "XorNet.forward", model=model)
        self.assertEqual([int(y[0] >= .5) for y in predictions["result"]], [0,1,1,0])
        self.assertEqual(predictions["model_step"], 400)
        smooth = EX/"xor-smooth.json"
        report = self.verify(src, smooth, "loss", EX/"xor-direction.json", model)
        self.assertAlmostEqual(report["result"], .43226023086112386)
        self.assertAlmostEqual(report["derivative"]["reference_forward"], -.49851519697511953)
        checked = 0
        params = json.loads(model.read_text())["payload"]["parameters"]["p"]
        for layer, fields in params.items():
            for name, encoded in fields.items():
                for i in range(len(encoded["data"])):
                    data = [0.]*len(encoded["data"])
                    data[i] = 1.
                    path = self.fixture("direction", {"p."+layer+"."+name: dict(shape=encoded["shape"],data=data)})
                    self.verify(src, smooth, "loss", path, model)
                    checked += 1
        self.assertEqual(checked, 33)

    def test_rectangular_order_and_full_gradient(self):
        src, inputs = EX/"layout.axl", EX/"layout.json"
        self.assertEqual(self.verify(src,inputs,"layout")["result"], [[1,4,2],[5,3,6]])
        for i, gradient in enumerate([1,3,5,2,4,6]):
            data = [int(k == i) for k in range(6)]
            out = self.verify(src, inputs, "loss", self.fixture("d", {"x":dict(shape=[2,3],data=data)}))
            self.assertEqual(out["derivative"]["reference_forward"], gradient)
        self.assertTrue(command(options(["test",str(src)]))["passed"])

    def test_first_bad_lowering_in_nested_call(self):
        # Same output shape, wrong logical order after a noncontiguous transpose.
        spec = OPS["reshape"]
        with patch.dict(OPS, reshape=replace(spec,eager=lambda x,shape: x.T.reshape(shape))):
            with self.assertRaises(Fault) as raised:
                self.verify(EX/"layout.axl", EX/"layout.json")
        detail = raised.exception.data
        self.assertEqual((detail["op"],detail["definition"],detail["location"]["line"]), ("reshape","layout",4))
        self.assertEqual((detail["index"],detail["expected"],detail["actual"]), ([0,1],4.,2.))
        self.assertIn("atol", detail)

    def test_first_wrong_backward_with_correct_forward(self):
        spec = OPS["transpose"]
        with patch.dict(OPS, transpose=replace(spec,eager=lambda x,axes: x.permute(axes).detach())):
            with self.assertRaises(Fault) as raised:
                self.verify(EX/"layout.axl", EX/"layout.json","loss",EX/"layout-direction.json")
        detail = raised.exception.data
        self.assertEqual((detail["check"],detail["op"],detail["index"]), ("directional_derivative","transpose",[0,0]))
        self.assertEqual((detail["expected"],detail["actual"]), (1.,0.))

    def test_shape_contracts(self):
        for typ,expr,diagnostic in [
            ("Tensor[2,3;f64]", "reshape(x,[5])", "E-SHAPE"),
            ("Tensor[2,3;f64]", "transpose(x,[0,0])", "E-AXES"),
            ("Tensor[2,3;f64]", "reshape(x,[1,2,3])", "E-RANK"),
            ("f64", "reshape(x,[])", "E-TYPE"),
        ]:
            with self.subTest(expr=expr), self.assertRaises(Fault) as caught:
                Reader(f"module test.shape @v0_2\nfn f(x:{typ})->{typ} {{ return {expr} }}","shape.axl").compile()
            self.assertEqual(caught.exception.data["code"],diagnostic)
        src = self.tmp/"symbolic.axl"
        src.write_text("module test.shape @v0_2\nfn f[B:dim](x:Tensor[B;f64])->Tensor[2;f64] {return reshape(x,[2])}")
        with self.assertRaises(Fault) as caught:
            self.verify(src,self.fixture("short",{"x":[1]}),"f")
        self.assertEqual(caught.exception.data["code"],"E-SHAPE")

    def test_rank_zero_and_empty_contraction(self):
        src = self.tmp/"edge.axl"
        src.write_text("""module test.shape @v0_2
fn scalar(x:Tensor[1;f64])->f64 { return tensor_to_scalar(transpose(reshape(x,[]),[])) }
fn empty(a:Tensor[3,0;f64],b:Tensor[0,2;f64])->Tensor[2,3;f64] {return transpose(a @ b,[1,0])}
""")
        out=self.verify(src,self.fixture("one",{"x":[2]}),"scalar",self.fixture("d",{"x":[3]}))
        self.assertEqual(out["derivative"]["eager_reverse"],3.)
        out=self.verify(src,self.fixture("empty",{"a":[[],[],[]],"b":dict(shape=[0,2],data=[])}),"empty")
        self.assertEqual(out["result"],[[0.,0.,0.],[0.,0.,0.]])

    def test_directions_tolerances_and_kink(self):
        src = self.tmp/"relu.axl"
        src.write_text("module test.kink @v0_2\nfn loss(x:Tensor[1;f64])->f64 {return tensor_to_scalar(sum_all(relu(x)))}")
        for v,d,code in [(0.,[1],"E-NONSMOOTH"),(1e-7,[1],"E-NONSMOOTH"),(1.,[0],"E-DIRECTION"),
                         (1.,[[1]],"E-DIRECTION")]:
            with self.subTest(v=v,d=d), self.assertRaises(Fault) as caught:
                self.verify(src,self.fixture("x",{"x":[v]}),"loss",self.fixture("d",{"x":d}))
            self.assertEqual(caught.exception.data["code"],code)
        with self.assertRaises(Fault) as caught:
            self.verify(src,self.fixture("x",{"x":[1]}),"loss",None,None,"--atol","nan")
        self.assertEqual(caught.exception.data["code"],"E-TOLERANCE")

    def test_spec_vector_and_linear(self):
        for name, direction, loss, deriv in [
            ("vector",{"x":[1,1],"w":[1,1]},14.,12.),
            ("linear",{"p.w":[[1],[1]]},2.5,3.),
        ]:
            out = self.verify(EX/(name+".axl"),EX/(name+".json"),"loss",self.fixture("d",direction))
            self.assertEqual((out["result"],out["derivative"]["eager_reverse"]),(loss,deriv))
