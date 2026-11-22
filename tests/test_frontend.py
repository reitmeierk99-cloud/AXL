from pathlib import Path
import json
import subprocess
import sys
import unittest

from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import bind

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"

def compile_source(text):
    return Reader(text,"memory.axl").compile()

class CompilerTests(unittest.TestCase):
    def setUp(self):
        self.vector = (EX/"vector.axl").read_text()

    def test_vector_ir(self):
        program = compile_source(self.vector)
        self.assertEqual([i.op for i in program["step"].code],["mul","add"])
        self.assertEqual(program["step"].result,("N",))
        self.assertIsNone(program["loss"].result)

    def test_source_edit_changes_ir(self):
        ir = compile_source(self.vector.replace("p + x","p * x"))
        self.assertEqual(ir["step"].code[-1].op,"mul")

    def test_symbolic_mismatch(self):
        text = self.vector.replace("step[N: dim]","step[N: dim, M: dim]").replace("w: Tensor[N","w: Tensor[M",1)
        with self.assertRaises(Fault) as caught:
            compile_source(text)
        self.assertEqual(caught.exception.data["code"],"E-SHAPE")
        self.assertGreater(caught.exception.data["location"]["byte"],0)

    def test_rank0_is_not_scalar(self):
        with self.assertRaises(Fault) as caught:
            compile_source(self.vector.replace("tensor_to_scalar(sum_all(step(x, w)))","sum_all(step(x, w))"))
        self.assertEqual(caught.exception.data["code"],"E-RETURN")

    def test_bad_binding(self):
        for old,new in [("let p","let x"),("return p + x","return missing"),("sum_all(step(x, w))","sum_all(x,w)")]:
            with self.subTest(new=new), self.assertRaises(Fault):
                compile_source(self.vector.replace(old,new))

    def test_model_calls_are_typed(self):
        ir = compile_source((EX/"linear.axl").read_text())
        self.assertEqual([i.op for i in ir["Linear.forward"].code],["field:w","matmul"])
        self.assertEqual(ir["loss"].code[0].op,"Linear.forward")
        self.assertEqual(ir["loss"].code[0].result,("B","O"))

    def test_check_command(self):
        p=subprocess.run([sys.executable,"-m","axl","check",str(EX/"linear.axl")],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn("Linear.forward",json.loads(p.stdout)["entries"])

    def test_input_shapes_and_empty_vectors(self):
        fn = compile_source(self.vector)["step"]
        self.assertEqual(bind(fn, {"x": [], "w": []})[1], {"x": [], "w": []})
        with self.assertRaises(Fault) as caught:
            bind(fn, {"x": [1, 2], "w": [3]})
        self.assertEqual(caught.exception.data["code"], "E-SHAPE")

    def test_matrix_inputs(self):
        fn = compile_source((EX/"linear.axl").read_text())["Linear.forward"]
        for x in ([[1], [2, 3]], [[1, 2, 3]], [True]):
            with self.subTest(x=x), self.assertRaises(Fault):
                bind(fn, {"p": {"w": [[1],[2]]}, "x": x})
        args, _ = bind(fn, {"p": {"w": [[1],[2]]}, "x": {"shape":[0,2],"data":[]}})
        self.assertEqual(args[1]["shape"], [0,2])

    def test_scalar_vs_tensor_call_boundary(self):
        source = "module t @v0_2 fn f(x: f64) -> f64 { return x } fn g(x: Tensor[; f64]) -> f64 { return f(x) }"
        with self.assertRaises(Fault) as caught:
            compile_source(source)
        self.assertEqual(caught.exception.data["code"], "E-TYPE")
