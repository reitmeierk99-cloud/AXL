from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axl.cli import command, main, options
from axl.compiler import Reader
from axl.ir import Fault


EX = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE = EX / "job_tests.axl"
PREFIX = "module cases @v0_2\nfn identity[N: dim](x: Tensor[N; f64]) -> Tensor[N; f64] { return x }\n"


class NativeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "tests.axl"

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = main(list(map(str, args)))
        return status, out.getvalue(), err.getvalue()

    def test_example_and_source_only_repair(self):
        args = ["test", EXAMPLE, "--case", "bias_sum"]
        original = command(options(list(map(str, args))))
        self.assertTrue(original["passed"])
        self.assertEqual(len(original["tests"][0]["assertions"]), 3)
        text = EXAMPLE.read_text()
        self.path.write_text(text.replace("grad(bias) == [4, 6]", "grad(bias) == [4, 5]"))
        status, stdout, stderr = self.cli("test", self.path, "--case", "bias_sum")
        self.assertEqual((status, stderr), (1, ""))
        report = json.loads(stdout)
        checks = report["tests"][0]["assertions"]
        self.assertEqual([c["passed"] for c in checks], [True, False, True])
        self.assertEqual((checks[1]["index"], checks[1]["actual"], checks[1]["expected"]), ([1], 6, 5))
        self.assertIn("grad(bias)", self.path.read_text().splitlines()[checks[1]["location"]["line"] - 1])
        self.assertNotEqual(report["source_digest"], original["source_digest"])
        self.path.write_text(text)
        self.assertEqual(self.cli("test", self.path, "--case", "bias_sum")[0], 0)

    def test_bounds_no_broadcast_and_continuation(self):
        self.path.write_text(PREFIX + """
test boundary for identity {
  given x = [11, 2]
  assert result ~= [10, 0] rtol 0.1 atol 2
  assert result == [11]
}
test empty for identity { given x = [] assert result == [] }
""")
        status, stdout, _ = self.cli("test", self.path)
        self.assertEqual(status, 1)
        first, empty = json.loads(stdout)["tests"]
        self.assertTrue(first["assertions"][0]["passed"])
        shape = first["assertions"][1]
        self.assertEqual((shape["code"], shape["actual_shape"], shape["expected_shape"]), ("E-ASSERT-SHAPE", [2], [1]))
        self.assertTrue(empty["passed"])
        status, human, _ = self.cli("test", self.path, "--text")
        self.assertEqual(status, 1)
        self.assertIn("expected shape=[1] actual shape=[2]", human)

    def test_declaration_errors_before_execution(self):
        variants = [
            ("given x = [1] assert result ~= [1]", "E-TOLERANCE"),
            ("given x = [1] assert result ~= [1] atol -1", "E-TOLERANCE"),
            ("given x = [1] assert result == [1] rtol 0.1", "E-TOLERANCE"),
            ("given x = [1] assert grad(x) == [1]", "E-LOSS"),
            ("given x = [1] assert result == 1", "E-TYPE"),
            ("given x = [1]", "E-TEST"),
            ("given x = [1] given x = [2] assert result == [1]", "E-TEST"),
        ]
        with patch("axl.testing.load_torch", side_effect=AssertionError):
            for body, code in variants:
                with self.subTest(body=body), self.assertRaises(Fault) as error:
                    Reader(PREFIX + "test t for identity { " + body + " }", self.path).compile()
                self.assertEqual(error.exception.data["code"], code)
                self.assertEqual(error.exception.data["location"]["definition"], "t")

    def test_inline_assert_is_enforced_by_run_and_preserves_gradients(self):
        self.path.write_text("""module t @v0_2
fn square(x: f64) -> f64 {
  let y = x * x
  assert y == 9, "Known calibration point"
  return y
}
test derivative for square { given x = 3 assert grad(x) == 6 }
test bad_point for square { given x = 2 assert result == 4 }
""")
        inputs = self.path.with_suffix(".json")
        inputs.write_text('{"x":2}')
        status, _, err = self.cli("run", self.path, "--inputs", inputs, "--entry", "square")
        data = json.loads(err)
        self.assertEqual((status, data["code"], data["actual"], data["expected"]), (1, "E-ASSERT", 4, 9))
        self.assertEqual((data["location"]["definition"], data["location"]["line"]), ("square", 4))
        status, stdout, _ = self.cli("test", self.path)
        self.assertEqual(status, 1)
        good, bad = json.loads(stdout)["tests"]
        self.assertTrue(good["passed"])
        self.assertEqual(bad["error"]["expression"], "assert y == 9")

    def test_fixture_error_is_scoped_and_model_evidence_is_recorded(self):
        source = EXAMPLE.read_text()
        self.path.write_text(source)
        status, stdout, _ = self.cli("test", self.path)
        self.assertEqual(status, 1)
        cases = json.loads(stdout)["tests"]
        self.assertEqual([c["passed"] for c in cases], [True, True, False])
        self.assertEqual(cases[-1]["error"]["location"]["definition"], "learned_minutes")
        status, stdout, _ = self.cli("test", EXAMPLE, "--case", "learned_minutes")
        case, = json.loads(stdout)["tests"]
        self.assertEqual((status, case["model_step"], len(case["model_digest"])), (0, 75, 64))

    def test_tolerances_use_expected_value_and_exact_default(self):
        self.path.write_text("""module t @v0_2 fn f(x: f64) -> f64 { return x }
test t for f {
  given x = 10
  assert result ~= 9 rtol 0.1
  assert result ~= 9 atol 1
  assert result == 9.999999999999998
}
test extremes for f { given x = 1.7e308 assert result ~= -1.7e308 rtol 1.5 }
""")
        _, stdout, _ = self.cli("test", self.path)
        first, extremes = json.loads(stdout)["tests"]
        self.assertEqual([c["passed"] for c in first["assertions"]], [False, True, False])
        self.assertFalse(extremes["assertions"][0]["passed"])

    def test_parameter_paths_and_disconnected_leaf(self):
        source = (EX / "jobs.axl").read_text()
        self.path.write_text(source + """
fn linear_loss[B: dim](p: JobTime.params, x: Tensor[B, 2; f64], unused: f64) -> f64 {
    return tensor_to_scalar(sum_all(JobTime.forward(p, x)))
}
test weights for linear_loss {
    given p = {w: [[2], [3]]}
    given x = [[1, 2], [3, 4]]
    given unused = 12
    let dw = grad(p.w)
    assert dw == [[4], [6]]
    assert grad(unused) == 0
}
""")
        self.assertEqual(self.cli("test", self.path)[0], 0)
        self.path.write_text(self.path.read_text().replace("grad(p.w)", "grad(p.missing)"))
        status, _, err = self.cli("check", self.path)
        self.assertEqual((status, json.loads(err)["code"]), (1, "E-PARAM"))
