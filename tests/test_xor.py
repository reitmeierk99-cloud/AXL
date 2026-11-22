import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import bind, load_torch


ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
SOURCE = (EX / "xor.axl").read_text(encoding="utf-8")
FIXTURE = json.loads((EX / "xor.json").read_text(encoding="utf-8"))
NAMES = ["p.hidden.w", "p.hidden.b", "p.output.w", "p.output.b"]


class XorTests(unittest.TestCase):
    def test_two_layers_and_all_gradients_match_independent_linear_layers(self):
        torch = load_torch()
        raw = copy.deepcopy(FIXTURE)
        raw["p"] = {"hidden": {"w": [[1, -1], [0.5, 1]], "b": [0.25, 0.25]},
                    "output": {"w": [[0.5], [-0.75]], "b": [0.125]}}
        # nn.Linear stores [out,in]. Assign the same data without invoking AXL.
        hidden = torch.nn.Linear(2, 2, dtype=torch.float64)
        output = torch.nn.Linear(2, 1, dtype=torch.float64)
        def f64(value):
            return torch.tensor(value, dtype=torch.float64)
        with torch.no_grad():
            for name, layer in (("hidden", hidden), ("output", output)):
                layer.weight.copy_(f64(raw["p"][name]["w"]).T)
                layer.bias.copy_(f64(raw["p"][name]["b"]))
        scores = output(torch.relu(hidden(f64(raw["x"]))))
        loss = torch.nn.functional.mse_loss(scores, f64(raw["target"]))
        loss.backward()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.axl"
            source.write_text(SOURCE.replace("dim Hidden = 8", "dim Hidden = 2"))
            data = Path(tmp) / "inputs.json"
            data.write_text(json.dumps(raw))
            common = [str(source), "--inputs", str(data)]
            step = command(options(["train", *common, "--entry", "loss", "--lr", "0.1",
                                    "--trainable", *NAMES]))["steps"][0]
            del raw["target"]
            data.write_text(json.dumps(raw))
            forward = command(options(["run", *common, "--entry", "XorNet.forward"]))
        self.assertEqual(forward["result"], [[0.0625], [-0.4375], [0.75], [0.8125]])
        self.assertEqual(forward["result"], scores.tolist())
        self.assertEqual(step["loss"], loss.item())
        self.assertEqual(step["gradients"], {
            "p.hidden.w": hidden.weight.grad.T.tolist(), "p.hidden.b": hidden.bias.grad.tolist(),
            "p.output.w": output.weight.grad.T.tolist(), "p.output.b": output.bias.grad.tolist(),
        })
        # Sum of 2*(score-target)/4 over all four rows.
        self.assertEqual(step["gradients"]["p.output.b"], [-0.40625])

    def test_learning_at_two_source_widths(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "width.axl"
            for width in (8, 12):
                with self.subTest(width=width):
                    source.write_text(SOURCE.replace("dim Hidden = 8", f"dim Hidden = {width}"))
                    proc = subprocess.run([sys.executable, EX / "xor_demo.py", "--source", source],
                                          cwd=ROOT, capture_output=True, text=True)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    result = json.loads(proc.stdout)
                    self.assertEqual(result["hidden_width"], width)
                    self.assertEqual(result["labels"], [0, 1, 1, 0])
                    self.assertLess(result["final_loss"], 0.001)

    def test_initializers_are_repeatable_and_scoped(self):
        torch = load_torch()
        fn = Reader(SOURCE, "xor.axl").compile()["loss"]
        state = torch.get_rng_state()
        _, first = bind(fn, FIXTURE, torch)
        _, repeat = bind(fn, FIXTURE, torch)
        changed = copy.deepcopy(FIXTURE)
        changed["p"]["hidden"]["w"]["seed"] += 1
        _, other = bind(fn, changed, torch)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for name in NAMES:
            self.assertTrue(torch.equal(first[name], repeat[name]))
            self.assertEqual(torch.equal(first[name], other[name]), name != "p.hidden.w")

    def test_rejects_mismatched_layers_and_implicit_bias(self):
        for old, new in (("Dense[Hidden, 1]", "Dense[2, 1]"),
                         ("b: Tensor[O;", "b: Tensor[I;"),
                         ("add_bias(x @ p.w, p.b)", "(x @ p.w) + p.b")):
            with self.subTest(new=new), self.assertRaises(Fault) as caught:
                Reader(SOURCE.replace(old, new), "bad.axl").compile()
            self.assertEqual(caught.exception.data["code"], "E-SHAPE")

    def test_invalid_initializer_rejected_at_check(self):
        fn = Reader(SOURCE, "xor.axl").compile()["loss"]
        for descriptor in ({"init": "normal"}, {"init": "xavier_uniform", "seed": -1},
                           {"init": "zeros", "seed": 0}):
            raw = copy.deepcopy(FIXTURE)
            raw["p"]["hidden"]["w"] = descriptor
            with self.subTest(descriptor=descriptor), self.assertRaises(Fault) as caught:
                bind(fn, raw)
            self.assertEqual(caught.exception.data["code"], "E-INIT")
