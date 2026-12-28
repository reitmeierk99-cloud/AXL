"""Qualification tests for the isolated factorized LoRA experiment."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import load_torch

EX = Path(__file__).resolve().parents[1] / "examples/qwen35-text"


def compile_source(path):
    reader = Reader(path.read_text(), path)
    return reader, reader.compile()


class FactorizedGateTests(unittest.TestCase):
    def test_proof_follows_stack_and_calls_but_rejects_tied_embedding(self):
        from verification.factorized_lora_gate import projection_sites
        reader, program = compile_source(EX / "text.axl")
        targets = reader.adapters["attention_delta"].shapes
        sites = projection_sites(program, "adaptation_loss", targets)
        self.assertEqual(set(sites.values()), set(targets))
        self.assertEqual(len(sites), 5)
        # Embedding used both as lookup and transposed output: not eligible.
        with self.assertRaises(Fault):
            projection_sites(program, "adaptation_loss", {"p.embed": (248320, 2560)})
        # An absent target may not silently be treated as qualified.
        with self.assertRaises(Fault):
            projection_sites(program, "adaptation_loss", {"p.missing": (2,2)})

    def test_proof_rejects_extra_unsupported_consumer(self):
        from verification.factorized_lora_gate import projection_sites
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.axl"
            path.write_text("""module trial @v0_2
model M {
 params { w:Tensor[2,2;f64] }
 forward(p:Self.params,x:Tensor[2,2;f64]) {
   return (x @ p.w) + p.w
 }
}""")
            _, program = compile_source(path)
            with self.assertRaises(Fault):
                projection_sites(program, "M.forward", {"p.w": (2,2)})

    def test_projection_and_full_logit_shape_budget(self):
        from verification.factorized_lora_gate import factorized_project, memory_estimate
        torch = load_torch()
        x = torch.tensor([[[1.,2.],[3.,4.]]])
        w = torch.tensor([[.5,-.25],[.8,.6]])
        a = torch.tensor([[.4],[.3]], requires_grad=True)
        b = torch.tensor([[.2,-.1]], requires_grad=True)
        y = factorized_project(x,w,a,b,2.)
        torch.testing.assert_close(y,x @ (w + 2*(a@b)),atol=2e-6,rtol=2e-5)
        y.sum().backward()
        self.assertTrue(a.grad.abs().sum().item() > 0)
        self.assertTrue(b.grad.abs().sum().item() > 0)
        budget = memory_estimate(EX / "text.axl", 2,256)
        self.assertEqual(budget["full_logit_bytes"], 508559360)
        self.assertEqual(budget["base_weight_bytes"],16823005184)
        self.assertEqual(budget["base_and_factor_remaining_bytes"],356233216)
        self.assertFalse(budget["device_fit_verified"])
        self.assertLess(budget["remaining_after_logits_bytes"],0)

    def test_representative_projection_checks_input_and_factor_gradients(self):
        from verification.factorized_lora_gate import compare_projection
        receipt = compare_projection(16,32,8,4)
        self.assertTrue(receipt["passed"], receipt)
        self.assertEqual(set(receipt["groups"]), {"output","loss","input_gradient","factor_gradients"})
        self.assertGreater(receipt["groups"]["input_gradient"]["count"],0)
        self.assertFalse(receipt["gpu_verified"])

    def test_tiny_full_graph_gradient_update_and_resume(self):
        from verification.factorized_lora_gate import tiny_receipt
        receipt = tiny_receipt(EX)
        self.assertTrue(receipt["passed"], json.dumps(receipt))
        self.assertTrue(receipt["factorized_resume_exact"])
        self.assertTrue(receipt["frozen_base_exact"])
        self.assertEqual(len(receipt["steps"]),2)
        self.assertEqual(len(receipt["sites"]),5)
        self.assertFalse(receipt["runtime_enabled"])
        self.assertFalse(receipt["gpu_verified"])
        self.assertGreater(receipt["steps"][0]["groups"]["factor_gradients"]["count"],0)
        print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
