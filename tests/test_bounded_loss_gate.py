"""Qualification of a frozen-head bounded masked CE experiment (not runtime syntax)."""
import unittest
from pathlib import Path

from axl.ir import Fault, masked_cross_entropy
from axl.runtime import load_torch

EX = Path(__file__).resolve().parents[1] / "examples/qwen35-text"


class BoundedLossGateTests(unittest.TestCase):
    def test_loss_and_hidden_gradient_with_uneven_mask(self):
        from verification.bounded_loss_gate import bounded_loss
        t = load_torch()
        for dtype in (t.float32, t.float64):
            gen = t.Generator().manual_seed(4)
            h = t.randn((2, 5, 3), generator=gen, dtype=dtype) * 12
            table = t.randn((7, 3), generator=gen, dtype=dtype) * 8
            w = table.transpose(0, 1)
            m = t.tensor([[1, 1, 0, 0, 1], [0, 1, 1, 0, 1]])
            y = t.tensor([[1, 3, -9, 99, 4], [-3, 6, 0, 999, 2]])
            ref = h.clone().requires_grad_()
            loss = masked_cross_entropy(ref @ w, y, m)
            g, = t.autograd.grad(loss * 1.7, ref)
            for chunk in (1, 2, 3, 20):
                x = h.clone().requires_grad_()
                seen = []
                actual = bounded_loss(x, w, y, m, chunk, observe=lambda z: seen.append(tuple(z.shape)))
                grad, = t.autograd.grad(actual * 1.7, x)
                t.testing.assert_close(actual, loss, rtol=2e-5, atol=2e-6)
                t.testing.assert_close(grad, g, rtol=2e-5, atol=2e-6)
                self.assertTrue((grad[~m.bool()] == 0).all())
                self.assertTrue(all(s[0] <= chunk and s[1] == 7 for s in seen))
                self.assertGreater(len(seen), 0)
                self.assertEqual(w.untyped_storage().data_ptr(), table.untyped_storage().data_ptr())
                with t.no_grad():
                    t.testing.assert_close(bounded_loss(h, w, y, m, chunk), loss, rtol=2e-5, atol=2e-6)
                self.assertIsNone(w.grad)

    def test_reference_errors_and_nonfinite_in_inactive_tile(self):
        from verification.bounded_loss_gate import bounded_loss
        t = load_torch()
        h = t.ones((1, 4, 2))
        w = t.ones((2, 3))
        y = t.tensor([[0, -9, 1, 2]])
        m = t.tensor([[1, 0, 0, 1]])
        def reject(code, *args):
            with self.assertRaises(Fault) as error:
                bounded_loss(*args)
            self.assertEqual(error.exception.data["code"], code)
        reject("E-MASK", h, w, y, t.tensor([[1, 0, 2, 1]]), 1)
        reject("E-EMPTY", h, w, y, t.zeros_like(m), 1)
        reject("E-INDEX", h, w, y, t.ones_like(m), 1)
        with t.no_grad():
            huge = h.clone()
            huge[0, 1] *= 3e38
            reject("E-NUMERIC", huge, w * 2, y, m, 1)
        reject("E-LOSS-GATE", h, w.clone().requires_grad_(), y, m, 2)
        reject("E-LOSS-GATE", h, w, y, m, 0)
        reject("E-LOSS-GATE", h, w, y[:, :2], m, 2)

    def test_fresh_process_comparison_includes_larger_split_and_saved_storage(self):
        from verification.bounded_loss_gate import compare_routes
        receipt = compare_routes(8, 83, 16, 40, 4)
        self.assertTrue(receipt["passed"], receipt)
        self.assertEqual(set(receipt["reports"]), {"dense", "naive", "bounded"})
        dense, naive, bounded = (receipt["reports"][r] for r in ("dense", "naive", "bounded"))
        self.assertEqual(dense["phases"]["evaluation"]["max_tile_rows"], 40)
        self.assertLessEqual(bounded["phases"]["evaluation"]["max_tile_rows"], 4)
        self.assertGreater(naive["phases"]["forward_loss"]["saved_vocab_storage_bytes"], 0)
        self.assertEqual(bounded["phases"]["forward_loss"]["saved_vocab_storage_bytes"], 0)
        self.assertFalse(receipt["runtime_enabled"])
        self.assertFalse(receipt["gpu_verified"])

    def test_tiny_qwen_full_graph_adapter_gradient_and_larger_evaluation(self):
        from verification.bounded_loss_gate import tiny_receipt
        receipt = tiny_receipt(EX)
        self.assertTrue(receipt["passed"], receipt)
        self.assertTrue(receipt["frozen_exact"])
        self.assertTrue(receipt["tied_storage"])
        self.assertTrue(receipt["same_mode_resume_exact"])
        self.assertGreater(receipt["evaluation_examples"], receipt["fit_batch"])
        self.assertGreater(receipt["validation_examples"], receipt["fit_batch"])
        self.assertTrue(receipt["groups"]["validation_eval"]["passed"])
        self.assertGreater(receipt["groups"]["factor_gradients"]["count"], 0)
        self.assertLessEqual(receipt["max_tile_rows"], receipt["chunk_rows"])
        self.assertFalse(receipt["runtime_enabled"])
