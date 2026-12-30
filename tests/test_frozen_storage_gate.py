"""Verification-only frozen BF16 storage qualification."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FrozenStorageGateTests(unittest.TestCase):
    def test_full_graph_shape_accounting_keeps_storage_and_execution_separate(self):
        from verification.frozen_storage_gate import storage_estimate
        r = storage_estimate(ROOT/'examples/qwen35-text/text.axl')
        self.assertEqual(r['base_elements'], 4205751296)
        self.assertEqual(r['fp32_eager_base_bytes'], 16823005184)
        self.assertEqual(r['hypothetical_all_bf16_base_bytes'], 8411502592)
        self.assertEqual(r['fp32_factors_gradients_moments_bytes'], 2523136)
        self.assertEqual(r['largest_leaf']['name'], 'p.embed')
        self.assertEqual(r['largest_leaf']['elements'], 248320*2560)
        self.assertFalse(r['actual_shard_dtypes_verified'])
        self.assertFalse(r['device_fit_verified'])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux peak RSS receipt')
    def test_native_packed_transpose_and_bounded_recomputed_projection(self):
        from verification.frozen_storage_gate import compare_projection
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                r = compare_projection(width=19, cols=23, positions=7, rank=3,
                                       tile=5, transpose=transpose)
                self.assertTrue(r['passed'], r)
                self.assertEqual(r['source_dtype'], 'BF16')
                self.assertTrue(r['packed_export_bytes_exact'])
                self.assertEqual(r['reference']['packed_source_dtype'], 'BF16')
                self.assertEqual(r['bounded']['packed_source_dtype'], 'BF16')
                self.assertEqual(r['packed_payload_bytes'], 19*23*2)
                self.assertEqual(r['reference']['base_dtype'], 'torch.float32')
                self.assertEqual(r['bounded']['base_dtype'], 'torch.bfloat16')
                self.assertEqual(r['bounded']['max_cast_elements'], 19*5)
                self.assertEqual(r['bounded']['tiles_forward'], 10)
                self.assertEqual(r['bounded']['tiles_backward'], 10)
                self.assertEqual(r['bounded']['saved_fp32_base_bytes'], 0)
                self.assertTrue(r['bounded']['resume_exact'])
                self.assertTrue(r['base_file_unchanged'])
                self.assertFalse(r['full_model_verified'])
                self.assertFalse(r['gpu_verified'])

    def test_rejects_nonfrozen_or_incompatible_storage(self):
        from verification.frozen_storage_gate import frozen_projection
        from axl.runtime import load_torch
        t = load_torch()
        x = t.ones(2,3,dtype=t.float32,requires_grad=True)
        w = t.ones(3,4,dtype=t.bfloat16)
        for bad, tile in [(w.requires_grad_(),2), (w.detach().float(),2),
                          (w.detach(),0), (w.detach(),5),
                          (t.full((3,4),float('inf'),dtype=t.bfloat16),2)]:
            with self.assertRaises(ValueError):
                frozen_projection(x,bad,tile,t)
