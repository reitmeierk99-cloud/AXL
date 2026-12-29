"""Qualification harness must exercise the real AXL build routes."""
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux peak RSS receipt')
class NativeMemoryGateTests(unittest.TestCase):
    def test_fresh_cli_routes_keep_identical_fixture_and_count_all_eval_rows(self):
        from verification.native_memory_gate import compare_routes
        report = compare_routes(Path(__file__).resolve().parents[1] / 'examples/qwen35-text',
                                vocab=257, tokens=6, train=5, valid=3, tile=3, eval_examples=2)
        self.assertTrue(report['passed'], report)
        self.assertEqual(set(report['routes']), {'dense', 'factorized', 'tiled', 'tiled_batched'})
        self.assertEqual(report['fixture']['vocab'], 257)
        self.assertEqual(report['fixture']['fit_rows'], 12)
        self.assertEqual(report['fixture']['valid_active_tokens'], 4)
        self.assertTrue(report['input_bytes_unchanged'])
        for route in report['routes'].values():
            self.assertEqual(route['updates'], 3)
            self.assertGreater(route['process_peak_rss_bytes'], 0)
            self.assertEqual(len(route['metrics']), 1)
            self.assertEqual(route['base_content_sha256'], report['routes']['dense']['base_content_sha256'])
        r = report['routes']['tiled_batched']
        self.assertEqual(r['eval_batches']['training_eval'], dict(calls=3, max_examples=2, examples=5))
        self.assertEqual(r['loss_tiles']['validation_eval']['projected_rows'], 18)
        self.assertLessEqual(r['loss_tiles']['training']['max_tile_rows'], 3)
        self.assertFalse(report['gpu_verified'])
        self.assertFalse(report['full_pretrained_model_verified'])
        self.assertFalse(report['device_fit_verified'])

    def test_reject_unbounded_experiment_before_generating_data(self):
        from verification.native_memory_gate import compare_routes
        for kwargs in ({'vocab': 248321}, {'tokens': 65}, {'train': 9}, {'valid': 2}, {'tile': 0}):
            with self.assertRaises(ValueError):
                compare_routes(Path('nonexistent'), **kwargs)
