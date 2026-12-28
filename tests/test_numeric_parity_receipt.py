"""Comparison mechanics, using finite known numbers; not simulated GPU evidence."""
import unittest

from verification.numeric_parity_receipt import compare_tensor


class NumericParityReceipt(unittest.TestCase):
    def test_predeclared_elementwise_bound_and_maximum_errors(self):
        ref=[[0.,1.],[100.,-2.]]
        other=[[1e-6,1.000001],[100.001,-2.000001]]
        report=compare_tensor(ref,other)
        self.assertTrue(report['passed'])
        self.assertEqual(report['shape'],[2,2])
        self.assertEqual(report['count'],4)
        self.assertAlmostEqual(report['max_abs'],.001)
        self.assertAlmostEqual(report['max_relative'],.00001)
        self.assertEqual(report['reference_zero_count'],1)

    def test_violations_are_not_hidden_by_other_large_values(self):
        report=compare_tensor([0.,100000.],[3e-6,100000.])
        self.assertFalse(report['passed'])
        self.assertEqual(report['violations'],1)
        self.assertEqual(report['first_violation'],[0])

    def test_shape_nonfinite_and_boolean_fail_closed(self):
        for reference,candidate in (([1.,2.],[[1.,2.]]),([1.],[float('nan')]),
                ([True],[1.]),([[1.],[2.,3.]],[[1.],[2.,3.]]),([],[])):
            with self.subTest(reference=reference,candidate=candidate),self.assertRaises(ValueError):
                compare_tensor(reference,candidate)

    def test_exact_initialization_does_not_accept_small_change(self):
        self.assertFalse(compare_tensor([1.],[1.0000001],exact=True)['passed'])
        self.assertTrue(compare_tensor([1.],[1.],exact=True)['passed'])
