import unittest
from unittest.mock import patch

from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import WeightChecks, bind, execute, load_torch, train
from axl.starter import NUMERIC


class TrainingWeightChecks(unittest.TestCase):
    def setUp(self):
        self.torch = load_torch()
        self.reader = Reader(NUMERIC, "model.axl")
        self.program = self.reader.compile()
        self.loss = self.program["loss"]
        self.args, self.leaves = bind(self.loss, {
            "p": {"w": [[1], [2]]}, "x": [[0, 1]], "target": [[3]]
        }, self.torch)
        self.weight = self.leaves["p.w"]
        self.checks = WeightChecks([self.weight])

    def forward(self):
        return execute(self.program, self.loss, self.args, self.torch, self.reader,
                       weight_checks=self.checks)

    def test_nested_reads_reuse_each_successful_optimizer_check(self):
        scans = []
        original = self.torch.isfinite

        def scan(value):
            if value is self.weight:
                scans.append(value._version)
            return original(value)

        with patch.object(self.torch, "isfinite", side_effect=scan):
            for step in range(3):
                train(self.program, self.loss, self.args, self.leaves, ["p.w"], [],
                      1, 0.1, step, self.torch, self.reader, weight_checks=self.checks)
        self.assertEqual(len(scans), 4)  # First read and three optimizer writes.
        self.assertEqual(len(set(scans)), 4)

    def test_alias_mutation_replacement_and_recovery(self):
        self.forward()
        self.weight.detach().view(-1)[0] = float("nan")
        with self.assertRaises(Fault) as caught:
            self.forward()
        self.assertEqual(caught.exception.data["code"], "E-NUMERIC")
        self.assertEqual(caught.exception.data["location"]["definition"], "Linear.forward")
        self.weight.fill_(0)
        self.assertEqual(self.forward().item(), 9)
        self.args[0]["w"] = self.torch.full_like(self.weight, float("inf"))
        with self.assertRaises(Fault):
            self.forward()

    def test_unversioned_tensors_are_checked_on_every_read(self):
        with self.torch.inference_mode():
            weight = self.torch.ones(1)
            checks = WeightChecks([weight])
            self.assertTrue(checks.is_finite(weight, self.torch))
            weight.fill_(float("-inf"))
            self.assertFalse(checks.is_finite(weight, self.torch))
