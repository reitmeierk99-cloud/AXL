"""Fixed-budget crossed-SKU dataset construction, without model training."""
from collections import Counter
import unittest

from verification.inventory_recombination import rows, schedule, TRAIN_SKUS, HELD_OUT_SKUS

class InventoryRecombination(unittest.TestCase):
    def test_crossed_training_and_held_out_pairs(self):
        definitions, lookups = rows()
        self.assertEqual(len(definitions), 4)
        self.assertEqual(len(lookups), 12)
        skus = Counter(row["call"]["lookup_stock"]["sku"] for row in lookups)
        self.assertEqual(skus, Counter({sku: 2 for sku in TRAIN_SKUS}))
        self.assertFalse(set(skus) & set(HELD_OUT_SKUS))
        for sku in HELD_OUT_SKUS:
            self.assertGreaterEqual(sum(s[0] == sku[0] for s in skus), 2)
            self.assertGreaterEqual(sum(s[1] == sku[1] for s in skus), 2)

    def test_balanced_alternation_reproducible_exposures(self):
        first = schedule(17)
        self.assertEqual(first, schedule(17))
        self.assertNotEqual(first, schedule(29))
        self.assertEqual(len(first), 384)
        for i in range(0, len(first), 4):
            self.assertTrue(all("call" not in r for r in first[i:i+2]))
            self.assertTrue(all("call" in r for r in first[i+2:i+4]))
        definitions = Counter(r["user"] for r in first if "call" not in r)
        lookups = Counter((r["call"]["lookup_stock"]["sku"],r["result"]) for r in first if "call" in r)
        self.assertEqual(set(definitions.values()), {48})
        self.assertEqual(set(lookups.values()), {16})
