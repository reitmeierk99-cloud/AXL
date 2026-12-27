"""Protocol gates for the balanced crossed-symbol study; no weights needed."""
from collections import Counter
import unittest

from verification.inventory_balanced_grid import (
    partition, schedule, initialized_model, summarize, fixture_control,
    LETTERS, DIGITS, STEPS, INIT_OFFSETS,
)


class BalancedGrid(unittest.TestCase):
    def test_balanced_disjoint_splits(self):
        universe = {a+b for a in LETTERS for b in DIGITS}
        for k in range(6):
            splits = partition(k)
            self.assertEqual(set().union(*(set(s) for s in splits)), universe)
            self.assertEqual(tuple(map(len,splits)), (18,6,12))
            for keys, n in zip(splits,(3,1,2),strict=True):
                self.assertEqual(Counter(s[0] for s in keys),Counter(dict.fromkeys(LETTERS,n)))
                self.assertEqual(Counter(s[1] for s in keys),Counter(dict.fromkeys(DIGITS,n)))

    def test_fixed_budget_six_per_lookup_no_heldout_leak(self):
        train,dev,held = partition(0)
        one = schedule(17)
        self.assertEqual(one,schedule(17))
        self.assertNotEqual(one,schedule(29))
        self.assertEqual(len(one),STEPS*2)
        for i in range(0,len(one),4):
            self.assertTrue(all("call" not in r for r in one[i:i+2]))
            self.assertTrue(all("call" in r for r in one[i+2:i+4]))
        lookup = Counter((r["call"]["lookup_stock"]["sku"],r["result"]) for r in one if "call" in r)
        self.assertEqual(lookup,Counter({(sku,v):6 for sku in train for v in (0,8)}))
        self.assertFalse({s for s,v in lookup} & set(dev+held))
        self.assertEqual(set(Counter(r["user"] for r in one if "call" not in r).values()),{54})
        self.assertTrue(all(r["user"].startswith("Stock ") for r in one if "call" in r))

    def test_initialization_factors_are_distinct_and_repeatable(self):
        import re
        a,b = [initialized_model(i) for i in INIT_OFFSETS]
        self.assertNotEqual(a,b)
        self.assertEqual(a,initialized_model(INIT_OFFSETS[0]))
        self.assertEqual(re.sub(r"xavier_uniform\(\d+\)","xavier_uniform(SEED)",a),
                         re.sub(r"xavier_uniform\(\d+\)","xavier_uniform(SEED)",b))
        seeds_a = set(re.findall(r"xavier_uniform\((\d+)\)",a))
        seeds_b = set(re.findall(r"xavier_uniform\((\d+)\)",b))
        self.assertEqual(len(seeds_a),8)
        self.assertEqual(len(seeds_b),8)
        self.assertFalse(seeds_a & seeds_b)

    def test_axl_project_matches_frozen_partition(self):
        from axl.compiler import Reader
        from verification.inventory_balanced_grid import PROJECT
        path = PROJECT / "project.axl"
        r = Reader(path.read_text(),path)
        r.compile()
        train,dev,held = map(set,partition(0))
        transfer = r.tests["grid_transfer"].groups
        development = r.tests["grid_development"].groups
        for g in development:
            self.assertEqual({key[0] for key in g["keys"]},dev)
        for g in transfer:
            name = g["name"]
            if name.startswith("familiar"):
                self.assertEqual({key[0] for key in g["keys"]},train)
            elif name.startswith("heldout"):
                self.assertEqual({key[0] for key in g["keys"]},held)
            elif name == "new_digit":
                self.assertEqual({key[0] for key in g["keys"]},{"K7","L7"})
        self.assertEqual(sum(len(g["keys"])*len(g["outcomes"]) for g in transfer),128)
        self.assertEqual(sum(len(g["keys"])*len(g["outcomes"]) for g in development),24)

    def test_pair_denominator_and_wrong_sku_control(self):
        right,wrong = fixture_control()
        self.assertTrue(right["passed"])
        self.assertFalse(wrong["passed"])
        self.assertEqual(wrong["failed_stage"],"arguments")
        self.assertEqual(wrong["transcript"]["outcome"],{"kind":"error","value":"unknown_sku"})
        self.assertTrue(wrong["answer_given_result_ok"])  # teacher-forced answer is not end-to-end.
        # Both quantity variants of one pair must pass; repeated variants are not distinct pairs.
        a = dict(right,row="grid/1/1",tags=["grid"])
        b = dict(wrong,row="grid/1/2",tags=["grid"])
        c = dict(right,row="grid/2/1",tags=["grid"])
        d = dict(right,row="grid/2/2",tags=["grid"])
        result = summarize([a,b,c,d])["grid"]
        self.assertEqual(result["rows"],{"correct":3,"total":4})
        self.assertEqual(result["pairs"],{"correct":1,"total":2})
        self.assertEqual(result["arguments"]["correct"],3)
        self.assertEqual(result["answer_given_expected"]["correct"],4)
        self.assertEqual(result["actual_tool_reply"]["correct"],4)
