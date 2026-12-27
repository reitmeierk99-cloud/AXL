"""Frozen fictional carton classifier protocol tests (no user/employer data)."""
from collections import Counter
from pathlib import Path
import unittest

from verification.carton_classifier import split_rows, score, PROJECT
from axl.compiler import Reader


class CartonClassifierProtocol(unittest.TestCase):
    def test_lot_separation_and_balanced_rows(self):
        splits = split_rows()
        self.assertEqual(tuple(map(len, splits.values())), (384,128,128))
        all_rows = [r for items in splits.values() for r in items]
        self.assertEqual(len({tuple(r["x"]) for r in all_rows}),640)
        for name, lots in zip(splits, (range(12),range(12,16),range(16,20)), strict=True):
            self.assertEqual({r["lot"] for r in splits[name]},set(lots))
            self.assertEqual(Counter(r["labels"] for r in splits[name]),
                             Counter({0:16*len(lots),1:8*len(lots),2:8*len(lots)}))
        self.assertEqual(splits,split_rows())

    def test_oracle_and_distractors(self):
        for rows in split_rows().values():
            grouped={}
            for r in rows:
                x,y,d1,d2=r["x"]
                self.assertEqual(max(range(3),key=[abs(x+y),x-y,y-x].__getitem__),r["labels"])
                grouped.setdefault((r["lot"],r["rep"]),set()).add((d1,d2))
            self.assertTrue(all(len(x)==1 for x in grouped.values()))

    def test_score_requires_total_and_each_class(self):
        labels=[0]*64+[1]*32+[2]*32
        result=score(labels,labels)
        self.assertEqual(result["correct"],128)
        self.assertTrue(result["passed"])
        # One poor class can fail despite reaching the overall threshold.
        self.assertFalse(score(labels, labels[:121]+[0]*7)["passed"])
        self.assertTrue(score(labels,labels[:58]+[1]*6+labels[64:122]+[0]*6)["passed"])
        with self.assertRaises(ValueError):
            score(labels,labels[:-1])
        with self.assertRaises(ValueError):
            score(labels,labels[:-1]+[3])

    def test_source_compiles(self):
        path=PROJECT/"model.axl"
        reader=Reader(path.read_text(),path)
        reader.compile()
