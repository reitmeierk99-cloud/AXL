from collections import Counter
import json
import unittest

from axl.compiler import Reader
from axl.conversation_tables import examples
from verification.inventory_order import ARMS, PROJECT, schedule


class InventoryOrderTest(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(s) for s in (PROJECT / 'train.jsonl').read_text().splitlines()]

    def test_matched_batches_and_exposures(self):
        for seed in (17, 29):
            reference = schedule(self.rows, seed, ARMS[0])
            for arm in ARMS:
                batches = schedule(self.rows, seed, arm)
                symbols = ''.join('L' if 'call' in self.rows[b[0]] else 'D' for b in batches)
                kind, order = arm.split('-')
                expected = order * 48 if kind == 'alternate' else order[0] * 48 + order[1] * 48
                self.assertEqual(symbols, expected)
                self.assertEqual(Counter(i for batch in batches for i in batch), {i: 24 for i in range(8)})
                for lookup in (False, True):
                    def stream(seq):
                        return [b for b in seq if ('call' in self.rows[b[0]]) == lookup]
                    self.assertEqual(stream(batches), stream(reference))
                    for batch in stream(batches):
                        self.assertEqual(len(batch), 2)
                        self.assertTrue(all(('call' in self.rows[i]) == lookup for i in batch))
        self.assertNotEqual(schedule(self.rows, 17, ARMS[0]), schedule(self.rows, 29, ARMS[0]))

    def test_exact_training_cases_and_separate_transfer_prompts(self):
        path = PROJECT / 'project.axl'
        reader = Reader(path.read_text(), path)
        reader.compile()
        recipe = reader.recipes['ordered']
        self.assertFalse(recipe.shuffle)
        self.assertEqual(recipe.batch_size, 2)
        self.assertEqual(recipe.epochs, 2)
        known, transfer = [], []
        for group, row in examples(reader.tests['ordering'].groups, *recipe.objective):
            target = known if group['tags'][0].startswith('known_') else transfer
            target.append(row)
        self.assertCountEqual(self.rows, known)
        self.assertTrue({r['user'] for r in known}.isdisjoint(r['user'] for r in transfer))
        self.assertEqual(len(transfer), 6)
