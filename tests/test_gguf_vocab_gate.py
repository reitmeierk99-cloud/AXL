"""Native receipt classification; no external converter needed for these tests."""
import unittest
from verification.qwen_gguf_vocab_gate import classify_rows, compare_token_probes


class NativeVocabGateTests(unittest.TestCase):
    def test_distinguishes_allocated_tail_from_genuine_ids_and_eog(self):
        native=[(0,4,False,'a'),(1,8,True,'<eos>'),(2,8,True,'<fim>'),(3,2,False,'[PAD3]')]
        report=classify_rows({0:'a',1:'<eos>',2:'<fim>'},native,4,[1])
        self.assertEqual(report['genuine_id_mismatch_count'],0)
        self.assertEqual(report['unused_tail_count'],1)
        self.assertEqual(report['invalid_tail_count'],0)
        self.assertEqual(report['native_only_eog_ids'],[2])
        self.assertEqual(report['caller_only_stop_ids'],[])
        self.assertFalse(report['stop_sets_equal'])

    def test_rejects_truncated_or_duplicate_rows_and_reports_invalid_tail(self):
        with self.assertRaises(ValueError):
            classify_rows({0:'a'},[(0,4,False,'a')],2,[])
        with self.assertRaises(ValueError):
            classify_rows({0:'a'},[(0,4,False,'a'),(0,2,False,'[PAD1]')],2,[])
        report=classify_rows({0:'a'},[(0,4,False,'b'),(1,4,False,'[PAD1]')],2,[])
        self.assertEqual(report['genuine_id_mismatch_count'],1)
        self.assertEqual(report['invalid_tail_count'],1)

    def test_compare_probes_separates_flag_controls_and_reports_differences(self):
        expected={'plain':[5,6],'role_parse':[7]}
        observed={'plain':[5,6],'role_parse':[8],'role_literal':[9,10]}
        result=compare_token_probes(expected, observed)
        self.assertEqual(result['matched'],['plain'])
        self.assertEqual(result['mismatches'],[{'label':'role_parse','publisher_ids':[7],'native_ids':[8]}])
        self.assertEqual(result['controls'],{'role_literal':[9,10]})
        with self.assertRaises(ValueError):
            compare_token_probes(expected, {'plain':[5,6]})
