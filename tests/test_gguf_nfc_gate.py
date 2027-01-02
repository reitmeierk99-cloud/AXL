"""Scoped NFC and stop-decision reporting, independent of external libraries."""
import unittest
from verification.qwen_gguf_vocab_gate import nfc_pair, classify_nfc, compare_stop_decisions


class NFCGateTests(unittest.TestCase):
    def test_policy_preserves_markers_and_flags_and_uses_nfc_not_nfkc(self):
        original = "e\u0301<|im_end|>\u0301Ａ Ⅳ\r\n"
        pair = nfc_pair(original, add_special=False, parse_special=True)
        self.assertEqual(pair['original'], original)
        self.assertEqual(pair['normalized'], "é<|im_end|>\u0301Ａ Ⅳ\r\n")
        self.assertEqual(pair['flags'], {'add_special':False,'parse_special':True})
        self.assertNotEqual(pair['original_sha256'], pair['normalized_sha256'])
        self.assertEqual(nfc_pair("é", add_special=True, parse_special=False)['flags'],
                         {'add_special':True,'parse_special':False})

    def test_classifier_distinguishes_repair_regression_and_reference_change(self):
        pairs={k:nfc_pair("e\u0301",add_special=False,parse_special=True) for k in ('repair','regression','source_change','remaining')}
        expected={k:[1] for k in pairs}
        ref_nfc={**expected,'source_change':[2]}
        raw={'repair':[2],'regression':[1],'source_change':[1],'remaining':[2]}
        nfc={'repair':[1],'regression':[2],'source_change':[2],'remaining':[2]}
        result=classify_nfc(pairs,expected,ref_nfc,raw,nfc)
        self.assertEqual(result['repaired'],['repair'])
        self.assertEqual(result['regressions'],['regression'])
        self.assertEqual(result['reference_changed'],['source_change'])
        self.assertEqual(result['remaining_mismatches'],['regression','source_change','remaining'])
        self.assertFalse(result['all_probes_match'])
        with self.assertRaises(ValueError):
            classify_nfc(pairs,expected,ref_nfc,raw,{})

    def test_separate_caller_stop_and_native_eog(self):
        rows=[(0,4,False,'a'),(1,8,True,'<eos>'),(2,8,True,'<fim>'),(3,2,False,'[PAD3]')]
        result=compare_stop_decisions(rows,[1])
        self.assertEqual(result['counts'],{'both_continue':2,'both_stop':1,'caller_only_stop':0,'native_only_stop':1})
        self.assertEqual(result['disagreements'],[{'id':2,'caller_stop':False,'native_eog':True}])
        with self.assertRaises(ValueError):
            compare_stop_decisions(rows,[4])
