from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axl.cli import command, options
from axl.compiler import Reader
from axl.corpus import read_documents
from axl.ir import Fault


ROOT = Path(__file__).resolve().parents[1] / "examples/inventory-spec"
SOURCE = ROOT / "capabilities/project.axl"


def run(*args):
    return command(options(list(map(str,args))))


class GeneratedConversations(unittest.TestCase):
    def test_baseline_equals_prior_training_and_preview_shows_expansion(self):
        reader = Reader(SOURCE.read_text(),SOURCE)
        reader.compile()
        train, valid, paths = read_documents(SOURCE,reader.recipes["baseline"])
        self.assertEqual(paths,[])
        for rows,file in [(train,"train.txt"),(valid,"validation.txt")]:
            self.assertEqual(rows,(ROOT/"training-804"/file).read_text().splitlines())
        preview = run("preview",SOURCE,"--recipe","candidate","--limit","1")
        self.assertEqual(sum(preview["group_counts"].values()),351)
        self.assertEqual(preview["windows"],351)
        self.assertEqual(preview["rows"][0]["conversation"],
                         dict(user="Stock A1?",call={"lookup_stock":{"sku":"A1"}},result=0,answer=" answer 0"))

    def test_literal_and_family_reservations_reject_leaks(self):
        original = SOURCE.read_text()
        for before,after in [
            ('[("A1"),("A2")','[("C3"),("A2")'),
            ('10,11,12,13','10,11,19,13'),
            ('results [0,2,5,7,9]','results [0,2,5,7,42]'),
            ('wording count args','wording availability args'),
            ('"Count {arg.sku}?"','"Available {arg.sku}?"'),
            ('reserve final result [19,42]','reserve final result [19,43]'),
        ]:
            with self.subTest(after=after), self.assertRaises(Fault) as caught:
                Reader(original.replace(before,after),SOURCE).compile()
            self.assertEqual(caught.exception.data["code"],"E-SPLIT")

    def test_duplicate_interventions_and_invalid_range(self):
        for before,after,code in [
            ('"Y4"','"Y3"',"E-TOOL-TABLE"),
            ('range(0,9)','range(9,0)',"E-TOOL-TABLE"),
            ('"Explain SKU."','"SKU stands for?"',"E-TOOL-TABLE"),
            ('require group multi','require group missing_tag',"E-STUDY"),
            ('"Available {arg.sku}?"','"Stock {arg.sku}?"',"E-STUDY"),
        ]:
            with self.subTest(after=after), self.assertRaises(Fault) as caught:
                Reader(SOURCE.read_text().replace(before,after),SOURCE).compile()
            self.assertEqual(caught.exception.data["code"],code)

    def test_rate_minimum_selection_and_independent_final_gate(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"model.axl").write_text((ROOT/"tool-training/model.axl").read_text().replace("Width = 336","Width = 12"))
            source = folder/"project.axl"
            text = SOURCE.read_text().replace("../tool-training/model.axl","model.axl").replace("[6,67,268,804]","[1,2]")
            text = text.replace("test acceptance updates 804", "test acceptance updates 2")
            text = text.replace(">= 1 cases 2",">= 0 cases 2")
            def study(name, program):
                source.write_text(program)
                return run("study",source,"--case","baseline_study","--out",folder/name,"--keep-last")
            passing = study("pass",text)
            self.assertEqual(passing["selected_step"],1)
            self.assertTrue(passing["passed"])
            self.assertTrue((folder/"pass"/passing["last_model"]).is_file())
            few = study("few",text.replace("group direct end_to_end >= 0 cases 2","group direct end_to_end >= 0 cases 3"))
            self.assertIsNone(few["selected_step"])
            self.assertIsNone(few["final"])
            gate = few["development"][0]["requirements"][-1]
            self.assertTrue(gate["rate_met"])
            self.assertFalse(gate["minimum_met"])
            final = study("final",text.replace('["SKU stands for?","Explain SKU."]','"SKU stands for?"'))
            self.assertEqual(final["selected_step"],1)
            self.assertFalse(final["passed"])
            self.assertFalse(final["final"]["requirements"][-1]["minimum_met"])
            self.assertEqual(final["development"][0]["model_digest"],final["final"]["model_digest"])
