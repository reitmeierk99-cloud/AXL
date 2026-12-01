import json
from pathlib import Path
import tempfile
import unittest

from axl.cli import command, options
from axl.compiler import Reader
from axl.dataset import load
from axl.ir import Fault
from axl.tool_objective import conversation
from axl.corpus import windows

PROJECT = Path(__file__).resolve().parents[1]/"examples/inventory-spec/tool-training"
OBJECTIVE = ("lookup",dict(arguments={"sku":"string"},result="i64",errors=["unknown"]))


def invoke(*args):
    return command(options(list(map(str,args))))


class ConversationTests(unittest.TestCase):
    def test_masks_follow_utf8_targets_and_eos(self):
        for outcome in (dict(result=12),dict(error="unknown")):
            row = dict(user="Stock?",call={"lookup":{"sku":"A"}},answer=" yes",**outcome)
            turn = conversation(row,OBJECTIVE,80)
            cols = windows([turn],80)["inputs"]
            ids = [t for t,m in zip(cols["targets"][0],cols["mask"][0]) if m]
            self.assertEqual(bytes(ids[:-1]).decode()," call lookup(A) yes")
            self.assertEqual(ids[-1],257)
        turn = conversation({"user":"\u00bf","answer":"\u00e9"},OBJECTIVE,5)
        self.assertEqual(turn.target_mask,[0,0,1,1,1])
        self.assertEqual(windows([turn],5)["inputs"]["mask"][0],turn.target_mask)

    def test_wrong_sku_and_correct_answer_given_result_are_scored_separately(self):
        from axl.tool_tables import score
        from axl.tool_execution import Fixture
        def complete(prompt, *, until=None):
            output = " call lookup(B)" if until else " yes" if prompt.endswith("lookup(A) result 3") else " no"
            return dict(prompt=prompt,continuation=output,utf8_valid=True,stop_reason="tool_call" if until else "eos")
        result = score(complete,Fixture("lookup",{},"unknown"),dict([OBJECTIVE]),
                       dict(prompt="Stock {arg.sku}?",expect=" yes"),("A",),("result",3))
        self.assertFalse(result["arguments_ok"])
        self.assertTrue(result["answer_given_result_ok"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["transcript"]["reply"]["continuation"]," no")
        self.assertEqual(result["supplied_reply"]["continuation"]," yes")

    def test_invalid_tool_data_and_context(self):
        for fields in (dict(result=True),dict(error="undeclared"),dict(result=1,error="unknown"),
                       dict(result=2**63),dict(result=2,call={"lookup":{"sku":5}})):
            row = dict(user="?",answer=" yes",call={"lookup":{"sku":"A"}})
            with self.subTest(fields=fields), self.assertRaises(Fault):
                conversation(row|fields,OBJECTIVE,100)
        with self.assertRaises(Fault) as caught:
            conversation(dict(user="?",answer="abc"),OBJECTIVE,4)
        self.assertEqual(caught.exception.data["code"],"E-TOOL-CONTEXT")


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder/"project.axl"
        self.original = (PROJECT/"project.axl").read_text().replace("6,67,268,804","1,2")
        self.source.write_text(self.original)
        (self.folder/"model.axl").write_text((PROJECT/"model.axl").read_text().replace("Width = 336","Width = 12"))
        for name in ("train","validation"):
            raw = (PROJECT/f"{name}.jsonl").read_text().splitlines()[:4]
            (self.folder/f"{name}.jsonl").write_text("\n".join(raw)+"\n")

    def run_study(self, dest="out"):
        return invoke("study",self.source,"--case","inventory_checkpoints","--out",self.folder/dest)

    def test_earliest_checkpoint_final_once_and_exact_adamw_resume(self):
        self.source.write_text(self.original.replace(">= 1",">= 0"))
        r = self.run_study()
        out = self.folder/"out"
        self.assertEqual([x["step"] for x in r["development"]],[1,2])
        self.assertEqual(r["selected_step"],1)
        self.assertEqual(r["final"]["model_digest"],r["development"][0]["model_digest"])
        self.assertNotEqual(r["final"]["model_digest"],r["development"][1]["model_digest"])
        self.assertEqual(r["trained_updates"],2)
        for name,extra in (("next",["--resume",out/"selected.axlc","--max-steps","1"]),
                           ("direct",["--max-steps","2"])):
            invoke("build",self.source,"--recipe","inventory_fit","--model-out",self.folder/name,*extra)
        self.assertEqual(load(self.folder/"next","axl-model-2"),load(self.folder/"direct","axl-model-2"))
        with self.assertRaises(Fault):
            self.run_study()

    def test_no_winner_never_runs_final(self):
        r = self.run_study()
        self.assertIsNone(r["selected_step"])
        self.assertIsNone(r["final"])
        self.assertFalse((self.folder/"out"/"final.json").exists())
        self.assertFalse(r["passed"])

    def test_reject_overlap_reversed_schedule_and_invalid_metric(self):
        for before,after in (("1,2","2,1"),("final unseen_stock","final b4_development"),
                             ("require arguments >= 1","require missing >= 1")):
            with self.subTest(after=after), self.assertRaises(Fault):
                Reader(self.original.replace(before,after),self.source).compile()
        self.source.write_text(self.original.replace("1,2]","1,9999]"))
        with self.assertRaises(Fault) as caught:
            self.run_study()
        self.assertEqual(caught.exception.data["code"],"E-STUDY")
        self.assertFalse((self.folder/"out").exists())

    def test_plain_text_control_also_reserves_final_prompts(self):
        self.source.write_text(self.original.replace("objective tool_turns(lookup_stock)",""))
        (self.folder/"train.jsonl").write_text("Stock C3? call lookup_stock(C3) result 3 answer 3")
        (self.folder/"validation.jsonl").write_text("Stock B4? call lookup_stock(B4) result 4 answer 4")
        with self.assertRaises(Fault) as caught:
            self.run_study()
        self.assertEqual(caught.exception.data["code"],"E-SPLIT")
        self.assertEqual(caught.exception.data["actual"],"Stock C3?")

    def test_reserved_final_prompts_and_visible_training_roles(self):
        r = invoke("preview",self.source,"--limit","1")["rows"][0]
        self.assertEqual([x["role"] for x in r["roles"] if x["scored"]],["call","answer","eos"])
        path = self.folder/"train.jsonl"
        path.write_text(path.read_text().replace("Stock A1?","Stock D4?"))
        with self.assertRaises(Fault) as caught:
            self.run_study()
        self.assertEqual(caught.exception.data["code"],"E-SPLIT")
