import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from types import SimpleNamespace
import unittest

from axl.compiler import Reader
from axl.ir import Fault
from axl.tool_execution import Fixture, call_end, run_bound, turn
from axl.tool_tables import score

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "examples/inventory-spec/inventory.axl"
SIGNATURES = {"lookup": {"arguments": {"sku":"string"}, "result":"i64", "errors":["missing"]}}
FIXTURE = Fixture("lookup", {("A",): ("result",8)}, "missing")


def scripted(first, answer=" answer 8", *, valid=True, stop="eos"):
    def complete(prompt, *, until=None):
        output = first if until else answer
        return dict(prompt=prompt, continuation=output, utf8_valid=valid,
                    stop_reason="tool_call" if until and until(output) else stop,
                    generated_ids=list(output.encode()))
    return complete


class ToolTests(unittest.TestCase):
    def test_wire_types_and_quoted_delimiters(self):
        text = r' call read("x),\"y",-9223372036854775808,false)'
        signature = {"read":dict(arguments={"k":"string","n":"i64","ok":"bool"},result="bool",errors=[])}
        key = ('x),"y',-2**63,False)
        fixture = Fixture("read", {key:("result",True)},None)
        self.assertEqual(call_end(text),len(text))
        trace = turn(scripted(text),"?",{"read":fixture},signature)
        self.assertIsNone(trace["failure"])
        self.assertEqual(trace["reply"]["prompt"],"?" + text + " result true")
        for bad in (text.replace(str(-2**63),str(2**63)),text.replace("false","0"),text+" extra"):
            with self.subTest(bad=bad):
                trace = turn(scripted(bad),"?",{"read":fixture},signature)
                self.assertIsNone(trace["outcome"])
                self.assertIsNotNone(trace["failure"])

    def test_dispatch_requires_complete_valid_bound_call(self):
        for text, fixture, valid, expected in (
            (" call lookup(A",FIXTURE,True,"incomplete_call"),
            (" call other(A)",FIXTURE,True,"unbound_tool"),
            (" call lookup(A,B)",FIXTURE,True,"invalid_arguments"),
            (" call lookup(A)",FIXTURE,False,"invalid_utf8"),
            (" call lookup(B)",Fixture("lookup",{},None),True,"unmapped_arguments"),
        ):
            with self.subTest(text=text):
                trace = turn(scripted(text,valid=valid),"?",{"lookup":fixture},SIGNATURES)
                self.assertEqual(trace["failure"],expected)
                self.assertIsNone(trace["outcome"])
        missing = turn(scripted(" call lookup(B)"),"?",{"lookup":FIXTURE},SIGNATURES)
        self.assertEqual(missing["outcome"],dict(kind="error",value="missing"))

    def test_table_scores_correct_stage_and_exact_eos(self):
        row = dict(prompt="Stock {arg.sku}?",expect=" answer {result}")
        cases = [
            (scripted(" call lookup(A)"),None),
            (scripted(" answer 8"),"call"),
            (scripted(" call lookup(B)"),"arguments"),
            (scripted(" call lookup(A)",answer=" answer 1"),"answer"),
            (scripted(" call lookup(A)",stop="context_limit"),"answer")]
        for complete, stage in cases:
            with self.subTest(stage=stage):
                r = score(complete,FIXTURE,SIGNATURES,row,("A",),("result",8))
                self.assertEqual(r["failed_stage"],stage)
        direct = dict(prompt="Hi",expect=" hello")
        self.assertTrue(score(scripted(" hello"),FIXTURE,SIGNATURES,direct,(),None)["passed"])
        self.assertEqual(score(scripted(" call lookup(A)"),FIXTURE,SIGNATURES,direct,(),None)["failed_stage"],"unexpected_call")

    def test_fixture_and_table_static_diagnostics(self):
        source = INVENTORY.read_text()
        for old,new,code in (
            ('("C3") -> 8','("C3") -> "8"',"E-TOOL-TYPE"),
            ('("C3") -> 8','("C3") -> 8 ("C3") -> 3',"E-TOOL"),
            ("missing unknown_sku","missing unexpected","E-TOOL"),
            ("[held_out_sku,single_digit]","[]","E-TOOL-TABLE"),
            ("[0,1,2,3,4,5,6,7,8,9]","[0,0]","E-TOOL-TABLE"),
            ("{arg.sku}","{arg.nope}","E-TOOL-TABLE"),
        ):
            with self.subTest(new=new), self.assertRaises(Fault) as caught:
                Reader(source.replace(old,new),INVENTORY).compile()
            self.assertEqual(caught.exception.data["code"],code)

    def test_table_and_replay_in_fresh_processes_with_repository_weights(self):
        # Use the trained routing example, with an explicit expectation of a direct answer.
        examples = ROOT / "examples"
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for filename in ("orders.axl","order_model.axl","orders.model.json"):
                (folder/filename).write_bytes((examples/filename).read_bytes())
            source = folder/"orders.axl"
            with source.open("a") as out:
                out.write("""
tool lookup(sku:string) -> i64 errors [missing]
fixture shelf for lookup { missing missing }
test routing for generation dispatch {
    table shelf {
        group east tags [no_tool] direct prompt "PACK PIN/1/EAST -> " expect "EAST"
    }
}
""")
            def cli(action, *args):
                return subprocess.run([sys.executable,"-B","-m","axl",action,str(source),*args],
                                      cwd=ROOT,capture_output=True,text=True,check=True)
            report = json.loads(cli("test","--case","routing","--row","east/1/1").stdout)
            self.assertEqual(report["tests"][0]["coverage"]["no_tool"],dict(passed=1,total=1))
            receipt = folder/"turn.json"
            receipt.write_text(cli("generate","--fixture","shelf","--prompt","PACK PIN/1/EAST -> ").stdout)
            replay = json.loads(cli("generate","--replay",str(receipt)).stdout)
            self.assertTrue(replay["reproduced"])
            self.assertEqual(replay["transcript"]["first"]["continuation"],"EAST")

    def test_replay_checks_weights_source_and_transcript(self):
        reader = SimpleNamespace(tool_fixtures={"shelf":FIXTURE},tool_contracts=SIGNATURES,
                                 source_digest=lambda: "source")
        meta = dict(model_digest="model",policy={"seed":0},generation="reply")
        complete = scripted(" call lookup(A)")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"receipt.json"
            receipt = run_bound(SimpleNamespace(fixture=["shelf"],replay=None),reader,complete,meta,"?")
            path.write_text(json.dumps(receipt))
            replay = SimpleNamespace(fixture=None,replay=path)
            self.assertTrue(run_bound(replay,reader,complete,meta,None)["reproduced"])
            for other in (dict(meta,model_digest="other"),dict(meta,policy={"seed":1}),dict(meta,adapter_digest="adapter")):
                with self.assertRaises(Fault) as error:
                    run_bound(replay,reader,complete,other,None)
                self.assertEqual(error.exception.data["code"],"E-REPLAY")
            receipt["transcript"]["outcome"]["value"] = 999
            path.write_text(json.dumps(receipt))
            with self.assertRaises(Fault):
                run_bound(replay,reader,complete,meta,None)
