import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from axl.cli import command, options
from axl.compiler import Reader
from axl.corpus import read_corpora
from axl.ir import Fault
from axl.text_stream import MAX_RECORD_BYTES, shuffled_index, window_store


def call(*args):
    return command(options(list(map(str,args))))


class StreamText(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        call("init",self.root,"--template","text")
        self.src = self.root/"model.axl"
        source = self.src.read_text().replace("epochs 4","epochs 2")
        start = source.index("fn loss")
        end = source.index("text bytes")
        score = source[start:end].replace("fn loss","fn score").replace("masked_cross_entropy","masked_accuracy")
        self.src.write_text(source[:end]+score+source[end:].replace("loss loss","loss loss metric score"))
        self.train = self.root/"train.jsonl"
        self.train.write_bytes(b"\xef\xbb\xbf"+b"\r\n".join(json.dumps(dict(message=s)).encode() for s in ("A","héllo world","","ABCDEFGHIJKLMNOPQ")))
        (self.root/"validation.jsonl").write_text('{"message":"check"}\n{"message":"longer validation text"}\n')
        self.model = self.root/"model.axlw"

    def build(self,*args):
        return call("build",self.src,"--model-out",self.model,*args)

    def test_windows_mask_metrics_and_weights_match_dense(self):
        self.src.write_text(self.src.read_text().replace("shuffle true","shuffle false"))
        reader = Reader(self.src.read_text(),self.src)
        reader.compile()
        recipe = reader.recipes["fit_data"]
        train,valid,_ = read_corpora(self.src,recipe)
        with window_store(self.src,recipe) as (a,b,_):
            for stream,dense in ((a,train),(b,valid)):
                self.assertEqual(stream.raw(range(stream.rows)),dense)
        dense = self.build()
        original = self.model.read_bytes()
        stream = self.build("--stream-text")
        self.assertEqual(original,self.model.read_bytes())
        for a,b in zip(dense["metrics"],stream["metrics"],strict=True):
            for key in a:
                if isinstance(a[key],float):
                    self.assertAlmostEqual(a[key],b[key],places=11)
                else:
                    self.assertEqual(a[key],b[key])
        self.assertEqual(call("plan",self.src,"--stream-text")["rows"],stream["training_rows"])

    def test_shuffled_restart_and_changed_source_data(self):
        ck = self.root/"state.axlc"
        self.build("--stream-text")
        expected = self.model.read_bytes()
        stop = self.build("--stream-text","--max-steps","1","--checkpoint",ck)
        batch = call("preview",self.src,"--stream-text","--batch","2")
        self.assertEqual(stop["text_stream"]["next_id"],batch["rows"][0]["id"])
        self.build("--stream-text","--max-steps","2")
        expected_next = self.model.read_bytes()
        self.build("--stream-text","--resume",ck,"--max-steps","1")
        self.assertEqual(self.model.read_bytes(),expected_next)
        args = ["build",str(self.src),"--stream-text","--resume",str(ck),"--model-out",str(self.model)]
        proc = subprocess.run([sys.executable,"-m","axl",*args],capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["complete"])
        self.assertEqual(self.model.read_bytes(),expected)
        with self.train.open("ab") as f:
            f.write(b'\n{"message":"changed"}')
        with self.assertRaises(Fault) as error:
            self.build("--stream-text","--resume",ck)
        self.assertEqual(error.exception.data["code"],"E-CHECKPOINT")

    def test_budget_mapping_overlap_and_trace_diagnostics(self):
        cases = [(b'{"message":"check"}',"E-SPLIT"),(b'{"wrong":"x"}',"E-FIELD"),
                 (b'x'*(MAX_RECORD_BYTES+1),"E-TEXT-BUDGET"),(b'\xff',"E-UTF8")]
        for contents,code in cases:
            self.train.write_bytes(contents)
            with self.assertRaises(Fault) as error:
                call("plan",self.src,"--stream-text")
            self.assertEqual(error.exception.data["code"],code)
        with self.assertRaises(Fault) as error:
            self.build("--stream-text","--trace-updates")
        self.assertEqual(error.exception.data["code"],"E-TEXT-STREAM")

    def test_sampler_is_a_permutation(self):
        for n in (1,2,3,7,16,17,1001):
            for epoch in (0,1):
                indices = [shuffled_index(i,n,17,epoch) for i in range(n)]
                self.assertEqual(sorted(indices),list(range(n)))
