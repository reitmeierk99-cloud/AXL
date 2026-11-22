import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

from axl.cli import command, environment, options
from axl.compiler import Reader
from axl.dataset import bind_model_payload, load
from axl.decode import DecodeSession
from axl.identity import Graph
from axl.ir import Fault
from axl.runtime import execution_precision

EX = Path(__file__).resolve().parents[1] / "examples/qwen35-text"


class GenerationPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(EX/"tiny",self.root,dirs_exist_ok=True)
        self.src = self.root/"text.axl"
        shutil.copyfile(EX/"text.axl",self.src)
        self.source = self.src.read_text()
        self.reader,self.fn = self.compile(self.source)
        self.model = self.root/"model.json"

    def compile(self, source):
        reader = Reader(source,self.src)
        return reader,reader.compile()["QwenText.forward"]

    def test_stack_preserves_explicit_graph_and_model(self):
        blocks = ["LinearBlock"]*3+["FullBlock"]
        layers = blocks*8
        fields = ", ".join(f"l{i}:{m}.params" for i,m in enumerate(layers))
        explicit = self.source.replace("stack l = [LinearBlock,LinearBlock,LinearBlock,FullBlock] * 8",fields)
        lines = [f"let h{i} = {m}.forward(p.l{i},{'x' if i==0 else 'h'+str(i-1)})" for i,m in enumerate(layers)]
        explicit = explicit.replace("return unit(stack(l,p,x),p.norm)","\n".join(lines)+"\nreturn unit(h31,p.norm)")
        expanded,_ = self.compile(explicit)
        self.assertEqual(Graph(expanded).entries,Graph(self.reader).entries)
        self.src.write_text(explicit)
        command(options(["import-weights",str(self.src),"--out",str(self.model)]))
        with execution_precision("f32"):
            t,env = environment()
            bind_model_payload(load(self.model,"axl-model-2"),{"tokens":[[1]]},self.reader,self.fn,t,env)
        for bad in ("[] * 8","[Missing] * 8","[FullBlock] * 0","[FullBlock] * 1025"):
            with self.assertRaises(Fault):
                self.compile(self.source.replace("[LinearBlock,LinearBlock,LinearBlock,FullBlock] * 8",bad))

    def test_compact_cache_and_last_row_only(self):
        command(options(["import-weights",str(self.src),"--out",str(self.model)]))
        with execution_precision("f32"):
            t,env = environment()
            ids = t.tensor([[1,2,3,4],[7,8,9,10]])
            args,_,_ = bind_model_payload(load(self.model,"axl-model-2"),{"tokens":ids.tolist()},self.reader,self.fn,t,env)
            def session(mode):
                return DecodeSession(self.reader.functions,self.fn,args,t,self.reader,mode)
            cached,full = session("incremental"),session("full")
            for chunk,capacity in [(ids,4),(ids[:,:2],8)]:
                terminal = []
                def trace(fn,slot,ins,value):
                    if fn is self.fn and slot==fn.output:
                        terminal.append(tuple(value.shape))
                actual = cached.push(chunk,last_only=True,trace=trace)
                gold = full.push(chunk)
                t.testing.assert_close(actual,gold[:,-1:],rtol=1e-5,atol=2e-6)
                self.assertEqual(terminal,[(2,1,43)])
                # 8 attention layers, K and V, batch 2, one KV head, depth 16, FP32.
                self.assertEqual(cached.cache.kv_bytes(),8*2*2*capacity*16*4)
            self.assertEqual(len(cached.cache.kv_sites),16)

    @unittest.skipUnless(importlib.util.find_spec("transformers"),"optional qwen-reference extra")
    def test_reference_divergence_names_layer(self):
        self.src.write_text(self.source.replace("* silu(z)", "* sigmoid(z)"))
        plan = (EX/"performance.axl").read_text().replace('profile "tiny"','profile "."').replace("tokens 64 repeats 3","tokens 2 repeats 1")
        (self.root/"benchmark-prompts.json").write_text("[[1,2,3]]")
        bench = self.root/"perf.axl"
        bench.write_text(plan)
        with self.assertRaises(Fault) as failed:
            command(options(["benchmark",str(bench)]))
        self.assertEqual(failed.exception.data["code"],"E-BENCHMARK-PARITY")
        self.assertEqual(failed.exception.data["first_mismatching_layer"],0)

