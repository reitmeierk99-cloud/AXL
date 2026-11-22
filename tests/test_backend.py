"""Each invocation runs the installed interpreter in a new OS process."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"

def cli(action, source, inputs, entry, *options, error=None):
    proc = subprocess.run([sys.executable,"-m","axl",action,str(source),"--inputs",str(inputs),
                           "--entry",entry,*map(str,options)],cwd=ROOT,capture_output=True,text=True)
    if error:
        assert proc.returncode!=0 and json.loads(proc.stderr)["code"]==error, proc.stderr
        return
    if proc.returncode:
        raise AssertionError(proc.stderr)
    return json.loads(proc.stdout)

class EagerBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from axl.runtime import load_torch
        load_torch()

    def test_vector_and_frozen_input(self):
        src, inp = EX/"vector.axl", EX/"vector.json"
        self.assertEqual(cli("run",src,inp,"step")["result"],[4,10])
        res=cli("train",src,inp,"loss","--lr",".25","--trainable","w","--observe-grad","x")
        self.assertEqual(res["steps"],[{"step":1,"loss":14,"after":12.75,
                                       "gradients":{"w":[1,2],"x":[4,5]}}])
        self.assertEqual(res["values"],{"x":[1,2],"w":[2.75,3.5]})

    def test_linear_and_frozen_data(self):
        src = EX/"linear.axl"
        self.assertEqual(cli("run",src,EX/"linear-forward.json","Linear.forward")["result"],[[1],[2]])
        r=cli("train",src,EX/"linear.json","loss","--lr",".25","--trainable","p.w")
        self.assertEqual(r["steps"][0],dict(step=1,loss=2.5,after=1.40625,gradients={"p.w":[[1],[2]]}))
        self.assertEqual(r["values"]["p.w"],[[.75],[1.5]])
        self.assertEqual(r["values"]["x"],[[1,0],[0,1]])
        self.assertEqual(r["values"]["target"],[[0],[0]])

    def test_checkpoint_in_fresh_process(self):
        with tempfile.TemporaryDirectory() as td:
            ck=Path(td)/"checkpoint.json"
            args=("train",EX/"linear.axl",EX/"linear.json","loss","--lr",".25","--trainable","p.w")
            cli(*args,"--checkpoint",ck)
            resumed=cli(*args,"--resume",ck)
            direct=cli(*args,"--steps",2)
            self.assertEqual(resumed["values"],direct["values"])
            self.assertEqual(resumed["steps"],direct["steps"][1:])
            self.assertEqual(resumed["values"]["p.w"],[[.5625],[1.125]])
            altered = Path(td)/"different.axl"
            altered.write_text((EX/"linear.axl").read_text()+"\n// changed revision")
            cli("train",altered,*args[2:],"--resume",ck,error="E-CHECKPOINT")

    def test_changed_source_shapes_and_new_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/"variant.axl"
            inp=Path(td)/"inputs.json"
            src.write_text((EX/"vector.axl").read_text().replace("p + x","p * x"))
            inp.write_text('{"x":[1,2,3],"w":[3,4,5]}')
            self.assertEqual(cli("run",src,inp,"step")["result"],[3,16,45])
            inp.write_text('{"x":[1,2],"w":[3]}')
            cli("run",src,inp,"step",error="E-SHAPE")
            inp.write_text('{"x":[],"w":[]}')
            self.assertEqual(cli("run",src,inp,"loss")["result"],0.0)

    def test_scalars_and_rank_zero(self):
        self.assertEqual(cli("run",EX/"scalar.axl",EX/"scalar.json","predict_minutes")["result"],38)
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/"scalar.axl"
            inp=Path(td)/"inputs.json"
            src.write_text("module demo @v0_2 fn f(x: Tensor[; f64]) -> f64 { return tensor_to_scalar(x) * 2.0 }")
            inp.write_text('{"x":3}')
            self.assertEqual(cli("run",src,inp,"f")["result"],6.0)
