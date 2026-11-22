import json
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault

EX = Path(__file__).resolve().parents[1] / "examples"
DEC = EX / "decoder.axl"
FIX = EX / "decoder.json"


def call(*args):
    return command(options(list(map(str,args))))


class LanguageUpdates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def source(self,contents):
        path = self.tmp / "variant.axl"
        path.write_text(contents)
        return path

    def data(self,**values):
        path = self.tmp / "inputs.json"
        path.write_text(json.dumps(values))
        return path

    def test_group_exclusion_exact_updates_and_interchangeable_resume(self):
        args = ("train",DEC,"--entry","loss","--inputs",FIX,"--lr",".001")
        group = ("--trainable","p.*","--exclude","p.q")
        view = call("inspect",DEC,"--entry","loss",*group)["selection"]
        self.assertEqual(view["frozen"],["p.q"])
        leaves = ["p.attn_scale","p.k","p.v","p.out","p.ff_scale","p.up","p.down"]
        self.assertEqual(view["trainable"],leaves)
        ck = self.tmp / "step.json"
        step = call(*args,*group,"--checkpoint",ck)
        explicit = call(*args,"--trainable",*leaves,"--steps","2")
        resumed = call(*args,"--trainable",*leaves,"--resume",ck)
        self.assertEqual(step["steps"],explicit["steps"][:1])
        self.assertEqual(resumed["steps"],explicit["steps"][1:])
        self.assertEqual(resumed["values"],explicit["values"])
        initial = call("run",self.source(DEC.read_text()+"\nfn query(p:DecoderBlock.params){return p.q}"),
                       "--entry","query","--inputs",self.data(p=json.loads(FIX.read_text())["p"]))["result"]
        self.assertEqual(resumed["values"]["p.q"],initial)
        for sel in [("--trainable","p.*","p.q"),("--trainable","p.nope.*"),
                    ("--trainable","p.q","--exclude","p.k"),("--trainable","p.*","--exclude","p.*")]:
            with self.subTest(sel=sel), self.assertRaises(Fault):
                call("inspect",DEC,"--entry","loss",*sel)

    def test_nested_recipe_and_dataset_cli(self):
        xor = (EX/"xor.axl").read_text().split("test trained_gradients")[0]
        src = self.source(xor+"""
training hidden {
 dataset "tiny.json" loss loss trainable [p.*] exclude [p.output.*]
 lr 0.01 epochs 1 batch_size 1
}""")
        inspected = call("inspect",src)["training"]["hidden"]["selection"]
        self.assertEqual(inspected,dict(trainable=["p.hidden.w","p.hidden.b"],frozen=["p.output.w","p.output.b"]))
        fixture = json.loads((EX/"xor.json").read_text())
        manifest = dict(format="axl-dataset-1",parameters={"p":fixture["p"]},train="t.json",validation="v.json")
        (self.tmp/"tiny.json").write_text(json.dumps(manifest))
        for name,ids in (("t.json",[0,1,2]),("v.json",[3])):
            split = dict(ids=list(map(str,ids)),inputs={k:[fixture[k][i] for i in ids] for k in ("x","target")})
            (self.tmp/name).write_text(json.dumps(split))
        built = call("build",src,"--max-steps",2,"--model-out",self.tmp/"group.json")
        fit = call("fit",src,"--entry","loss","--dataset",self.tmp/"tiny.json","--epochs",1,
                   "--batch-size",1,"--lr",".01","--trainable","p.hidden.*","p.output.*","--exclude","p.output.*",
                   "--max-steps",2,"--model-out",self.tmp/"fit.json")
        self.assertEqual(built["step"],fit["step"])
        self.assertEqual((self.tmp/"group.json").read_bytes(),(self.tmp/"fit.json").read_bytes())

    def test_named_axes_products_and_inspection(self):
        source = """module dims @v0_2
dim Heads = 2 dim Depth = 2 dim Width = Heads * Depth require Width = Heads * Depth
fn scan(x:Tensor[Heads,Depth;f64]) {return cumsum(x,axis=Depth)}
fn r(x:Tensor[Heads,Depth;f64],s:Tensor[Depth;f64]) {return rms_norm(x,s,axis=Depth,eps=0.01)}
fn split[B:dim,T:dim](x:Tensor[B,T,Width;f64]) {return split_heads(x,Heads)}
fn merged[B:dim,T:dim](x:Tensor[B,T,Width;f64]) {return merge_heads(split(x))}
"""
        path = self.source(source)
        view = call("inspect",path)
        self.assertEqual(view["definitions"]["split"]["result_axes"],["B","Heads","T","Depth"])
        self.assertEqual(view["definitions"]["merged"]["result_axes"],["B","T","Width"])
        self.assertEqual(view["dimensions"]["Width"],4)
        data = self.data(x=[[1,2],[3,4]])
        self.assertEqual(call("verify",path,"--entry","scan","--inputs",data)["result"],[[1,3],[3,7]])
        other = self.source(source.replace("cumsum(x,axis=Depth)","cumsum(x,axis=Heads)"))
        self.assertEqual(call("verify",other,"--entry","scan","--inputs",data)["result"],[[1,2],[4,6]])
        for before,after in [("require Width = Heads * Depth","require Width = 3 * Depth"),
                             ("s:Tensor[Depth;f64]","s:Tensor[Heads;f64]"),
                             ("split_heads(x,Heads)","split_heads(x,Heads,Width)"),
                             ("Heads * Depth require","Depth * Missing require")]:
            with self.subTest(after=after), self.assertRaises(Fault):
                Reader(source.replace(before,after),"bad").compile()

    def test_nested_capture_multiple_calls_and_heads(self):
        for head in (0,1):
            args = ("--inputs",FIX,"--head",head)
            direct = call("inspect",DEC,"--entry","attention",*args)["definitions"]["attention"]["selected_head"]
            for local in ("context.attention","a.attention"):
                captured = call("inspect",DEC,"--entry","DecoderBlock.forward","--local",local,*args)
                self.assertEqual(captured["definitions"]["DecoderBlock.forward"]["selected_head"],direct)
        path = self.source("""module calls @v0_2 fn f(x:f64){let square=x*x return square}
fn both(x:f64){let first=f(x) let second=f(first) return second}""")
        data = self.data(x=2)
        def capture(local):
            return call("inspect",path,"--entry","both","--inputs",data,"--local",local)["definitions"]["both"]["selected_local"]["values"]
        self.assertEqual([capture("first.square"),capture("second.square"),capture("second.x")],[4,16,4])
        for name in ("f.square","first.missing","missing"):
            with self.assertRaises(Fault):
                capture(name)

    def test_slice_edits_shape_bounds_types_and_failure_rows(self):
        source = """module slices @v0_2 fn f[B:dim,T:dim](x:Tensor[B,T,1;f64]) {return x}
test change for f {
 given x=[[[1],[2],[3]]]
 let a=rerun(x[0,1:3]=[[8],[9]])
 let b=rerun(x[:,2,0]=[7])
 assert a == result through 0
 assert b == result through 1
 assert a == result through 2
}"""
        case = call("test",self.source(source))["tests"][0]
        self.assertEqual([a["passed"] for a in case["assertions"]],[True,True,False])
        failure = case["assertions"][-1]
        self.assertEqual(failure["actual_inputs"]["x"],[[1],[8],[9]])
        self.assertEqual(failure["expected_inputs"]["x"],[[1],[2],[3]])
        for edit,code in [("x[0,1:4]=[[8],[9],[0]]","E-SLICE"),("x[0,1:3]=[8,9]","E-SHAPE"),
                          ("x[0,2:1]=[]","E-SLICE")]:
            with self.subTest(edit=edit):
                try:
                    r = call("test",self.source(source.replace("x[0,1:3]=[[8],[9]]",edit)))
                    actual = r["tests"][0]["error"]["code"]
                except Fault as err:
                    actual = err.data["code"]
                self.assertEqual(actual,code)
        ids = """module ids @v0_2 fn f(x:Tensor[2;i64]){return x}
test a for f {given x=[1,2] let b=rerun(x[1]=1.5) assert b==result}"""
        with self.assertRaises(Fault) as exc:
            Reader(ids,"ids").compile()
        self.assertEqual(exc.exception.data["code"],"E-DTYPE")
