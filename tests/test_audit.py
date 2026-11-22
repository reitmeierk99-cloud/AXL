import json
from dataclasses import replace
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest.mock import patch

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault, OPS
from axl.runtime import load_torch

EX = Path(__file__).resolve().parents[1]/"examples"


def invoke(*args):
    return command(options(list(map(str,args))))


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src = self.dir/"audit.axl"

    def fixture(self,name,obj):
        file = self.dir/name
        file.write_text(json.dumps(obj))
        return file

    def test_permuted_recall_and_selected_model_loaded_once(self):
        from axl.dataset import bind_model_inputs
        shutil.copyfile(EX/"recall.axl",self.src)
        shutil.copyfile(EX/"recall.model.json",self.dir/"recall.model.json")
        raw = json.loads((EX/"recall.validation.json").read_text())
        for seed in (3,17):
            order = list(range(len(raw["ids"])))
            random.Random(seed).shuffle(order)
            self.fixture("recall.validation.json",dict(pair_ids=raw["pair_ids"],ids=[raw["ids"][i] for i in order],
                         inputs={k:[v[i] for i in order] for k,v in raw["inputs"].items()}))
            for case,unit,count in [("held_out_accuracy","rows",32),("changed_prefix_pairs","pairs",16)]:
                r = invoke("test",self.src,"--case",case)
                self.assertTrue(r["passed"],r)
                self.assertEqual(r["tests"][0]["scores"],[dict(correct=count,total=count,unit=unit)])
        with patch("axl.dataset.bind_model_inputs",wraps=bind_model_inputs) as loader:
            self.assertTrue(invoke("test",self.src,"--case","future_token_invariance")["passed"])
            self.assertEqual(loader.call_count,1)

    def test_leak_shows_both_sequences_and_first_logits(self):
        leaky = replace(OPS["cumsum"],eager=lambda x,axis:x.sum(dim=axis,keepdim=True).expand_as(x))
        with patch.dict(OPS,cumsum=leaky):
            r = invoke("test",EX/"recall.axl","--case","future_token_invariance")
        self.assertFalse(r["passed"])
        failure = r["tests"][0]["assertions"][0]
        self.assertEqual(failure["actual_inputs"]["tokens"],[0,6,4,1])
        self.assertEqual(failure["expected_inputs"]["tokens"],[0,4,5,8])
        self.assertEqual((failure["row"],failure["position"],failure["index"]),(0,0,[0,0,0]))
        self.assertEqual(len(failure["actual_logits"]),4)
        self.assertNotEqual(failure["actual_logits"],failure["expected_logits"])

    def test_prefix_finds_earliest_position_across_rows(self):
        self.src.write_text("""module prefix @v0_2
fn f(x:Tensor[2,3,1;f64]) {return x}
test compare for f {given x=[[[1],[2],[3]],[[1],[2],[3]]]
let changed=rerun(x=[[[1],[2],[4]],[[1],[5],[3]]])
assert changed == result through 0
assert changed == result through 2}""")
        a,b = invoke("test",self.src)["tests"][0]["assertions"]
        self.assertTrue(a["passed"])
        self.assertEqual((b["row"],b["position"]),(1,1))

    def test_partial_pairs_and_inclusive_threshold(self):
        self.src.write_text("""module rates @v0_2
fn score[B:dim](x:Tensor[B,2;f64],y:Tensor[B;i64],pair_ids:Tensor[B;i64]) {
return paired_accuracy(x,y,pair_ids)}
test limits for score {split "rows.json" assert result >= 0.5 assert result >= 0.51}""")
        ids = ["a","b","c","d"]
        groups = dict(a=10,b=20,c=20,d=10)
        for order in ([0,1,2,3],[3,1,0,2]):
            data = dict(ids=[ids[i] for i in order],pair_ids=groups,
                        inputs=dict(x=[[[1,0],[1,0],[0,1],[0,1]][i] for i in order],y=[[0,1,0,1][i] for i in order]))
            self.fixture("rows.json",data)
            case = invoke("test",self.src)["tests"][0]
            self.assertEqual(case["scores"],[dict(correct=1,total=2,unit="pairs")])
            first,second = case["assertions"]
            self.assertTrue(first["passed"])
            self.assertFalse(second["passed"])
            self.assertEqual((second["actual"],second["minimum"]),(.5,.51))
            inputs = data["inputs"] | dict(pair_ids=[groups[row] for row in data["ids"]])
            self.assertEqual(invoke("verify",self.src,"--entry","score","--inputs",self.fixture("in.json",inputs))["result"],.5)
        for bad in ({"a":1},{"a":0,"b":0,"c":0,"d":1},{"a":True,"b":True,"c":1,"d":1}):
            self.fixture("rows.json",data|dict(pair_ids=bad))
            self.assertEqual(invoke("test",self.src)["tests"][0]["error"]["code"],"E-PAIR")

    def test_named_axis_layout_inspection_and_derivative(self):
        torch = load_torch()
        self.src.write_text("""module axes @v0_2
fn bt[B:dim,T:dim,F:dim](x:Tensor[B,T,F;f64]){return cumsum(x,axis=T)}
fn tb[T:dim,B:dim,F:dim](x:Tensor[T,B,F;f64]){return cumsum(x,axis=T)}
fn loss[T:dim,B:dim,F:dim](x:Tensor[T,B,F;f64]){return tensor_to_scalar(sum_all(tb(x)))}""")
        x = torch.arange(12,dtype=torch.float64).reshape(2,3,2)
        for name,values,axis in (("bt",x,1),("tb",x.transpose(0,1),0)):
            path = self.fixture("x.json",dict(x=values.tolist()))
            r = invoke("verify",self.src,"--entry",name,"--inputs",path)
            self.assertEqual(r["result"],values.cumsum(axis).tolist())
            view = invoke("inspect",self.src,"--entry",name)["definitions"][name]
            self.assertEqual(view["operations"][0]["axis"],dict(name="T",index=axis))
        d = torch.ones_like(values)
        check = invoke("verify",self.src,"--entry","loss","--inputs",path,
                       "--direction",self.fixture("d.json",dict(x=d.tolist())))
        self.assertEqual(check["derivative"]["reference_forward"],24.)

    def test_rejects_ambiguous_absent_axes_and_bad_reruns(self):
        for shape,sym in (("T,T","T"),("B,T","X"),("2,2","T")):
            with self.subTest(shape=shape),self.assertRaises(Fault) as err:
                Reader(f"module m @v0_2 fn f[B:dim,T:dim](x:Tensor[{shape};f64]){{return cumsum(x,axis={sym})}}","m").compile()
            self.assertEqual(err.exception.data["code"],"E-AXIS")
        self.src.write_text("module m @v0_2 fn f[N:dim](x:Tensor[N;f64]){return x} "
                            "test t for f {given x=[1,2] let v=rerun(x=[1]) assert v == result}")
        self.assertEqual(invoke("test",self.src)["tests"][0]["error"]["code"],"E-SHAPE")
