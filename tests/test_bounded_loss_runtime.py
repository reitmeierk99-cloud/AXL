"""End-to-end bounded frozen-head loss through the actual AXL recipe runtime."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

import test_qwen35_lora as fixture
from axl.ir import Fault
from test_qwen35_lora import cli
from axl.runtime import load_torch

ROOT=Path(__file__).resolve().parents[1]


class BoundedLossRuntimeTests(unittest.TestCase):
    setUp=fixture.QwenLoraTests.setUp

    def larger_splits(self):
        for label,n,start in (("train",5,1),("validation",3,20)):
            tokens=[[start+i+j for j in range(6)] for i in range(n)]
            mask=[[1,0,0,0,1,1] if i%2==0 else [1,1,1,1,0,1] for i in range(n)]
            y=[[v+1 if active else -99 for v,active in zip(row,m)] for row,m in zip(tokens,mask)]
            path=self.root/"lora-fixture"/(label+".json")
            path.write_text(json.dumps(dict(ids=[f"{label}-{i}" for i in range(n)],
                            inputs=dict(tokens=tokens,targets=y,mask=mask))))

    def build(self,name,*flags,bounded=True):
        return cli("build",self.src,"--recipe","adapt","--factorized-lora",
                   "--adapter-out",self.root/(name+".json"),"--checkpoint",self.root/(name+".ck"),
                   *(("--bounded-loss-rows",3) if bounded else ()),*flags)

    def reject(self,*args,code):
        r=subprocess.run([sys.executable,"-B","-m","axl",*map(str,args)],
                         cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0,r.stdout)
        self.assertEqual(json.loads(r.stderr)["code"],code,r.stderr)

    def compare(self,a,b):
        t=load_torch()
        t.testing.assert_close(t.tensor(a,dtype=t.float32),t.tensor(b,dtype=t.float32),
                               atol=2e-6,rtol=2e-5)

    def test_native_cli_loss_large_splits_and_resume_merge(self):
        self.larger_splits()
        base=self.root/"base.axlw"
        cli("import-weights",self.src,"--out",base)
        original=base.read_bytes()
        dense=self.build("dense","--audit-updates",bounded=False)
        bounded=self.build("bounded","--audit-updates")
        self.assertEqual(bounded["step"],6)
        self.assertEqual((bounded["training_rows"],bounded["validation_rows"]),(5,3))
        self.assertEqual(bounded["loss_execution"],{"mode":"bounded-frozen-head-v1","tile_rows":3})
        self.assertNotIn("loss_execution",dense)
        tiles=bounded["loss_tiles"]
        for key,rows in (("training",None),("post_update",None),("training_eval",30),("validation_eval",18)):
            self.assertGreater(tiles[key]["calls"],0)
            self.assertLessEqual(tiles[key]["max_tile_rows"],3)
            if rows:
                self.assertEqual(tiles[key]["projected_rows"],2*rows)
        for d,b in zip(dense["updates"],bounded["updates"],strict=True):
            self.assertEqual(d["ids"],b["ids"])
            for name in ("loss","after"):
                self.compare(d[name],b[name])
            for group in ("gradients","weights"):
                for key in d[group]:
                    self.compare(d[group][key],b[group][key])
            for group in d["moments"]:
                for key in d["moments"][group]:
                    self.compare(d["moments"][group][key]["data"],b["moments"][group][key]["data"])
        for d,b in zip(dense["metrics"],bounded["metrics"],strict=True):
            self.compare(d["training_loss"],b["training_loss"])
            self.compare(d["validation_loss"],b["validation_loss"])
        self.build("first","--max-steps",2)
        self.build("resumed","--resume",self.root/"first.ck")
        self.assertEqual((self.root/"bounded.json").read_bytes(),(self.root/"resumed.json").read_bytes())
        self.assertEqual((self.root/"bounded.ck").read_bytes(),(self.root/"resumed.ck").read_bytes())
        signature=json.loads((self.root/"bounded.ck").read_text())["payload"]["signature"]
        self.assertEqual(signature["loss_execution"],bounded["loss_execution"])
        self.reject("build",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",4,
                    "--resume",self.root/"first.ck","--adapter-out",self.root/"bad.json",code="E-CHECKPOINT")
        self.reject("build",self.src,"--recipe","adapt","--factorized-lora",
                    "--resume",self.root/"first.ck","--adapter-out",self.root/"bad.json",code="E-CHECKPOINT")
        self.reject("build",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",3,
                    "--resume",self.root/"dense.ck","--adapter-out",self.root/"bad.json",code="E-CHECKPOINT")
        self.assertFalse((self.root/"bad.json").exists())
        inp=self.root/"tokens.json"
        inp.write_text(json.dumps({"tokens":[[0,5,15,3,17,1,42]]}))
        predict=("predict",self.src,"--entry","QwenText.forward","--model",base,"--inputs",inp)
        adapted=cli(*predict,"--adapter",self.root/"bounded.json")["result"]
        self.compare(adapted,cli(*predict,"--adapter",self.root/"dense.json")["result"])
        self.assertNotEqual(adapted,cli(*predict)["result"])
        merged=self.root/"merged.json"
        cli("merge",self.src,"--model",base,"--adapter",self.root/"bounded.json","--verify-inputs",inp,"--out",merged)
        self.assertEqual(adapted,cli("predict",self.src,"--entry","QwenText.forward","--model",merged,"--inputs",inp)["result"])
        self.assertEqual(original,base.read_bytes())
        print(json.dumps(dict(dense_metrics=dense["metrics"],bounded_metrics=bounded["metrics"],tiles=tiles,
                              exact_resume=True,merged_reload_exact=True,frozen_base=True)))

    def test_probe_exposes_bounded_route(self):
        cli("import-weights",self.src,"--out",self.root/"base.axlw")
        probe=cli("probe",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",2)
        self.assertTrue(probe["passed"])
        self.assertTrue(probe["frozen_unchanged"])
        self.assertEqual(probe["loss_execution"]["tile_rows"],2)
        self.assertLessEqual(probe["loss_tiles"]["training"]["max_tile_rows"],2)
        self.assertGreater(probe["loss_tiles"]["post_update"]["calls"],0)

    def test_ineligible_flags_and_graph_rejected_before_import(self):
        args=("build",self.src,"--recipe","adapt")
        self.reject(*args,"--bounded-loss-rows",3,code="E-LOSS-GATE")
        self.reject(*args,"--factorized-lora","--bounded-loss-rows",0,code="E-LOSS-GATE")
        self.reject(*args,"--factorized-lora","--bounded-loss-rows",3,"--target","stdlib-cpu",code="E-LOSS-GATE")
        original=self.src.read_text()
        self.src.write_text(original.replace("masked_cross_entropy(QwenText.forward(p,tokens),targets,mask)",
                "masked_cross_entropy(QwenText.forward(p,tokens) + QwenText.forward(p,tokens),targets,mask)"))
        self.reject(*args,"--factorized-lora","--bounded-loss-rows",3,code="E-LOSS-GATE")

    def test_metric_rejected_before_import(self):
        self.src.write_text(self.src.read_text().replace("adapter attention_delta for", """fn adaptation_metric[B:dim,T:dim](p:QwenText.params,tokens:Tensor[B,T;i64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64]) {
    return masked_accuracy(QwenText.forward(p,tokens),targets,mask)
}
adapter attention_delta for""").replace("loss adaptation_loss adapter","loss adaptation_loss metric adaptation_metric adapter"))
        self.reject("build",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",3,code="E-LOSS-GATE")


    def test_tied_head_proof_and_alias_rejection(self):
        from axl.bounded_loss import BoundedLossPlan
        from axl.compiler import Reader
        from axl.runtime import execution_precision
        source=self.root/"minimal.axl"
        source.write_text("""module minimal @v0_2
model M {
  params { embed:Tensor[5,2;f64], w:Tensor[2,2;f64], alias:Tensor[5,2;f64] }
  forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
    let h = embedding(tokens,p.embed) @ p.w
    return h @ transpose(p.embed,[1,0])
  }
}
fn loss[B:dim,T:dim](p:M.params,tokens:Tensor[B,T;i64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64]) {
  return masked_cross_entropy(M.forward(p,tokens),targets,mask)
}
adapter lowrank for M.forward { lora [p.w] rank 1 alpha 1 }
""")
        def compiled():
            reader=Reader(source.read_text(),source)
            program=reader.compile()
            return reader,program,reader.adapters["lowrank"]
        reader,program,adapter=compiled()
        plan=BoundedLossPlan(program,program["loss"],adapter,2)
        t=load_torch()
        with execution_precision("f64"):
            table=t.ones((5,2),dtype=t.float64)
            x=t.tensor([[1,2,3]])
            p={"embed":table,"w":t.eye(2,dtype=t.float64),"alias":table.clone()}
            factors=adapter.initialize(4,t)
            labels=t.tensor([[2,3,-1]])
            mask=t.tensor([[1,1,0]])
            result=plan.evaluate(program,program["loss"],[p,x,labels,mask],factors,t,reader,stage="test")
            self.assertAlmostEqual(result.item(), t.log(t.tensor(5.,dtype=t.float64)).item())
            self.assertLessEqual(plan.tiles["test"]["max_tile_rows"],2)
            for changed in ({**p,"alias":table},{**p,"embed":table.clone().requires_grad_()}):
                with self.assertRaises(Fault) as error:
                    plan.evaluate(program,program["loss"],[changed,x,labels,mask],factors,t,reader,stage="test")
                self.assertEqual(error.exception.data["code"],"E-LOSS-GATE")
        original=source.read_text()
        source.write_text(original.replace("lora [p.w]", "lora [p.embed]"))
        r,pr,a=compiled()
        with self.assertRaises(Fault) as error:
            BoundedLossPlan(pr,pr["loss"],a,2)
        self.assertEqual(error.exception.data["code"],"E-LOSS-GATE")
        source.write_text(original.replace("return h @ transpose(p.embed,[1,0])",
                                          "return h @ transpose(p.alias,[1,0])"))
        r,pr,a=compiled()
        with self.assertRaises(Fault) as error:
            BoundedLossPlan(pr,pr["loss"],a,2)
        self.assertEqual(error.exception.data["code"],"E-LOSS-GATE")
