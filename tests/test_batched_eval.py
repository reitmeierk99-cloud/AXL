"""Native row-independent example batching, scope and checkpoint regression."""
import json
import unittest

import test_bounded_loss_runtime as base
from axl.bounded_loss import BoundedLossPlan
from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import load_torch, execution_precision
from test_qwen35_lora import cli


class BatchedEvalTests(unittest.TestCase):
    setUp=base.BoundedLossRuntimeTests.setUp
    larger_splits=base.BoundedLossRuntimeTests.larger_splits
    build=base.BoundedLossRuntimeTests.build
    compare=base.BoundedLossRuntimeTests.compare
    reject=base.BoundedLossRuntimeTests.reject

    def test_native_epoch_selection_and_resume(self):
        self.larger_splits()
        p=self.root/"lora-fixture/validation.json"
        split=json.loads(p.read_text())
        split["inputs"]["mask"][:2]=[[0]*6,[0]*6]
        split["inputs"]["targets"][:2]=[[-99]*6,[-99]*6]
        p.write_text(json.dumps(split))
        self.src.write_text(self.src.read_text().replace("batch_size 2 epochs 2", "select min loss min_delta 1 patience 1\n    batch_size 2 epochs 2"))
        frozen=self.root/"base.axlw"
        cli("import-weights",self.src,"--out",frozen)
        original=frozen.read_bytes()
        whole=self.build("whole")
        batched=self.build("batched","--bounded-eval-examples",2)
        self.assertEqual(batched["loss_execution"],dict(mode="bounded-frozen-head-v1",tile_rows=3,eval_examples=2))
        self.assertEqual(batched["eval_batches"]["training_eval"],dict(calls=6,max_examples=2,examples=10))
        self.assertEqual(batched["eval_batches"]["validation_eval"],dict(calls=4,max_examples=2,examples=6))
        self.assertEqual(batched["loss_tiles"]["validation_eval"]["projected_rows"],36)
        self.assertEqual(batched["model_step"],3)
        self.assertEqual(batched["model_step"],whole["model_step"])
        self.assertTrue(batched["selection"]["early_stopped"])
        for a,b in zip(whole["metrics"],batched["metrics"],strict=True):
            for key in ("training_loss","validation_loss"):
                self.compare(a[key],b[key])
        # Selection exports the earlier step, with identical trained factors.
        self.assertEqual((self.root/"whole.json").read_bytes(),(self.root/"batched.json").read_bytes())
        self.build("first","--bounded-eval-examples",2,"--max-steps",3)
        self.build("resumed","--bounded-eval-examples",2,"--resume",self.root/"first.ck")
        for suffix in (".json",".ck"):
            self.assertEqual((self.root/("batched"+suffix)).read_bytes(),(self.root/("resumed"+suffix)).read_bytes())
        for flags in ((),("--bounded-eval-examples",1)):
            self.reject("build",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",3,*flags,
                        "--resume",self.root/"first.ck","--adapter-out",self.root/"bad.json",code="E-CHECKPOINT")
        self.assertFalse((self.root/"bad.json").exists())
        inp=self.root/"tokens.json"
        inp.write_text(json.dumps({"tokens":[[0,5,15,3,17,1,42]]}))
        adapted=cli("predict",self.src,"--entry","QwenText.forward","--model",frozen,"--adapter",self.root/"batched.json","--inputs",inp)["result"]
        merged=self.root/"merged.json"
        cli("merge",self.src,"--model",frozen,"--adapter",self.root/"batched.json","--verify-inputs",inp,"--out",merged)
        self.assertEqual(adapted,cli("predict",self.src,"--entry","QwenText.forward","--model",merged,"--inputs",inp)["result"])
        self.assertEqual(original,frozen.read_bytes())
        print(json.dumps(dict(whole=whole["metrics"],batched=batched["metrics"],eval_batches=batched["eval_batches"],loss_tiles=batched["loss_tiles"],selected_step=batched["model_step"],exact_resume=True,merged_reload=True)))

    def test_reject_batch_scan_even_with_valid_adapter(self):
        src=self.root/"minimal.axl"
        src.write_text("""module minimal @v0_2
model M {
  params { embed:Tensor[2,1;f64], w:Tensor[1,1;f64] }
  forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
    let h = embedding(tokens,p.embed) @ p.w
    return cumsum(h,axis=B) @ transpose(p.embed,[1,0])
  }
}
fn loss[B:dim,T:dim](p:M.params,tokens:Tensor[B,T;i64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64]) {
  return masked_cross_entropy(M.forward(p,tokens),targets,mask)
}
adapter lowrank for M.forward { lora [p.w] rank 1 alpha 1 }
""")
        reader=Reader(src.read_text(),src)
        program=reader.compile()
        adapter=reader.adapters["lowrank"]
        plan=BoundedLossPlan(program,program["loss"],adapter,2)
        t=load_torch()
        with execution_precision("f64"),t.no_grad():
            p=dict(embed=t.tensor([[1.],[0.]],dtype=t.float64),w=t.ones((1,1),dtype=t.float64))
            f=adapter.initialize(7,t)
            tokens=t.zeros((2,1),dtype=t.int64)
            labels=t.zeros_like(tokens)
            mask=t.ones_like(tokens)
            joint=plan.evaluate(program,program["loss"],[p,tokens,labels,mask],f,t,reader,stage="test").item()
            single=plan.evaluate(program,program["loss"],[p,tokens[:1],labels[:1],mask[:1]],f,t,reader,stage="test").item()
            self.assertAlmostEqual(joint,0.22009484928059772,places=12)
            self.assertAlmostEqual(single,0.31326168751822286,places=12)
        with self.assertRaises(Fault) as e:
            BoundedLossPlan(program,program["loss"],adapter,2,eval_examples=1)
        self.assertEqual(e.exception.data["code"],"E-EVAL-GATE")

    def test_empty_eval_batch_is_checked_and_only_full_split_may_be_empty_error(self):
        from axl.bounded_loss import bounded_eval_sum
        t=load_torch()
        with t.no_grad():
            hidden=t.ones((2,3,1),dtype=t.float32)
            head=t.tensor([[1.,0.]])
            labels=t.full((2,3),-99,dtype=t.int64)
            mask=t.zeros_like(labels)
            self.assertEqual(bounded_eval_sum(hidden,head,labels,mask,2),(0.,0))
            labels[1,1]=0
            mask[1,1]=1
            s,n=bounded_eval_sum(hidden,head,labels,mask,2)
            self.assertEqual(n,1)
            self.assertAlmostEqual(s,0.3132617,places=6)
            for bad_h,bad_y,bad_m,code in (
                (hidden*float("inf"),labels,t.zeros_like(mask),"E-NUMERIC"),
                (hidden,labels,mask+2,"E-MASK"),
                (hidden,t.full_like(labels,3),mask,"E-INDEX")):
                with self.assertRaises(Fault) as e:
                    bounded_eval_sum(bad_h,head,bad_y,bad_m,2)
                self.assertEqual(e.exception.data["code"],code)

    def test_flag_requires_bounded_loss_and_positive_count(self):
        self.reject("build",self.src,"--recipe","adapt","--bounded-eval-examples",1,code="E-EVAL-GATE")
        self.reject("build",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",3,
                    "--bounded-eval-examples",0,code="E-EVAL-GATE")

    def test_entire_validation_split_without_targets_fails(self):
        self.larger_splits()
        p=self.root/"lora-fixture/validation.json"
        split=json.loads(p.read_text())
        split["inputs"]["mask"]=[[0]*6]*3
        split["inputs"]["targets"]=[[-99]*6]*3
        p.write_text(json.dumps(split))
        cli("import-weights",self.src,"--out",self.root/"base.axlw")
        self.reject("build",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",3,
                    "--bounded-eval-examples",2,"--adapter-out",self.root/"failed.json",code="E-EMPTY")
        self.assertFalse((self.root/"failed.json").exists())

    def test_probe_accepts_signature_but_does_not_claim_epoch_evaluation(self):
        cli("import-weights",self.src,"--out",self.root/"base.axlw")
        p=cli("probe",self.src,"--recipe","adapt","--factorized-lora","--bounded-loss-rows",3,"--bounded-eval-examples",2)
        self.assertTrue(p["passed"])
        self.assertEqual(p["loss_execution"]["eval_examples"],2)
        self.assertEqual(p["eval_batches"],{})
        brief=self.build("brief","--bounded-eval-examples",2,"--brief","--max-steps",1)
        self.assertEqual(brief["eval_batches"]["training_eval"],dict(calls=1,max_examples=2,examples=2))

    def test_long_sequence_epoch_eval_delta_blocks(self):
        # The hybrid runtime's no-grad block scan is used at T>=8, rather
        # than the short serial path exercised by the six-token fixture.
        self.larger_splits()
        for label in ("train","validation"):
            p=self.root/"lora-fixture"/(label+".json")
            d=json.loads(p.read_text())
            for row in d["inputs"]["tokens"]:
                row.extend([2,3,4,5])
            for row in d["inputs"]["targets"]:
                row.extend([3,4,5,6])
            for row in d["inputs"]["mask"]:
                row.extend([1,1,1,1])
            p.write_text(json.dumps(d))
        self.src.write_text(self.src.read_text().replace("epochs 2","epochs 1"))
        cli("import-weights",self.src,"--out",self.root/"base.axlw")
        whole=self.build("whole")
        batched=self.build("batched","--bounded-eval-examples",2)
        for key in ("training_loss","validation_loss"):
            self.compare(whole["metrics"][0][key],batched["metrics"][0][key])
        self.assertEqual(batched["eval_batches"]["training_eval"]["max_examples"],2)
        self.assertEqual((self.root/"whole.json").read_bytes(),(self.root/"batched.json").read_bytes())
