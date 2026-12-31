"""Actual build/resume/probe/holdout, mixed packed BF16 storage; no GPU claims."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import unittest
from axl.compiler import Reader
from axl.runtime import load_torch
from axl.safeweights import Catalog,write_shard
import test_qwen35_lora as fixture
from test_qwen35_lora import cli,ROOT
from verification.mixed_storage_gate import qwen_plan,MixedPlan


class MixedRecipeTests(unittest.TestCase):
    setUp=fixture.QwenLoraTests.setUp

    def prepare(self):
        t=load_torch()
        self.src.write_text(self.src.read_text().replace("batch_size 2 epochs 2",
            "select min loss min_delta 1 patience 1\n    batch_size 2 epochs 2"))
        reader=Reader(self.src.read_text(),self.src)
        plan=qwen_plan(reader,reader.compile(),plan_type=MixedPlan)
        old=Catalog(self.root/"model.safetensors.index.json",True)
        rows={}
        for b in reader.weight_imports["pretrained"].bindings:
            _,_,desc=old.entries[b.source]
            if plan.roles[b.target]!="eager-fp32":
                v,_=old.load(b.source,t); v=v.bfloat16().contiguous()
                rows[b.source]=(desc["shape"],"BF16",ctypes.string_at(v.data_ptr(),v.numel()*2))
            else:
                rows[b.source]=(desc["shape"],desc["dtype"],old.raw(b.source))
        shard=self.root/"mixed.safetensors"
        write_shard(shard,rows)
        (self.root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{k:shard.name for k in rows}},sort_keys=True))
        self.policy=self.root/"storage-policy.json"
        self.settings=dict(format="axl-mixed-storage-1",projections=sorted(k for k,v in plan.roles.items() if v=="projection-bf16"),
            projection_tile=5,gather_rows=3,loss_rows=3,vocab_tile=7,eval_examples=1)
        self.policy.write_text(json.dumps(self.settings))
        self.base=self.root/"base.axlw"
        cli("import-weights",self.src,"--out",self.base)
        for label,n,start in (("train",5,1),("validation",3,20)):
            tokens=[[start+i+j for j in range(6)] for i in range(n)]
            mask=([[1,0,0,0,1,1],[1,1,1,1,0,1],[1,0,0,0,1,1],[1,1,1,1,0,1],[1,0,0,0,1,1]]
                  if label=="train" else [[0]*6,[0]*6,[1,1,0,1,0,1]])
            y=[[v+1 if active else -99 for v,active in zip(row,m)] for row,m in zip(tokens,mask)]
            (self.root/"lora-fixture"/(label+".json")).write_text(json.dumps(dict(ids=[f"{label}-{i}" for i in range(n)],
                            inputs=dict(tokens=tokens,targets=y,mask=mask))))

    def build(self,name,*flags,mixed=True):
        return cli("build",self.src,"--recipe","adapt",
                   *(("--mixed-storage",self.policy) if mixed else ("--factorized-lora",)),
                   "--adapter-out",self.root/(name+".json"),"--checkpoint",self.root/(name+".ck"),
                   *flags)

    def reject(self,*args,code):
        r=subprocess.run([sys.executable,"-B","-m","axl",*map(str,args)],cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0,r.stdout)
        self.assertEqual(json.loads(r.stderr)["code"],code,r.stderr)

    def test_native_build_resume_and_standard_adapter_reload(self):
        self.prepare()
        original=self.base.read_bytes()
        dense=self.build("dense","--audit-updates",mixed=False)
        mixed=self.build("mixed","--audit-updates")
        self.assertEqual(mixed["step"],6)
        self.assertEqual(mixed["model_step"],3)
        self.assertEqual(mixed["loss_execution"]["mode"],"mixed-loss-v1")
        evidence=mixed["mixed_storage"]
        self.assertEqual(evidence["resident_bytes"],212512)
        self.assertEqual(evidence["retained_bf16_leaves"],201)
        self.assertEqual(evidence["eager_fp32_leaves"],225)
        self.assertTrue(evidence["frozen_unchanged"])
        self.assertEqual(mixed["loss_tiles"]["training"]["tied_loss"]["max_cast_elements"],112)
        self.assertEqual(mixed["eval_batches"]["validation_eval"]["calls"],6)
        self.assertEqual(mixed["loss_tiles"]["validation_eval"]["tied_loss"]["forward_projected_rows"],36)
        t=load_torch()
        def compare(a,b):
            t.testing.assert_close(t.tensor(a),t.tensor(b),atol=2e-6,rtol=2e-5)
        for a,b in zip(dense["updates"],mixed["updates"],strict=True):
            self.assertEqual(a["ids"],b["ids"])
            for key in ("loss","after"):
                compare(a[key],b[key])
            for key in ("gradients","weights"):
                for p in a[key]:
                    compare(a[key][p],b[key][p])
        for a,b in zip(dense["metrics"],mixed["metrics"],strict=True):
            compare(a["validation_loss"],b["validation_loss"])
            compare(a["training_loss"],b["training_loss"])
        self.build("first","--max-steps",2)
        self.build("resumed","--resume",self.root/"first.ck")
        self.assertEqual((self.root/"mixed.ck").read_bytes(),(self.root/"resumed.ck").read_bytes())
        self.assertEqual((self.root/"mixed.json").read_bytes(),(self.root/"resumed.json").read_bytes())
        state=json.loads((self.root/"mixed.ck").read_text())["payload"]
        saved=json.loads((self.root/"mixed.json").read_text())["payload"]
        self.assertEqual(state["signature"]["loss_execution"],mixed["loss_execution"])
        self.assertEqual(saved["factors"],state["selection"]["weights"])
        self.assertEqual(saved["step"],state["selection"]["best"]["step"])
        dense_saved=json.loads((self.root/"dense.json").read_text())["payload"]
        self.assertEqual(saved["base_content_sha256"],dense_saved["base_content_sha256"])
        self.assertEqual(saved["base_content_sha256"],evidence["base_content_sha256"])
        self.assertEqual(original,self.base.read_bytes())
        inp=self.root/"input.json"; inp.write_text(json.dumps({"tokens":[[0,5,15,3,17,1,42]]}))
        pred=("predict",self.src,"--entry","QwenText.forward","--model",self.base,"--inputs",inp)
        got=cli(*pred,"--adapter",self.root/"mixed.json")["result"]
        compare(got,cli(*pred,"--adapter",self.root/"dense.json")["result"])
        self.assertNotEqual(got,cli(*pred)["result"])
        merged=self.root/"merged.json"
        cli("merge",self.src,"--model",self.base,"--adapter",self.root/"mixed.json","--verify-inputs",inp,"--out",merged)
        self.assertEqual(got,cli("predict",self.src,"--entry","QwenText.forward","--model",merged,"--inputs",inp)["result"])
        self.assertEqual(original,self.base.read_bytes())
        bad=self.root/"bad.json"
        args=("build",self.src,"--recipe","adapt","--adapter-out",bad)
        self.reject(*args,"--resume",self.root/"first.ck",code="E-CHECKPOINT")
        self.policy.write_text(json.dumps(dict(self.settings,vocab_tile=8)))
        self.reject(*args,"--mixed-storage",self.policy,"--resume",self.root/"first.ck",code="E-CHECKPOINT")
        self.assertFalse(bad.exists())
        self.reject("score-adapter",self.src,"--recipe","adapt","--model",self.base,
                    "--adapter",self.root/"mixed.json","--checkpoint",self.root/"mixed.ck",code="E-HOLDOUT-GATE")
        print(json.dumps(dict(metrics=mixed["metrics"],mixed_storage=evidence,selection=mixed["selection"],
                              exact_resume=True,merged_reload_exact=True)))

    def test_mixed_checkpoint_selected_holdout_is_bound_and_read_only(self):
        from unittest.mock import patch
        from axl.cli import command, digest, options
        from axl.dataset import load, save
        from axl.ir import Fault
        from axl.weight_store import PackedTensor
        import axl.selected_holdout as scorer
        self.prepare()
        folder=self.root/"lora-fixture"
        manifest=folder/"dataset.json"
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()),test="test.json")))
        held=folder/"test.json"
        raw=dict(ids=["held-0","held-1","held-2"],inputs=dict(
            tokens=[[5,14,16,32,8,6],[6,9,1,10,2,3],[36,37,38,39,40,41]],
            targets=[[-99]*6,[-99]*6,[37,38,-99,40,41,42]],
            mask=[[0]*6,[0]*6,[1,1,0,1,1,1]]))
        held.write_text(json.dumps(raw))
        original=self.base.read_bytes()
        training=self.build("selected")
        adapter,checkpoint=self.root/"selected.json",self.root/"selected.ck"
        selected,state=load(adapter,"axl-adapter-1"),load(checkpoint,"axl-fit-1")
        self.assertEqual((training["step"],training["model_step"]),(6,3))
        self.assertEqual(selected["factors"],state["selection"]["weights"])
        self.assertNotEqual(selected["factors"],state["parameters"])
        request=("score-adapter",self.src,"--recipe","adapt","--model",self.base,
                 "--checkpoint",checkpoint,"--adapter",adapter)
        flags=("--mixed-storage",self.policy)
        report=cli(*request,*flags)
        self.assertEqual(report["loss_execution"],state["signature"]["loss_execution"])
        self.assertEqual(report["selected_step"],3)
        self.assertEqual(report["training_step"],6)
        self.assertEqual(report["selected_factors_digest"],digest(state["selection"]["weights"]))
        self.assertEqual(report["adapter_digest"],digest(selected))
        self.assertEqual(report["checkpoint_digest"],digest(state))
        self.assertEqual(report["validation_digest"],training["validation_digest"])
        self.assertEqual(report["data_digest"],digest(raw))
        self.assertEqual(report["active_tokens"],5)
        self.assertEqual(report["rows"],3)
        self.assertEqual(report["mixed_storage"]["resident_bytes"],212512)
        self.assertEqual(report["mixed_storage"]["retained_bf16_leaves"],201)
        self.assertTrue(report["mixed_storage"]["frozen_unchanged"])
        self.assertEqual(report["eval_batches"]["holdout"]["calls"],3)
        self.assertEqual(report["loss_tiles"]["holdout"]["tied_loss"]["forward_projected_rows"],18)
        # Independent dense reference on exactly the selected factors and same packed bytes.
        from axl.dataset import bind_model_payload,split_inputs
        from axl.runtime import execute,execution_precision,execution_placement,tensor
        from axl.weight_store import read_store
        from axl.cli import environment
        reader=Reader(self.src.read_text(),self.src); program=reader.compile()
        t=load_torch()
        fn=program[reader.recipes["adapt"].loss]
        with execution_precision("f32"),execution_placement("cpu"),t.no_grad():
            _,env=environment()
            args,_,_=bind_model_payload(read_store(self.base),split_inputs(raw,fn),reader,fn,t,env)
            ref=execute(program,fn,reader.adapters["attention_delta"].apply(fn,args,
                {k:tensor(v,t) for k,v in selected["factors"].items()}),t,reader).item()
        t.testing.assert_close(t.tensor(ref),t.tensor(report["loss"]),atol=2e-6,rtol=2e-5)
        calls=[]; eager=PackedTensor.eager
        def observed(leaf,t,dtype):
            calls.append((leaf["dtype"],dtype))
            return eager(leaf,t,dtype)
        with patch.object(PackedTensor,"eager",observed):
            direct=command(options(list(map(str,(*request,*flags)))))
        self.assertEqual(direct,report)
        self.assertEqual(len(calls),426)
        self.assertEqual(sum(src=="BF16" and dst==t.bfloat16 for src,dst in calls),201)
        self.assertFalse(any(src=="BF16" and dst!=t.bfloat16 for src,dst in calls))
        # A compatible artifact relabeled step three still cannot replace selection.
        stale=self.root/"stale.json"
        save(stale,"axl-adapter-1",dict(selected,factors=state["parameters"]))
        paths=[]; read=scorer.split_file
        def observed_split(path,*args):
            paths.append(path)
            return read(path,*args)
        with patch.object(scorer,"split_file",observed_split):
            with self.assertRaises(Fault):
                command(options(list(map(str,(*request[:-1],stale,*flags)))))
        self.assertNotIn(held.resolve(),paths)
        wrong=self.root/"wrong-base.json"
        save(wrong,"axl-adapter-1",dict(selected,base_content_sha256="0"*64))
        paths.clear()
        with patch.object(scorer,"split_file",observed_split):
            with self.assertRaisesRegex(Fault,"Actual mixed packed-base content differs"):
                command(options(list(map(str,(*request[:-1],wrong,*flags)))))
        self.assertNotIn(held.resolve(),paths)
        self.reject(*request[:-1],stale,*flags,code="E-HOLDOUT-IDENTITY")
        self.reject(*request,code="E-HOLDOUT-GATE")
        self.reject(*request,*flags,"--bounded-loss-rows",3,code="E-HOLDOUT-GATE")
        self.policy.write_text(json.dumps(dict(self.settings,vocab_tile=8)))
        self.reject(*request,*flags,code="E-HOLDOUT-IDENTITY")
        self.policy.write_text(json.dumps(self.settings))
        self.build("paused","--max-steps",3)
        self.reject("score-adapter",self.src,"--recipe","adapt","--model",self.base,
                    "--checkpoint",self.root/"paused.ck","--adapter",self.root/"paused.json",
                    *flags,code="E-HOLDOUT-IDENTITY")
        # Test labels change loss, not training or validation selection.
        raw["inputs"]["targets"][2][0:2]=[2,3]
        held.write_text(json.dumps(raw))
        self.build("repeat")
        self.assertEqual(adapter.read_bytes(),(self.root/"repeat.json").read_bytes())
        self.assertEqual(checkpoint.read_bytes(),(self.root/"repeat.ck").read_bytes())
        changed=cli(*request,*flags)
        self.assertNotEqual(changed["loss"],report["loss"])
        self.assertNotEqual(changed["data_digest"],report["data_digest"])
        self.assertEqual(changed["adapter_digest"],report["adapter_digest"])
        train=folder/"train.json"; old=train.read_text()
        edited=json.loads(old); edited["inputs"]["targets"][0][0]=8
        train.write_text(json.dumps(edited))
        self.reject(*request,*flags,code="E-HOLDOUT-IDENTITY")
        train.write_text(old)
        raw["ids"][0]="train-0"; held.write_text(json.dumps(raw))
        self.reject(*request,*flags,code="E-SPLIT")
        raw["ids"][0]="held-0"; raw["inputs"]["mask"]=[[0]*6]*3
        held.write_text(json.dumps(raw))
        self.reject(*request,*flags,code="E-EMPTY")
        self.assertEqual(original,self.base.read_bytes())
        self.assertEqual(selected,load(adapter,"axl-adapter-1"))
        self.assertEqual(state,load(checkpoint,"axl-fit-1"))
        print(json.dumps(dict(mixed=report,dense_reference_loss=ref,changed_test=changed,
                              actual_materialized_leaves=len(calls),retained_never_widened=True,
                              identical_training=True,stale_rejected_before_test_read=True)))

    def test_actual_bind_never_widens_retained_source_and_hash_is_bounded(self):
        from unittest.mock import patch
        from axl.cli import command,options
        from axl.weight_store import PackedTensor,bound_base_key
        self.prepare()
        t=load_torch()
        calls=[]
        original=PackedTensor.eager
        def observed(leaf,torch,dtype):
            calls.append((leaf["dtype"],dtype))
            return original(leaf,torch,dtype)
        with patch.object(PackedTensor,"eager",observed):
            result=command(options(["build",str(self.src),"--recipe","adapt","--mixed-storage",str(self.policy),
                                  "--adapter-out",str(self.root/"one.json"),"--max-steps","1"]))
        self.assertTrue(result["mixed_storage"]["frozen_unchanged"])
        self.assertEqual(sum(src=="BF16" and dst==t.bfloat16 for src,dst in calls),201)
        self.assertFalse(any(src=="BF16" and dst!=t.bfloat16 for src,dst in calls))
        self.assertEqual(len(calls),426)
        # Multiple >1 MiB chunks and noncontiguous layout still hash exactly
        # like the ordinary full logical FP32 base.
        w=t.arange(513*1024,dtype=t.float32).reshape(513,1024).bfloat16().T
        model={"roots":{"p":"M.params"},"parameters":{}}
        self.assertEqual(bound_base_key(model,{"p":{"w":w}},t,logical_dtype=t.float32),
                         bound_base_key(model,{"p":{"w":w.float()}},t))
        from axl.mixed_storage import MixedRecipeLoss
        from axl.runtime import execution_precision
        from axl.ir import Fault
        from axl.weight_store import read_store
        reader=Reader(self.src.read_text(),self.src); program=reader.compile()
        with execution_precision("f32"):
            bridge=MixedRecipeLoss(self.policy,program,program["adaptation_loss"],reader.adapters["attention_delta"])
            weights,_=bridge.load(read_store(self.base),t)
            bridge.check_frozen(weights,t)
            old=weights["p"].pop("embed")
            with self.assertRaises(Fault):
                bridge.check_frozen(weights,t)
            weights["p"]["embed"]=old
            old.add_(1)
            with self.assertRaisesRegex(Fault,"Frozen base changed"):
                bridge.check_frozen(weights,t)

    def test_mixed_probe_matches_actual_update_and_preserves_base(self):
        from axl.dataset import load
        from axl.cli import digest,command,options
        from axl.ir import Fault
        from unittest.mock import patch
        self.prepare()
        self.build("resume-source","--max-steps",2)
        self.build("step-three","--max-steps",1,"--resume",self.root/"resume-source.ck")
        state=load(self.root/"resume-source.ck","axl-fit-1")
        next_state=load(self.root/"step-three.ck","axl-fit-1")
        args=("probe",self.src,"--recipe","adapt","--mixed-storage",self.policy,
              "--resume",self.root/"resume-source.ck")
        original={p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        report=cli(*args)
        self.assertTrue(report["passed"])
        self.assertEqual(report["step"],3)
        self.assertEqual(report["loss_execution"],state["signature"]["loss_execution"])
        self.assertEqual(report["factor_digest_before"],digest(state["parameters"]))
        self.assertEqual(report["factor_digest_after"],digest(next_state["parameters"]))
        self.assertNotEqual(report["factor_digest_before"],report["factor_digest_after"])
        self.assertTrue(report["changed_trainable"])
        self.assertTrue(report["frozen_unchanged"])
        self.assertTrue(report["mixed_storage"]["frozen_unchanged"])
        self.assertEqual(report["frozen_leaf_count"],426)
        self.assertEqual(report["frozen_snapshot_bytes"],0)
        self.assertEqual(report["mixed_storage"]["retained_bf16_leaves"],201)
        self.assertEqual(report["frozen_digest_before"],report["frozen_digest_after"])
        self.assertGreater(report["loss_tiles"]["training"]["tied_loss"]["forward_projected_rows"],0)
        self.assertTrue(all("first_row_prefix" not in item for item in report["sample"].values()))
        self.assertEqual(original,{p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        from axl.probe import MixedUpdateProbe
        real=MixedUpdateProbe.begin
        def begin(observer,leaves,selected):
            real(observer,leaves,selected)
            self.assertEqual(set(observer.before),set(selected))
            # A data alias bypasses the tensor version counter; the final hash must still reject.
            victim=next(v for k,v in leaves.items() if k not in selected)
            victim.data.add_(1)
        with patch.object(MixedUpdateProbe,"begin",begin):
            with self.assertRaisesRegex(Fault,"Frozen base content changed during mixed probe"):
                command(options(list(map(str,args))))
        self.assertEqual(original,{p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.reject("probe",self.src,"--recipe","adapt","--resume",self.root/"resume-source.ck",code="E-CHECKPOINT")
        self.policy.write_text(json.dumps(dict(self.settings,vocab_tile=8)))
        self.reject(*args,code="E-CHECKPOINT")
        self.policy.write_text(original[self.policy].decode())
        print(json.dumps(dict(step=report["step"],changed_trainable=report["changed_trainable"],
              factor_digest_before=report["factor_digest_before"],factor_digest_after=report["factor_digest_after"],
              frozen_leaf_count=report["frozen_leaf_count"],frozen_snapshot_bytes=report["frozen_snapshot_bytes"],
              loss_before=report["loss_before"],loss_after=report["loss_after"],loss_scope=report["loss_scope"],
              frozen_digest_before=report["frozen_digest_before"],frozen_digest_after=report["frozen_digest_after"],
              mixed_storage=report["mixed_storage"],tied_loss_tiles={k:v["tied_loss"] for k,v in report["loss_tiles"].items()},exact_checkpoint_parity=True,
              input_artifacts_unchanged=True)))

    def test_mixed_probe_missing_leaf_and_noop_cannot_pass(self):
        from axl.probe import MixedUpdateProbe
        from axl.ir import Fault
        t=load_torch()
        leaves={"p.frozen":t.ones((2,2),dtype=t.bfloat16),"f":t.ones(2)}
        observer=MixedUpdateProbe()
        large=t.arange(1024*1024,dtype=t.float32).reshape(1024,1024).bfloat16().T
        self.assertEqual(observer.frozen_key({"x":large}),observer.frozen_key({"x":large.contiguous()}))
        before=observer.frozen_key({"x":large})
        large[-1,-1]=0
        self.assertNotEqual(before,observer.frozen_key({"x":large}))
        observer.begin(leaves,["f"])
        with self.assertRaises(Fault):
            observer.finish({"f":leaves["f"]},1,dict(loss=1.,after=1.),velocity={},adamw=None,pending=None)
        report=observer.finish(leaves,1,dict(loss=1.,after=1.),velocity={},adamw=None,pending=None)
        self.assertFalse(report["passed"])
        self.assertEqual(report["changed_trainable"],[])
        self.assertTrue(report["frozen_unchanged"])
        leaves["p.frozen"].data.add_(1)
        with self.assertRaises(Fault):
            observer.finish(leaves,1,dict(loss=1.,after=1.),velocity={},adamw=None,pending=None)

    def test_mixed_binary_checkpoint_resume_probe_and_selected_holdout(self):
        from zipfile import ZipFile
        from struct import pack,unpack
        from axl.dataset import load
        from axl.cli import digest
        self.prepare()
        folder=self.root/"lora-fixture"
        manifest=folder/"dataset.json"
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()),test="test.json")))
        held=folder/"test.json"
        held.write_text(json.dumps(dict(ids=["held-0","held-1","held-2"],inputs=dict(
            tokens=[[5,14,16,32,8,6],[6,9,1,10,2,3],[36,37,38,39,40,41]],
            targets=[[-99]*6,[-99]*6,[37,38,-99,40,41,42]],
            mask=[[0]*6,[0]*6,[1,1,0,1,1,1]]))))
        original=self.base.read_bytes()
        def binary_build(name,*flags):
            return cli("build",self.src,"--recipe","adapt","--mixed-storage",self.policy,
                "--adapter-out",self.root/(name+".json"),"--checkpoint",self.root/(name+".axlc"),*flags)
        self.build("json-full")
        self.build("json-partial","--max-steps",2)
        partial=binary_build("binary-partial","--max-steps",2)
        binary=self.root/"binary-partial.axlc"
        partial_state=load(binary,"axl-fit-1")
        self.assertEqual(partial_state,load(self.root/"json-partial.ck","axl-fit-1"))
        self.assertEqual(partial["step"],2)
        self.assertTrue(any(x!=0 for v in partial_state["parameters"].values() for x in v["data"]))
        self.assertTrue(any(x!=0 for v in partial_state["moments"]["first"].values() for x in v["data"]))
        probe=("probe",self.src,"--recipe","adapt","--mixed-storage",self.policy,"--resume")
        binary_bytes=binary.read_bytes()
        report=cli(*probe,binary)
        self.assertEqual(report,cli(*probe,self.root/"json-partial.ck"))
        self.assertTrue(report["passed"])
        self.assertTrue(report["changed_trainable"])
        self.assertTrue(report["frozen_unchanged"])
        self.assertEqual(report["factor_digest_before"],digest(partial_state["parameters"]))
        self.assertEqual(binary_bytes,binary.read_bytes())
        out=binary_build("binary-resumed","--resume",binary)
        final=self.root/"binary-resumed.axlc"
        binary_state=load(final,"axl-fit-1")
        json_state=load(self.root/"json-full.ck","axl-fit-1")
        self.assertEqual(binary_state,json_state)
        self.assertEqual((self.root/"binary-resumed.json").read_bytes(),(self.root/"json-full.json").read_bytes())
        self.assertEqual((out["step"],out["model_step"]),(6,3))
        self.assertNotEqual(binary_state["selection"]["weights"],binary_state["parameters"])
        args=("score-adapter",self.src,"--recipe","adapt","--model",self.base,
              "--adapter",self.root/"binary-resumed.json","--mixed-storage",self.policy,"--checkpoint")
        final_bytes=final.read_bytes()
        score=cli(*args,final)
        self.assertEqual(score,cli(*args,self.root/"json-full.ck"))
        self.assertEqual(score["selected_factors_digest"],digest(binary_state["selection"]["weights"]))
        self.assertEqual(score["checkpoint_digest"],digest(json_state))
        self.assertEqual(score["active_tokens"],5)
        self.assertTrue(score["mixed_storage"]["frozen_unchanged"])
        self.assertEqual(final_bytes,final.read_bytes())
        # Rewrite valid ZIPs (CRC recomputed), but retain the original payload digest.
        # Corrupt an actual factor's binary bytes, then policy metadata.
        with ZipFile(binary) as z:
            payloads={n:z.read(n) for n in z.namelist()}
        meta=json.loads(payloads["manifest.json"])
        entry=next(iter(meta["state"]["parameters"].values()))["$f64"]
        data=payloads[entry]
        altered=dict(payloads)
        altered[entry]=pack("<d",unpack("<d",data[:8])[0]+1)+data[8:]
        bad=self.root/"corrupt-factor.axlc"
        with ZipFile(bad,"w") as z:
            for k,v in altered.items(): z.writestr(k,v)
        self.reject(*probe,bad,code="E-CHECKPOINT")
        with ZipFile(final) as z:
            payloads={n:z.read(n) for n in z.namelist()}
        meta=json.loads(payloads["manifest.json"])
        meta["state"]["signature"]["mixed_base_content_sha256"]="0"*64
        payloads["manifest.json"]=json.dumps(meta).encode()
        bad_meta=self.root/"corrupt-policy.axlc"
        with ZipFile(bad_meta,"w") as z:
            for k,v in payloads.items(): z.writestr(k,v)
        self.reject(*args,bad_meta,code="E-CHECKPOINT")
        self.policy.write_text(json.dumps(dict(self.settings,vocab_tile=8)))
        self.reject(*probe,binary,code="E-CHECKPOINT")
        self.policy.write_text(json.dumps(self.settings))
        self.assertEqual(original,self.base.read_bytes())
        self.assertEqual(binary_bytes,binary.read_bytes())
        self.assertEqual(final_bytes,final.read_bytes())
        print(json.dumps(dict(
            scope="Actual mixed-storage binary checkpoint route on reduced synthetic 32-block CPU f32 graph",
            partial_step=2,final_step=6,selected_step=3,
            partial_payload_digest=digest(partial_state),final_payload_digest=digest(binary_state),
            selected_factors_digest=score["selected_factors_digest"],
            probe_factor_before=report["factor_digest_before"],probe_factor_after=report["factor_digest_after"],
            score_loss=score["loss"],active_tokens=score["active_tokens"],
            frozen_leaf_count=report["frozen_leaf_count"],frozen_unchanged=score["mixed_storage"]["frozen_unchanged"],
            json_binary_partial_exact=True,json_binary_final_exact=True,adapter_bytes_exact=True,
            probe_exact=True,selected_holdout_exact=True,corrupt_factor_rejected=True,
            corrupt_metadata_rejected=True,changed_policy_rejected=True,input_artifacts_unchanged=True,
            binary_partial_bytes=len(binary_bytes),binary_final_bytes=len(final_bytes),
            json_partial_bytes=(self.root/"json-partial.ck").stat().st_size,
            json_final_bytes=(self.root/"json-full.ck").stat().st_size)))

    def test_selected_adapter_safetensors_export_preserves_factors_and_logits(self):
        from axl.cli import digest
        from axl.dataset import load,save,encode_tensor
        from axl.runtime import tensor,execution_precision
        from axl.weight_store import read_store
        import hashlib
        self.prepare()
        folder=self.root/"lora-fixture"
        manifest=folder/"dataset.json"
        # The reserved file deliberately does not exist. Export must not score
        # or examine heldout values to decide what factors to publish.
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()),test="unopened-test.json")))
        trained=self.build("selected")
        adapter,checkpoint=self.root/"selected.json",self.root/"selected.ck"
        original={p:p.read_bytes() for p in (self.base,adapter,checkpoint,manifest,self.policy)}
        selected,state=load(adapter,"axl-adapter-1"),load(checkpoint,"axl-fit-1")
        self.assertEqual((trained["step"],trained["model_step"]),(6,3))
        self.assertNotEqual(state["parameters"],state["selection"]["weights"])
        out=self.root/"external"
        request=("export-adapter",self.src,"--recipe","adapt","--model",self.base,
                 "--checkpoint",checkpoint,"--adapter",adapter,"--mixed-storage",self.policy)
        report=cli(*request,"--out",out)
        self.assertEqual(report["selected_step"],3)
        self.assertEqual(report["training_step"],6)
        self.assertEqual(report["selected_factors_digest"],digest(state["selection"]["weights"]))
        self.assertEqual(report["base_content_sha256"],selected["base_content_sha256"])
        weights=out/"adapter.safetensors"
        contract=json.loads((out/"adapter-manifest.json").read_text())
        self.assertEqual(contract["format"],"axl-selected-lora-safetensors-1")
        self.assertEqual(contract["rank"],4)
        self.assertEqual(contract["alpha"],8)
        self.assertEqual(contract["scale"],2)
        self.assertEqual(contract["selected_factors_digest"],report["selected_factors_digest"])
        self.assertEqual(contract["sha256"],hashlib.sha256(weights.read_bytes()).hexdigest())
        names={"p.l0.qkv":"model.language_model.layers.0.linear_attn.in_proj_qkv",
               "p.l3.q":"model.language_model.layers.3.self_attn.q_proj",
               "p.l3.v":"model.language_model.layers.3.self_attn.v_proj",
               "p.l31.q":"model.language_model.layers.31.self_attn.q_proj",
               "p.l31.v":"model.language_model.layers.31.self_attn.v_proj"}
        catalog=Catalog(weights,False)
        self.assertEqual(set(catalog.entries),{n+".lora_"+f+".weight" for n in names.values() for f in ("A","B")})
        t=load_torch()
        try:
            from safetensors import safe_open,__version__ as reference_version
        except ImportError:
            safe_open=None
            reference_version=None
        if safe_open is not None:
            with safe_open(str(weights),framework="pt",device="cpu") as f:
                external={k:f.get_tensor(k) for k in f.keys()}
            self.assertEqual(set(external),set(catalog.entries))
        else:
            external={k:catalog.load(k,t)[0] for k in catalog.entries}
        recovered={}
        peak=0.0
        packed=read_store(self.base)
        for path,external_name in names.items():
            self.assertEqual(contract["targets"][path]["base_weight"],external_name+".weight")
            self.assertEqual(contract["targets"][path]["transform"],"transpose")
            a,b=(external[external_name+".lora_"+f+".weight"] for f in ("A","B"))
            self.assertEqual(a.dtype,t.float32); self.assertEqual(b.dtype,t.float32)
            with execution_precision("f32"):
                old_a,old_b=(tensor(selected["factors"][path+"."+f],t) for f in ("A","B"))
                self.assertTrue(t.equal(a,old_a.T))
                self.assertTrue(t.equal(b,old_b.T))
                for f,v in (("A",a),("B",b)):
                    recovered[path+"."+f]=encode_tensor(v.T.contiguous())
                node=packed["parameters"]
                for k in path.split("."): node=node[k]
                w=tensor(node,t)
            x=t.arange(3*w.shape[0],dtype=t.float32).reshape(3,-1)/10
            native=x @ (w+2*(old_a@old_b))
            peer=t.nn.functional.linear(x,w.T+2*(b@a))
            t.testing.assert_close(peer,native,atol=2e-6,rtol=2e-5)
            peak=max(peak,(peer-native).abs().max().item())
        self.assertEqual(digest(recovered),digest(state["selection"]["weights"]))
        reloaded=self.root/"roundtrip.json"
        save(reloaded,"axl-adapter-1",dict(selected,factors=recovered))
        inp=self.root/"input.json"; inp.write_text(json.dumps({"tokens":[[0,5,15,3,17,1,42]]}))
        pred=("predict",self.src,"--entry","QwenText.forward","--model",self.base,"--inputs",inp)
        baseline=cli(*pred)["result"]
        original_logits=cli(*pred,"--adapter",adapter)["result"]
        self.assertNotEqual(baseline,original_logits)
        self.assertEqual(cli(*pred,"--adapter",reloaded)["result"],original_logits)
        self.assertEqual(original,{p:p.read_bytes() for p in original})
        self.assertFalse((folder/"unopened-test.json").exists())
        # Observe actual binding in the public command, not an inferred count.
        from unittest.mock import patch
        from axl.cli import command,options
        from axl.weight_store import PackedTensor
        real=PackedTensor.eager
        calls=[]
        def observed(leaf,t,dtype):
            calls.append((leaf["dtype"],dtype))
            return real(leaf,t,dtype)
        repeated=self.root/"external-repeat"
        with patch.object(PackedTensor,"eager",observed):
            repeat_report=command(options(list(map(str,(*request,"--out",repeated)))))
        self.assertEqual(len(calls),426)
        self.assertEqual(sum(src=="BF16" and dst==t.bfloat16 for src,dst in calls),201)
        self.assertFalse(any(src=="BF16" and dst!=t.bfloat16 for src,dst in calls))
        self.assertEqual(dict(report,out=str(repeated)),repeat_report)
        self.assertEqual(weights.read_bytes(),(repeated/"adapter.safetensors").read_bytes())
        self.assertEqual((out/"adapter-manifest.json").read_bytes(),(repeated/"adapter-manifest.json").read_bytes())
        before={p:p.read_bytes() for p in out.iterdir()}
        self.reject(*request,"--out",out,code="E-ARTIFACT")
        self.assertEqual(before,{p:p.read_bytes() for p in out.iterdir()})
        bad=self.root/"stale.json"
        save(bad,"axl-adapter-1",dict(selected,factors=state["parameters"]))
        badout=self.root/"rejected"
        self.reject("export-adapter",self.src,"--recipe","adapt","--model",self.base,
                    "--checkpoint",checkpoint,"--adapter",bad,"--mixed-storage",self.policy,
                    "--out",badout,code="E-HOLDOUT-IDENTITY")
        self.assertFalse(badout.exists())
        self.policy.write_text(json.dumps(dict(self.settings,vocab_tile=8)))
        self.reject(*request,"--out",badout,code="E-HOLDOUT-IDENTITY")
        self.assertFalse(badout.exists())
        self.policy.write_bytes(original[self.policy])
        self.assertEqual(original,{p:p.read_bytes() for p in original})
        print(json.dumps(dict(report=report,reference_reader=reference_version,
            roundtrip_factors_exact=True,roundtrip_logits_exact=True,
            projection_max_abs_error=peak,heldout_unopened=True,base_unchanged=True,
            stale_rejected=True,policy_mismatch_rejected=True,existing_output_unchanged=True,
            actual_materialized_leaves=len(calls),retained_never_widened=True,repeat_bytes_exact=True,
            safetensors_bytes=weights.stat().st_size)))

    def test_selected_export_rejects_nontransposed_external_mapping(self):
        # Imported source layout can be valid for the AXL graph but unsuitable
        # for this external linear convention. Train a real identity-mapped
        # projection, then prove export refuses it without creating an artifact.
        self.prepare()
        self.src.write_text(self.src.read_text().replace(
            'map p.l*.q = "model.language_model.layers.*.self_attn.q_proj.weight" transpose',
            'map p.l*.q = "model.language_model.layers.*.self_attn.q_proj.weight"'))
        reader=Reader(self.src.read_text(),self.src)
        catalog=Catalog(self.root/"model.safetensors.index.json",True)
        t=load_torch()
        rows={}
        for key,(_,_,desc) in catalog.entries.items():
            if key.endswith(".self_attn.q_proj.weight"):
                w,_=catalog.load(key,t); w=w.T.contiguous()
                rows[key]=(list(w.shape),desc["dtype"],ctypes.string_at(w.data_ptr(),w.numel()*w.element_size()))
            else:
                rows[key]=(desc["shape"],desc["dtype"],catalog.raw(key))
        shard=self.root/"identity-layout.safetensors"
        write_shard(shard,rows)
        (self.root/"model.safetensors.index.json").write_text(json.dumps(
            {"weight_map":{k:shard.name for k in rows}},sort_keys=True))
        cli("import-weights",self.src,"--out",self.base)
        original=self.base.read_bytes()
        trained=self.build("identity-layout")
        self.assertEqual((trained["step"],trained["model_step"]),(6,3))
        self.assertTrue(trained["mixed_storage"]["frozen_unchanged"])
        out=self.root/"reject-layout"
        self.reject("export-adapter",self.src,"--recipe","adapt","--model",self.base,
                    "--checkpoint",self.root/"identity-layout.ck","--adapter",self.root/"identity-layout.json",
                    "--mixed-storage",self.policy,"--out",out,code="E-ADAPTER-EXPORT")
        self.assertFalse(out.exists())
        self.assertEqual(original,self.base.read_bytes())

    def test_mixed_preflight_fails_closed(self):
        self.prepare()
        bad=self.root/"bad.json"
        args=("build",self.src,"--recipe","adapt","--adapter-out",bad,"--mixed-storage",self.policy)
        self.reject("probe",self.src,"--recipe","adapt","--mixed-storage",self.policy,"--factorized-lora",code="E-MIXED-STORAGE-GATE")
        self.reject(*args,"--factorized-lora",code="E-MIXED-STORAGE-GATE")
        self.reject(*args,"--target","stdlib-cpu",code="E-MIXED-STORAGE-GATE")
        self.policy.write_text(json.dumps(dict(self.settings,projection_tile=0)))
        self.reject(*args,code="E-MIXED-STORAGE-GATE")
        self.policy.write_text(json.dumps(dict(self.settings,projections=self.settings["projections"]+["p.l0.a"])))
        self.reject(*args,code="E-MIXED-STORAGE-GATE")
        self.policy.write_text(json.dumps(self.settings))
        manifest=self.root/"lora-fixture/dataset.json"
        manifest.write_text(json.dumps({"format":"axl-shards-1"}))
        self.reject(*args,code="E-MIXED-STORAGE-GATE")
        self.assertFalse(bad.exists())


if __name__=="__main__":
    unittest.main()
