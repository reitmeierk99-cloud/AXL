"""Qualification-only packed BF16 leaf policy and complete synthetic Qwen graph.

Only selected, proven frozen RHS projections and a direct tied input/head stay
BF16 in storage. Every operation executes in FP32; no new runtime mode.
"""
import argparse
import ctypes
import json
import math
from pathlib import Path
import shutil
import tempfile

from axl.bounded_loss import BoundedLossPlan
from axl.factorized_lora import projection_sites, FactorizedPlan, factorized_project
from axl.ir import Fault, OPS, Record, parameter_axes, masked_cross_entropy
from axl.recipe import parameter_types
from axl.runtime import execution_precision, load_torch, execute, tensor
from axl.weight_store import PackedTensor
from verification.factorized_lora_gate import _compare, _flatten, ATOL, RTOL
from verification.frozen_storage_gate import frozen_projection, _digest
from verification.tied_storage_gate import gather, tied_loss

ROOT = Path(__file__).resolve().parents[1]


def reject(reason, **details):
    raise Fault("E-MIXED-STORAGE-GATE",reason,"check",**details)


def packed_leaves(tree, prefix=""):
    if isinstance(tree,PackedTensor):
        yield prefix,tree
    elif isinstance(tree,dict):
        for name,value in tree.items():
            yield from packed_leaves(value, f"{prefix}.{name}" if prefix else name)
    else:
        reject("Expected verified packed tensor descriptor.",path=prefix)


class MixedPlan:
    """Explicit path policy; no automatic rounding or casting of unproven leaves."""
    def __init__(self,program,loss,adapter,projections,*,trainable=()):
        self.loss_plan=BoundedLossPlan(program,loss,adapter,1)
        self.program=self.loss_plan.prefix_program
        self.fn=self.loss_plan.prefix
        self.adapter=adapter
        self.head=next(iter(self.fn.params))+"."+self.loss_plan.field
        self.shapes=parameter_types(self.fn)
        projections=tuple(projections)
        if (not projections or len(set(projections))!=len(projections)
                or self.head in projections or tuple(trainable)):
            reject("Only explicit, unique, frozen non-head matrix leaves are eligible.")
        if not set(projections) <= set(self.shapes):
            reject("Unknown requested leaf.")
        self.sites=projection_sites(self.program,self.fn.name,
                                    {path:self.shapes[path] for path in projections})
        if len(self.sites)!=len(projections):
            reject("Retained projection must have exactly one checked consumer.")
        if self.head in adapter.shapes:
            reject("Tied table cannot be adapted.")
        self.roles={path:("tied-bf16" if path==self.head else
                          "projection-bf16" if path in projections else "eager-fp32")
                    for path in sorted(self.shapes)}
        self.resident_bytes=sum(math.prod(self.shapes[path])*(4 if role=="eager-fp32" else 2)
                                for path,role in self.roles.items())
        self.adapter_sites=projection_sites(self.program,self.fn.name,adapter.shapes)
        self.gather_sites={ (i,):ins for i,ins in enumerate(self.fn.code,len(self.fn.params))
                            if ins.op=="embedding" }
        # The bounded-loss proof disallows escaped head fields. Be stricter:
        # the only embedding call in this restricted route must be the tied lookup.
        if len(self.gather_sites)!=1:
            reject("Expected exactly one tied embedding lookup.")

    def load(self,base,t,*,retained):
        """Load real packed bytes without first expanding selected leaves to FP32."""
        leaves=dict(packed_leaves(base["parameters"]))
        if leaves.keys()!=self.roles.keys():
            reject("Packed leaves differ from storage policy.")
        for path,value in leaves.items():
            if (tuple(value["shape"])!=tuple(self.shapes[path])
                    or (self.roles[path]!="eager-fp32" and value["dtype"]!="BF16")):
                reject("Packed shape or retained source dtype differs.",path=path)
        def read(node,path):
            if isinstance(node,PackedTensor):
                dtype=t.bfloat16 if retained and self.roles[path]!="eager-fp32" else t.float32
                return tensor(node,t,dtype=dtype)
            return {key:read(value,f"{path}.{key}" if path else key) for key,value in node.items()}
        result=read(base["parameters"],"")
        self.validate(result,t,retained=retained)
        return result

    def validate(self,tree,t,*,retained):
        leaves=_flatten(tree)
        if leaves.keys()!=self.roles.keys():
            reject("Bound leaves differ from storage policy.")
        pointers=set()
        for path,value in leaves.items():
            dtype=t.bfloat16 if retained and self.roles[path]!="eager-fp32" else t.float32
            if (not isinstance(value,t.Tensor) or tuple(value.shape)!=tuple(self.shapes[path])
                    or value.dtype!=dtype or value.device.type!="cpu" or value.requires_grad
                    or not value.numel()):
                reject("Incompatible or trainable bound base leaf.",path=path)
            ptr=value.untyped_storage().data_ptr()
            if ptr in pointers:
                reject("Bound frozen leaves alias.",path=path)
            pointers.add(ptr)
        return leaves,pointers

    def prefix(self,tree,tokens,factors,t,*,retained,stats,reader=None):
        leaves,pointers=self.validate(tree,t,retained=retained)
        shapes=self.adapter.factor_shapes()
        if set(factors)!=set(shapes):
            reject("Factor paths differ.")
        for path,v in factors.items():
            if (not isinstance(v,t.Tensor) or tuple(v.shape)!=tuple(shapes[path])
                    or v.dtype!=t.float32 or v.device.type!="cpu"
                    or not t.isfinite(v).all().item()
                    or v.untyped_storage().data_ptr() in pointers):
                reject("Incompatible or aliased factor.",path=path)
            pointers.add(v.untyped_storage().data_ptr())
        visited=set()
        looked_up=False

        def evaluate(name,args,path=()):
            nonlocal looked_up
            fn=self.program[name]
            slots=list(args)
            for ins in fn.code:
                here=path+(len(slots),)
                values=[slots[i] for i in ins.operands]
                if retained and here in self.sites:
                    target=self.sites[here]
                    if (here in visited or ins.op!="matmul" or values[1] is not leaves[target]):
                        reject("Bound projection differs from proof.",path=target)
                    visited.add(here)
                    x,w=values
                    result=frozen_projection(x,w,min(5,w.shape[1]),t,stats.setdefault(target,{}))
                    if target in self.adapter.shapes:
                        result=result+(self.adapter.alpha/self.adapter.rank)*(
                            (x@factors[target+".A"])@factors[target+".B"])
                elif here in self.adapter_sites:
                    target=self.adapter_sites[here]
                    result=factorized_project(*values,factors[target+".A"],factors[target+".B"],
                                              self.adapter.alpha/self.adapter.rank)
                elif retained and here in self.gather_sites:
                    ids,w=values
                    if looked_up or w is not leaves[self.head]:
                        reject("Bound tied lookup differs from proof.")
                    looked_up=True
                    result=gather(w,ids.reshape(-1),3,t,stats.setdefault(self.head,{})).reshape(*ids.shape,w.shape[1])
                elif ins.op.startswith("field:"):
                    result=values[0][ins.op[6:]]
                elif ins.op in self.program:
                    result=evaluate(ins.op,values,here)
                elif ins.op in OPS:
                    op=OPS[ins.op]
                    if op.layout:
                        layout=ins.detail
                        if ins.op=="reshape":
                            dims=parameter_axes(fn.params.values(),args)
                            layout=tuple(dims.get(n,n) for n in layout)
                        result=op.eager(*values,layout)
                    else:
                        result=op.eager(*values)
                else:
                    reject("Unknown experimental operation.",operation=ins.op)
                if not isinstance(ins.result,Record):
                    if (result.dtype!=t.float32 and not (retained and ins.op.startswith("field:")
                            and any(result is leaves[k] for k in self.roles if self.roles[k]!="eager-fp32"))) or not t.isfinite(result).all().item():
                        reject("Nonfinite or non-FP32 result.",operation=ins.op)
                slots.append(result)
            return slots[fn.output]
        hidden=evaluate(self.fn.name,[tree[next(iter(self.fn.params))],tokens])
        if retained and (visited!=set(self.sites) or not looked_up):
            reject("Not all proven retained consumers executed.")
        return hidden,len(visited)


def qwen_plan(reader,program,*,plan_type=MixedPlan):
    """Only explicitly named Qwen matrix roles; keep tiny/sensitive decay gates eager."""
    adapter=reader.adapters["attention_delta"]
    paths=[]
    for layer in range(32):
        roles=("ff.gate","ff.up","ff.down")
        roles+=("q","k","v","o") if layer%4==3 else ("qkv","z","out")
        paths.extend(f"p.l{layer}.{role}" for role in roles)
    plan=plan_type(program,program["adaptation_loss"],adapter,paths)
    if len(plan.roles)!=426 or len(plan.sites)!=200:
        reject("Expected the pinned 32-block Qwen text layout.")
    return plan


def tiny_receipt(example=ROOT/"examples/qwen35-text",*,plan_type=MixedPlan,native_loss=False):
    """Compare whole 32-block prefix/gradient and two LoRA updates on identical rounded bytes."""
    from axl.compiler import Reader
    from axl.cli import command,options,environment
    from axl.safeweights import Catalog,write_shard
    from axl.weight_store import read_store
    from axl.dataset import AdamW,encode_tensor,restore_tensors,validate_saved
    t=load_torch()
    with tempfile.TemporaryDirectory() as folder,execution_precision("f32"):
        root=Path(folder)
        tiny=example/"tiny"
        for name in ("config.json","dimensions.axl"):
            shutil.copyfile(tiny/name,root/name)
        source=root/"text.axl"
        shutil.copyfile(example/"text.axl",source)
        reader=Reader(source.read_text(),source)
        program=reader.compile()
        plan=qwen_plan(reader,program,plan_type=plan_type)
        adapter=plan.adapter
        original=Catalog(tiny/"model.safetensors.index.json",True)
        bindings=reader.weight_imports["pretrained"].bindings
        rows={}
        for b in bindings:
            _,_,desc=original.entries[b.source]
            value,info=original.load(b.source,t)
            if plan.roles[b.target]!="eager-fp32":
                value=value.to(t.bfloat16).contiguous()
                rows[b.source]=(desc["shape"],"BF16",ctypes.string_at(value.data_ptr(),value.numel()*2))
            else:
                rows[b.source]=(desc["shape"],desc["dtype"],original.raw(b.source))
        shard=root/"mixed.safetensors"
        write_shard(shard,rows)
        (root/"model.safetensors.index.json").write_text(json.dumps(
            {"weight_map":{key:shard.name for key in rows}},sort_keys=True))
        before_shard=_digest(shard)
        packed=root/"base.axlw"
        command(options(["import-weights",str(source),"--out",str(packed)]))
        before_file=_digest(packed)
        base=read_store(packed)
        _,env=environment()
        validate_saved(base,reader,program[adapter.entry],env)
        eager=plan.load(base,t,retained=False)
        mixed=plan.load(base,t,retained=True)
        f0,_=plan.validate(mixed,t,retained=True)
        frozen={k:v.clone() for k,v in f0.items()}
        initial={name:value for name,value in adapter.initialize(13,t).items()}
        gen=t.Generator().manual_seed(27)
        initial={k:(v if k.endswith(".A") else t.randn(v.shape,generator=gen)*.01)
                 for k,v in initial.items()}
        negatives=[]
        def refused(label,call):
            try:
                call()
            except Fault:
                negatives.append(label)
            else:
                raise AssertionError("Control not rejected: "+label)

        # All controls use the real source/role shapes and restore before execution.
        leaf=dict(packed_leaves(base["parameters"]))[plan.head]
        dtype=leaf["dtype"]
        leaf["dtype"]="F32"
        refused("wrong_source_dtype",lambda:plan.load(base,t,retained=True))
        leaf["dtype"]=dtype
        target=mixed["p"]["l0"]
        old=target["post"]
        target["post"]=target["pre"]
        refused("alias",lambda:plan.validate(mixed,t,retained=True))
        target["post"]=old
        target["qkv"].requires_grad_(True)
        refused("trainable",lambda:plan.validate(mixed,t,retained=True))
        target["qkv"].requires_grad_(False)
        old=target["qkv"]
        target["qkv"]=old.float()
        refused("wrong_bound_dtype",lambda:plan.validate(mixed,t,retained=True))
        target["qkv"]=old

        data=json.loads((example/"lora-fixture/train.json").read_text())["inputs"]
        tokens=t.tensor(data["tokens"],dtype=t.int64)
        y=t.tensor(data["targets"],dtype=t.int64)
        mask=t.tensor([[1,1,0,1,1,1],[1,0,1,1,0,1]],dtype=t.int64)
        def state():
            factors={k:v.clone().requires_grad_() for k,v in initial.items()}
            return factors,AdamW((.9,.999,1e-8,.01),factors,list(factors),t)
        def step(tree,state,retained,n):
            factors,opt=state
            stats={}
            if not retained:
                # Native checked FP32 factorized prefix, not the mixed evaluator.
                args=[tree["p"],tokens]
                reference=FactorizedPlan(plan.program,plan.fn,adapter).bind(args,factors,t)
                h=execute(plan.program,plan.fn,args,t,reader,factorized=reference)
                cost=masked_cross_entropy(h@tree["p"]["embed"].T,y,mask)
                sites=0
            elif native_loss:
                cost,h=plan._evaluate(program,program["adaptation_loss"],[tree["p"],tokens,y,mask],
                                      factors,t,reader,stats=stats)
                sites=sum(k in stats for k in plan.sites.values())
            else:
                h,sites=plan.prefix(tree,tokens,factors,t,retained=True,stats=stats,reader=reader)
                cost=tied_loss(h.reshape(-1,h.shape[-1]),tree["p"]["embed"],
                               y.flatten(),mask.flatten(),3,7,t,stats[plan.head])
            gradients=t.autograd.grad(cost,(h,*factors.values()))
            grads=dict(zip(factors,gradients[1:],strict=True))
            with t.no_grad():
                for name,g in grads.items():
                    opt.update(name,factors[name],g,n,.005)
            result=dict(hidden={"h":h.detach()},loss={"loss":cost.detach()},
                        hidden_gradient={"h":gradients[0]},factor_gradients=grads,
                        factors={k:v.detach().clone() for k,v in factors.items()},
                        moments={k:v.detach().clone() for k,v in _flatten(opt.moments).items()})
            return result,sites,stats

        left,right=state(),state()
        steps=[]
        for n in (1,2):
            a,_,_=step(eager,left,False,n)
            b,sites,stats=step(mixed,right,True,n)
            groups={k:_compare(a[k],b[k],t) for k in a}
            head_stats=stats["tied_loss"] if native_loss else stats[plan.head]
            steps.append(dict(step=n,groups=groups,reference_loss=a["loss"]["loss"].item(),
                              mixed_loss=b["loss"]["loss"].item(),
                              observed_retained_projections=sites,
                              projection_cast_elements=max(stats[k]["max_cast_elements"] for k in plan.sites.values()),
                              head_cast_elements=head_stats["max_cast_elements"],
                              projection_forward_tiles=sum(stats[k]["tiles_forward"] for k in plan.sites.values()),
                              projection_backward_sites=sum("tiles_backward" in stats[k] for k in plan.sites.values()),
                              head_forward_tiles=head_stats["forward_tiles"],
                              head_backward_tiles=head_stats["backward_tiles"]))
            if n==1:
                saved=json.loads(json.dumps(dict(factors={k:encode_tensor(v) for k,v in right[0].items()},
                                                  moments=right[1].snapshot())))
                resumed=state()
                with t.no_grad():
                    restore_tensors(saved["factors"],resumed[0],t)
                    resumed[1].restore(saved["moments"],t)
        r,_,_=step(mixed,resumed,True,2)
        exact=all(_compare(b[k],r[k],t,exact=True)["passed"] for k in b)
        evaluation={}
        if native_loss:
            # Three bounded example batches with unequal active counts 3,1,0.
            # No held-out data or training selection is involved.
            ids=t.cat((tokens,tokens[:1]),dim=0)
            targets=t.cat((y,y[:1]),dim=0)
            selected=t.zeros_like(targets)
            selected[0,:3]=1
            selected[1,0]=1
            targets[selected==0]=-100
            entry=program["adaptation_loss"]
            ev={}
            with t.no_grad():
                args=[eager["p"],ids]
                ref=FactorizedPlan(plan.program,plan.fn,adapter).bind(args,left[0],t)
                hidden=execute(plan.program,plan.fn,args,t,reader,factorized=ref)
                expected=masked_cross_entropy(hidden@eager["p"]["embed"].T,targets,selected).item()
                actual=plan.measure(program,entry,[mixed["p"],ids,targets,selected],
                                    right[0],t,reader,stats=ev)
                try:
                    plan.measure(program,entry,[mixed["p"],ids,targets,t.zeros_like(selected)],
                                 right[0],t,reader,stats={})
                except Fault as exc:
                    empty_rejected=exc.data["code"]=="E-EMPTY"
                else:
                    empty_rejected=False
            evaluation=dict(reference_loss=expected,mixed_loss=actual,active_count=int(selected.sum()),
                            projected_token_rows=ev["tied_loss"]["forward_projected_rows"],
                            max_examples_per_batch=ev["evaluation_batches"]["max_examples"],
                            batches=ev["evaluation_batches"]["calls"],empty_split_rejected=empty_rejected,
                            passed=math.isclose(expected,actual,rel_tol=RTOL,abs_tol=ATOL)
                                   and empty_rejected and ev["tied_loss"]["forward_projected_rows"]==ids.numel())
        again,_=plan.validate(mixed,t,retained=True)
        base_exact=all(t.equal(frozen[k],v) for k,v in again.items())
        files_exact=before_file==_digest(packed) and before_shard==_digest(shard)
        # Resident-byte sum over actual uniquely bound tensors, not RSS.
        actual_bytes=sum(v.numel()*v.element_size() for v in again.values())
        return dict(passed=actual_bytes==plan.resident_bytes and exact and base_exact and files_exact
                    and all(g["passed"] for s in steps for g in s["groups"].values())
                    and (not native_loss or evaluation["passed"]),
                    runtime_enabled=False,gpu_verified=False,pretrained_verified=False,
                    fixture="32-block reduced-width synthetic CPU, identical stored rounding",
                    retained_leaves=sum(v!="eager-fp32" for v in plan.roles.values()),
                    eager_leaves=sum(v=="eager-fp32" for v in plan.roles.values()),
                    executed_projection_sites=sites,bound_negative_controls=negatives,
                    resident_bytes=actual_bytes,eager_bytes=sum(v.numel()*v.element_size() for v in _flatten(eager).values()),
                    frozen_base_exact=base_exact,packed_file_unchanged=files_exact,
                    same_mode_resume_exact=exact,steps=steps,atol=ATOL,rtol=RTOL,
                    **({"evaluation":evaluation} if native_loss else {}))


def main():
    from axl.compiler import Reader
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    source=ROOT/"examples/qwen35-text/text.axl"
    reader=Reader(source.read_text(),source)
    plan=qwen_plan(reader,reader.compile())
    result=tiny_receipt()
    result["full_shape_only"]={
        "resident_bytes":plan.resident_bytes,
        "eager_bytes":sum(4*math.prod(s) for s in plan.shapes.values()),
        "roles":plan.roles,
        "actual_shard_dtypes_verified":False,"device_fit_verified":False}
    opt.out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
