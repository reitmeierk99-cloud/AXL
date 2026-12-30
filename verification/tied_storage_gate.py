"""Experimental frozen tied BF16 embedding/head, FP32 CPU math only.

The packed table is synthetic. Gather before casting; stream both token and
vocabulary tiles, then recompute probabilities in first-order backward.
This is not a native AXL precision mode or a pretrained qualification.
"""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from axl.runtime import load_torch
from verification.factorized_lora_gate import _compare, _rss
from verification.frozen_storage_gate import _digest

ROOT = Path(__file__).resolve().parents[1]


def _frozen(w, t):
    if (w.ndim != 2 or not w.numel() or w.dtype != t.bfloat16
            or w.requires_grad or w.device.type != "cpu"):
        raise ValueError("Expected frozen CPU BF16 table [V,H].")


def _observe(stats, key, tensor):
    stats[key] = max(stats.get(key, 0), tensor.numel())


def gather(w, ids, rows, t, stats=None):
    _frozen(w,t)
    if (ids.ndim != 1 or not ids.numel() or ids.dtype != t.int64
            or ids.device.type != "cpu" or type(rows) is not int or rows <= 0
            or ((ids < 0) | (ids >= len(w))).any().item()):
        raise ValueError("Invalid token IDs or gather tile.")
    if stats is None:
        stats = {}
    out = t.empty((len(ids),w.shape[1]),dtype=t.float32)
    for i in range(0,len(ids),rows):
        selected = w.index_select(0,ids[i:i+rows])
        piece = selected.float()
        if not t.isfinite(piece).all().item():
            raise ValueError("Nonfinite gathered embedding.")
        _observe(stats,"max_gather_elements",piece)
        out[i:i+rows] = piece
        del selected,piece
    return out


def tied_loss(x,w,y,mask,rows,vocab_tile,t,stats=None):
    """Compute an active-token mean; upcast at most one vocabulary tile.

    Only first-order hidden gradients. A finite check covers every projected
    row, including inactive ones; target bounds apply only to active labels.
    """
    _frozen(w,t)
    if (x.ndim != 2 or not x.numel() or x.shape[1] != w.shape[1]
            or x.dtype != t.float32 or y.shape != (len(x),) or mask.shape != y.shape
            or y.dtype != t.int64 or mask.dtype != t.int64
            or any(v.device.type != "cpu" for v in (x,y,mask))
            or type(rows) is not int or rows <= 0
            or type(vocab_tile) is not int or vocab_tile <= 0
            or x.untyped_storage().data_ptr() == w.untyped_storage().data_ptr()
            or not t.isfinite(x).all().item()):
        raise ValueError("Invalid hidden input, labels, mask or tile.")
    if ((mask!=0)&(mask!=1)).any().item():
        raise ValueError("Invalid binary mask.")
    active = mask.bool()
    count = int(active.sum().item())
    if not count or ((y[active]<0)|(y[active]>=len(w))).any().item():
        raise ValueError("Empty loss or invalid active target.")
    if stats is None:
        stats = {}

    def project(h,weight,j,phase):
        piece = weight[j:j+vocab_tile].float()
        _observe(stats,"max_cast_elements",piece)
        _observe(stats,"max_"+phase+"_cast_elements",piece)
        if not t.isfinite(piece).all().item():
            raise ValueError("Nonfinite frozen head weight.")
        logits = h @ piece.T
        _observe(stats,"max_logits_elements",logits)
        _observe(stats,"max_"+phase+"_logits_elements",logits)
        stats[phase+"_tiles"] = stats.get(phase+"_tiles",0)+1
        if not t.isfinite(logits).all().item():
            raise ValueError("Nonfinite tied-head projection.")
        return piece,logits

    class TiedCE(t.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, weight, labels, selected):
            # Running maximum and denominator, combined across ALL vocab rows.
            # Save only compact normalizers and frozen table, not logits.
            maxima = hidden.new_empty(len(hidden))
            denominators = hidden.new_empty(len(hidden))
            total = hidden.new_zeros(())
            for i in range(0,len(hidden),rows):
                h = hidden[i:i+rows]
                a = selected[i:i+rows]
                target = labels[i:i+rows]
                m = h.new_full((len(h),),-float("inf"))
                d = h.new_zeros(len(h))
                correct = h.new_zeros(len(h))
                for j in range(0,len(weight),vocab_tile):
                    piece,z = project(h,weight,j,"forward")
                    next_m = t.maximum(m,z.max(dim=1).values)
                    d = d*t.exp(m-next_m)+t.exp(z-next_m[:,None]).sum(dim=1)
                    m = next_m
                    found = a & (target>=j) & (target<j+len(piece))
                    correct[found] = z[found,target[found]-j]
                    del piece,z
                maxima[i:i+len(h)] = m
                denominators[i:i+len(h)] = d
                # Subtract selected target before adding log(sum), avoiding
                # cancellation from forming max+log(sum) at large magnitudes.
                total = total+((m[a]-correct[a])+d[a].log()).sum()
            loss = total/count
            if not t.isfinite(total).item() or not t.isfinite(loss).item():
                raise ValueError("Nonfinite tied-head loss.")
            ctx.save_for_backward(hidden,weight,labels,selected,maxima,denominators)
            return loss

        @staticmethod
        @t.autograd.function.once_differentiable
        def backward(ctx,upstream):
            hidden,weight,labels,selected,maxima,denominators = ctx.saved_tensors
            gradient = t.zeros_like(hidden)
            for i in range(0,len(hidden),rows):
                a = selected[i:i+rows]
                if not a.any().item():
                    continue  # Forward already checked every inactive row.
                h = hidden[i:i+rows][a]
                target = labels[i:i+rows][a]
                m = maxima[i:i+rows][a]
                d = denominators[i:i+rows][a]
                dx = t.zeros_like(h)
                for j in range(0,len(weight),vocab_tile):
                    piece,z = project(h,weight,j,"backward")
                    probabilities = t.exp(z-m[:,None])/d[:,None]
                    found = (target>=j)&(target<j+len(piece))
                    probabilities[found,target[found]-j] -= 1.
                    # Apply reduction and upstream before accumulating products.
                    dx.add_((probabilities*(upstream/count)) @ piece)
                    del piece,z,probabilities
                gradient[i:i+rows][a] = dx
            if not t.isfinite(gradient).all().item():
                raise ValueError("Nonfinite tied-head gradient.")
            return gradient,None,None,None

    return TiedCE.apply(x,w,y,active)


def _limits(vocab,width,positions,rank,rows,vocab_tile):
    if (any(type(n)!=int or n<=0 for n in (vocab,width,positions,rank,rows,vocab_tile))
            or vocab>248320 or width*vocab>64*248320
            or positions*vocab>128*248320 or rank>width
            or rows>positions or vocab_tile>vocab):
        raise ValueError("Exceeds bounded synthetic table experiment.")


def _prepare(folder,vocab,width):
    from axl.safeweights import write_shard
    from axl.cli import command, options
    t=load_torch()
    gen=t.Generator(device="cpu").manual_seed(701)
    table=(t.randn((vocab,width),generator=gen,dtype=t.float32)/math.sqrt(width)).bfloat16()
    shard=folder/"table.safetensors"
    write_shard(shard,{"embedding":(list(table.shape),"BF16",
                ctypes.string_at(table.data_ptr(),table.numel()*table.element_size()))})
    source=folder/"table.axl"
    source.write_text(f"""module proof.tied @v0_2
runtime cpu f32
model Tied {{
    params {{ embed:Tensor[{vocab},{width};f64] }}
    forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {{
        return embedding(tokens,p.embed) @ transpose(p.embed,[1,0])
    }}
}}
weights synthetic for Tied.forward {{
    source "table.safetensors" format safetensors
    map p.embed = "embedding"
}}
""")
    command(options(["import-weights",str(source),"--out",str(folder/"base.axlw")]))


def _worker(mode,packed,positions,rank,rows,vocab_tile,output):
    from axl.weight_store import read_store
    from axl.runtime import execution_precision, tensor
    from axl.dataset import AdamW, encode_tensor, restore_tensors
    from axl.ir import masked_cross_entropy
    t=load_torch()
    t.set_num_threads(1)
    leaf=read_store(packed)["parameters"]["p"]["embed"]
    if leaf["dtype"]!="BF16" or leaf["transpose"]:
        raise ValueError("Expected untransposed packed BF16 tied table.")
    with execution_precision("f32"):
        w=tensor(leaf,t) if mode=="reference" else leaf.eager(t,t.bfloat16)
    vocab,width=w.shape
    gen=t.Generator(device="cpu").manual_seed(73)
    ids=t.randint(vocab,(positions,),generator=gen)
    ids[1:2]=ids[:1]  # Repeated input position.
    labels=t.randint(vocab,(positions,),generator=gen)
    mask=t.ones_like(labels)
    mask[2::3]=0
    # Last row tile entirely inactive, without invalid gather IDs.
    if positions>rows:
        mask[-(positions%rows or rows):]=0
    labels[mask==0]=-100
    initial={"A":t.randn((width,rank),generator=gen)*.02,
             "B":t.randn((rank,width),generator=gen)*.02}

    def state():
        f={k:v.clone().requires_grad_() for k,v in initial.items()}
        return f,AdamW((.9,.999,1e-8,.01),f,list(f),t)

    def step(state,n,stats):
        f,opt=state
        saved=0
        def pack(v):
            nonlocal saved
            if v.dtype==t.float32 and v.numel()==vocab*width and tuple(v.shape) in ((vocab,width),(width,vocab)):
                saved=max(saved,v.untyped_storage().nbytes())
            return v
        x=(w.index_select(0,ids) if mode=="reference" else gather(w,ids,rows,t,stats))
        x=x.requires_grad_()
        with t.autograd.graph.saved_tensors_hooks(pack,lambda v:v):
            h=x+2*((x@f["A"])@f["B"])
            if mode=="reference":
                logits=h@w.T
                if not t.isfinite(logits).all().item():
                    raise ValueError("Nonfinite reference projection.")
                loss=masked_cross_entropy(logits[None],labels[None],mask[None])
                del logits
            else:
                loss=tied_loss(h,w,labels,mask,rows,vocab_tile,t,stats)
        grads=t.autograd.grad(loss,(x,*f.values()))
        with t.no_grad(),execution_precision("f32"):
            for k,g in zip(f,grads[1:],strict=True):
                opt.update(k,f[k],g,n,.005)
        result=dict(gather=x.detach(),loss=loss.detach(),input_gradient=grads[0],
                    **{k+"_gradient":g for k,g in zip(f,grads[1:],strict=True)},
                    **{k:v.detach().clone() for k,v in f.items()},
                    **{k+"."+name:v.detach().clone() for k,values in opt.moments.items()
                       for name,v in values.items()})
        if any(v.dtype!=t.float32 or not t.isfinite(v).all().item() for v in result.values()):
            raise ValueError("Nonfinite or non-FP32 experimental state.")
        return result,saved

    s=state()
    stats={}
    first,saved1=step(s,1,stats)
    ck=json.loads(json.dumps(dict(factors={k:encode_tensor(v) for k,v in s[0].items()},
                                  moments=s[1].snapshot())))
    second,saved2=step(s,2,stats)
    peak=_rss()
    resumed=state()
    with t.no_grad(),execution_precision("f32"):
        restore_tensors(ck["factors"],resumed[0],t)
        resumed[1].restore(ck["moments"],t)
    r,_=step(resumed,2,{})
    resume_exact=all(t.equal(second[k],r[k]) for k in second)
    frozen_exact=t.equal(w,leaf.eager(t,w.dtype))
    t.save(dict(first=first,second=second),output)
    print(json.dumps(dict(stats,base_dtype=str(w.dtype),base_tensor_bytes=w.numel()*w.element_size(),
                          active_tokens=int(mask.sum().item()),saved_fp32_table_bytes=max(saved1,saved2),
                          frozen_exact=frozen_exact,resume_exact=resume_exact,
                          process_peak_through_training_rss_bytes=peak,
                          loss_first=first["loss"].item(),loss_second=second["loss"].item())))


def compare_table(*,vocab=248320,width=64,positions=128,rank=4,rows=16,vocab_tile=1024):
    _limits(vocab,width,positions,rank,rows,vocab_tile)
    if not sys.platform.startswith("linux"):
        raise ValueError("Linux process RSS receipt required.")
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
        def run(args):
            r=subprocess.run([sys.executable,"-B",*args],cwd=ROOT,env=env,
                             capture_output=True,text=True,timeout=240)
            if r.returncode:
                raise ValueError(f"Qualification child failed: {r.stderr}")
            return r.stdout
        run(["-m","verification.tied_storage_gate","--prepare",str(folder),str(vocab),str(width)])
        source,shard,packed=(folder/n for n in ("table.axl","table.safetensors","base.axlw"))
        inputs={p:_digest(p) for p in (source,shard,packed)}
        result={}
        paths={}
        for mode in ("reference","bounded"):
            out=folder/(mode+".pt")
            result[mode]=json.loads(run(["-m","verification.tied_storage_gate","--worker",mode,
                str(packed),str(positions),str(rank),str(rows),str(vocab_tile),str(out)]))
            paths[mode]=out
        export=folder/"exported"
        run(["-m","axl","export-weights",str(source),"--model",str(packed),"--out",str(export)])
        export_exact=inputs[shard]==_digest(export/shard.name)
        unchanged=inputs=={p:_digest(p) for p in inputs}
        t=load_torch()
        states={k:t.load(v,weights_only=True) for k,v in paths.items()}
        groups={name:_compare(states["reference"][name],states["bounded"][name],t) for name in ("first","second")}
        b,ref=result["bounded"],result["reference"]
        expected_forward=2*math.ceil(positions/rows)*math.ceil(vocab/vocab_tile)
        passed=(all(v["passed"] for v in groups.values()) and export_exact and unchanged
                and all(v["frozen_exact"] and v["resume_exact"] for v in result.values())
                and b["active_tokens"]==ref["active_tokens"]
                and b["base_tensor_bytes"]==2*vocab*width and ref["base_tensor_bytes"]==4*vocab*width
                and b["max_cast_elements"]<=vocab_tile*width
                and all(b["max_"+phase+"_cast_elements"]<=vocab_tile*width
                        and b["max_"+phase+"_logits_elements"]<=rows*vocab_tile
                        for phase in ("forward","backward"))
                and b["max_gather_elements"]<=rows*width
                and b["max_logits_elements"]<=rows*vocab_tile
                and b["forward_tiles"]==expected_forward
                and 0<b["backward_tiles"]<=expected_forward
                and b["saved_fp32_table_bytes"]==0 and ref["saved_fp32_table_bytes"]==4*vocab*width)
        return dict(passed=passed,shape=[vocab,width],source_dtype="BF16",positions=positions,
                    rank=rank,token_tile=rows,vocabulary_tile=vocab_tile,packed_sha256=inputs[packed],
                    packed_export_bytes_exact=export_exact,base_file_unchanged=unchanged,
                    comparison=groups,**result,runtime_enabled=False,full_model_verified=False,
                    gpu_verified=False,device_fit_verified=False)


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--prepare":
        folder,v,w=sys.argv[2:]
        _prepare(Path(folder),int(v),int(w))
        return
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        mode,path,p,r,n,v,out=sys.argv[2:]
        _worker(mode,Path(path),int(p),int(r),int(n),int(v),Path(out))
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    report=dict(scope="Verification-only synthetic CPU tied embedding/head; no actual pretrained weights",
                python=sys.version.split()[0],torch=load_torch().__version__,
                actual_qwen_shape_only=dict(shape=[248320,2560],bf16_table_bytes=248320*2560*2,
                    fp32_table_bytes=248320*2560*4,tile256_fp32_cast_bytes=256*2560*4,
                    token16_vocab256_fp32_logits_bytes=16*256*4),
                experiment=compare_table())
    data=json.dumps(report,indent=2,sort_keys=True)+"\n"
    if args.out:
        args.out.write_text(data)
    else:
        print(data,end="")
    if not report["experiment"]["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
