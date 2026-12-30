"""Experimental BF16 frozen storage, FP32 math, CPU only.

No production backend or AXL syntax. The packed source is synthetic. Cast only
one column tile of the frozen projection at a time, and repeat those casts in
first-order backward instead of retaining the expanded matrix for autograd.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from axl.runtime import load_torch
from verification.factorized_lora_gate import _compare, _rss

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/qwen35-text/text.axl"


def storage_estimate(source=EXAMPLE):
    from axl.compiler import Reader
    from axl.recipe import parameter_types
    source = Path(source)
    reader = Reader(source.read_text(), source)
    program = reader.compile()
    adapter = reader.adapters["attention_delta"]
    types = parameter_types(program[adapter.entry])
    counts = {name:math.prod(shape) for name,shape in types.items()}
    largest = max(counts,key=counts.get)
    base = sum(counts.values())
    factor_bytes = 4*sum(math.prod(shape) for shape in adapter.factor_shapes().values())
    return dict(base_elements=base, fp32_eager_base_bytes=4*base,
                hypothetical_all_bf16_base_bytes=2*base,
                fp32_factors_gradients_moments_bytes=4*factor_bytes,
                largest_leaf=dict(name=largest, shape=list(types[largest]),
                                  elements=counts[largest], fp32_bytes=4*counts[largest]),
                fp32_eager_remaining_of_16gib=16*2**30-4*base-4*factor_bytes,
                hypothetical_bf16_remaining_of_16gib=16*2**30-2*base-4*factor_bytes,
                actual_shard_dtypes_verified=False, device_fit_verified=False,
                scope="Shape arithmetic only, excludes activation, tile, allocator and device overhead. Not the actual shard dtype inventory.")


def frozen_projection(x, w, tile, torch, stats=None):
    """First-order only; frozen CPU BF16 matrix and FP32 input/output/gradient."""
    from torch.autograd.function import once_differentiable
    if (x.dtype != torch.float32 or w.dtype != torch.bfloat16 or w.requires_grad
            or x.device.type != "cpu" or w.device.type != "cpu"
            or x.ndim < 2 or w.ndim != 2 or x.shape[-1] != w.shape[0]
            or not x.numel() or not w.numel()
            or type(tile) is not int or not 1 <= tile <= w.shape[1]
            or not torch.isfinite(x).all().item()):
        raise ValueError("Invalid frozen BF16 projection operands or tile.")
    if stats is None:
        stats = {}

    def cast(weight, first, phase):
        piece = weight[:,first:first+tile].to(torch.float32)
        if not torch.isfinite(piece).all().item():
            raise ValueError("Nonfinite frozen projection weight.")
        stats["max_cast_elements"] = max(stats.get("max_cast_elements",0),piece.numel())
        key = "tiles_"+phase
        stats[key] = stats.get(key,0)+1
        return piece

    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, weight):
            ctx.save_for_backward(weight)
            out = torch.empty((*value.shape[:-1],weight.shape[1]),dtype=torch.float32)
            for first in range(0,weight.shape[1],tile):
                piece = cast(weight,first,"forward")
                out[...,first:first+tile] = value @ piece
                del piece
            if not torch.isfinite(out).all().item():
                raise ValueError("Nonfinite projection output.")
            return out

        @staticmethod
        @once_differentiable
        def backward(ctx, dy):
            weight, = ctx.saved_tensors
            if not torch.isfinite(dy).all().item():
                raise ValueError("Nonfinite projection gradient.")
            dx = torch.zeros((*dy.shape[:-1],weight.shape[0]),dtype=torch.float32)
            for first in range(0,weight.shape[1],tile):
                piece = cast(weight,first,"backward")
                dx.add_(dy[...,first:first+tile] @ piece.T)
                del piece
            if not torch.isfinite(dx).all().item():
                raise ValueError("Nonfinite input gradient.")
            return dx,None
    return Projection.apply(x,w)


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _limits(width,cols,positions,rank,tile,transpose):
    if (any(type(n)!=int or n<=0 for n in (width,cols,positions,rank,tile))
            or width*cols > 2560*8192 or positions*max(width,cols)>128*8192
            or rank>min(width,cols) or tile>cols or type(transpose) is not bool):
        raise ValueError("Exceeds bounded synthetic projection experiment.")


def _prepare(folder,width,cols,transpose,torch):
    from axl.safeweights import write_shard
    from axl.cli import command,options
    gen = torch.Generator(device="cpu").manual_seed(701)
    original = torch.randn((width,cols),generator=gen,dtype=torch.float32)/math.sqrt(width)
    stored = original.to(torch.bfloat16)
    # Quantization error is distinct from execution error on identical bytes.
    diff = original-stored.float()
    rounding = dict(max_abs=diff.abs().max().item(),
                    relative_rms=(diff.square().mean()/original.square().mean()).sqrt().item())
    raw = (stored.T if transpose else stored).contiguous()
    shard = folder/"projection.safetensors"
    write_shard(shard,{"matrix":(list(raw.shape),"BF16",
                ctypes.string_at(raw.data_ptr(),raw.numel()*raw.element_size()))})
    source = folder/"projection.axl"
    source.write_text(f"""module proof.frozen @v0_2
runtime cpu f32
model Projection {{
    params {{ w:Tensor[{width},{cols};f64] }}
    forward(p:Self.params) {{ return p.w }}
}}
weights synthetic for Projection.forward {{
    source "projection.safetensors" format safetensors
    map p.w = "matrix" {'transpose' if transpose else ''}
}}
""")
    packed = folder/"base.axlw"
    command(options(["import-weights",str(source),"--out",str(packed)]))
    return source,shard,packed,rounding


def _worker(mode,packed,positions,rank,tile,output):
    from axl.weight_store import read_store
    from axl.runtime import execution_precision, tensor
    from axl.dataset import AdamW, encode_tensor, restore_tensors
    torch = load_torch()
    torch.set_num_threads(1)
    model = read_store(packed)
    leaf = model["parameters"]["p"]["w"]
    if leaf["dtype"]!="BF16":
        raise ValueError("Packed input differs from declared BF16 storage.")
    # Reference is the existing eager AXL F32 load. Candidate retains BF16.
    with execution_precision("f32"):
        w = tensor(leaf,torch) if mode=="reference" else leaf.eager(torch,torch.bfloat16)
    width,cols = w.shape
    gen = torch.Generator(device="cpu").manual_seed(73)
    x0 = torch.randn((positions,width),generator=gen,dtype=torch.float32)*.1
    initial = {"A":torch.randn((width,rank),generator=gen)*.02,
               "B":torch.randn((rank,cols),generator=gen)*.02}
    def state():
        factors = {name:val.clone().requires_grad_() for name,val in initial.items()}
        return factors,AdamW((.9,.999,1e-8,.01),factors,list(factors),torch)
    def step(state,n,stats):
        f,opt = state
        x = x0.clone().requires_grad_()
        saved_weight_bytes = 0
        def pack(t):
            nonlocal saved_weight_bytes
            if t.dtype==torch.float32 and t.numel() == width*cols and tuple(t.shape) in ((width,cols),(cols,width)):
                saved_weight_bytes = max(saved_weight_bytes,t.untyped_storage().nbytes())
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            base = x@w if mode=="reference" else frozen_projection(x,w,tile,torch,stats)
            y = base+2*((x@f["A"])@f["B"])
            loss = y.square().mean()
        grads = torch.autograd.grad(loss,(x,*f.values()))
        with torch.no_grad(), execution_precision("f32"):
            for name,g in zip(f,grads[1:],strict=True):
                opt.update(name,f[name],g,n,.005)
        receipt = dict(output=y.detach(),loss=loss.detach(),input_gradient=grads[0],
                       **{name+"_gradient":g for name,g in zip(f,grads[1:],strict=True)},
                       **{name:v.detach().clone() for name,v in f.items()},
                       **{key+"."+name:v.detach().clone() for key,values in opt.moments.items()
                          for name,v in values.items()})
        if any(v.dtype!=torch.float32 or not torch.isfinite(v).all().item() for v in receipt.values()):
            raise ValueError("Nonfinite or non-FP32 training state.")
        return receipt,saved_weight_bytes
    s=state()
    stats={}
    first,saved1=step(s,1,stats)
    # Serialization and restore of the actual FP32 factor and optimizer state.
    ck=json.loads(json.dumps(dict(factors={k:encode_tensor(v) for k,v in s[0].items()},
                                  moments=s[1].snapshot())))
    second,saved2=step(s,2,stats)
    peak=_rss()
    resumed=state()
    with torch.no_grad(), execution_precision("f32"):
        restore_tensors(ck["factors"],resumed[0],torch)
        resumed[1].restore(ck["moments"],torch)
    r,_=step(resumed,2,{})
    resume_exact=all(torch.equal(second[k],r[k]) for k in second)
    # Verify candidate's BF16 weights have not changed, without keeping a
    # second copy of the full base through the measured training steps.
    again=leaf.eager(torch,w.dtype)
    frozen_exact=torch.equal(w,again)
    torch.save(dict(first=first,second=second),output)
    print(json.dumps(dict(stats,packed_source_dtype=leaf["dtype"],packed_transpose=leaf["transpose"],
                          base_dtype=str(w.dtype), base_tensor_bytes=w.numel()*w.element_size(),
                          saved_fp32_base_bytes=max(saved1,saved2),
                          resume_exact=resume_exact,frozen_exact=frozen_exact,
                          process_peak_through_training_rss_bytes=peak,
                          loss_first=first["loss"].item(),loss_second=second["loss"].item())))


def compare_projection(*,width=2560,cols=8192,positions=128,rank=4,tile=256,transpose=True):
    _limits(width,cols,positions,rank,tile,transpose)
    if not sys.platform.startswith("linux"):
        raise ValueError("Linux process RSS receipt required.")
    # Create large synthetic tensors only in a separate process, not in
    # the parent's address space: inherited high-water marks can mask
    # differences between subsequently executed workers.
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
        prepared=subprocess.run([sys.executable,"-B","-m","verification.frozen_storage_gate",
                                 "--prepare",str(folder),str(width),str(cols),str(int(transpose))],
                                cwd=ROOT,env=env,capture_output=True,text=True,timeout=240)
        if prepared.returncode:
            raise ValueError(f"Fixture preparation failed: {prepared.stderr}")
        rounding=json.loads(prepared.stdout)
        source,shard,packed=(folder/name for name in ("projection.axl","projection.safetensors","base.axlw"))
        inputs={p:_digest(p) for p in (source,shard,packed)}
        results={}
        paths={}
        for mode in ("reference","bounded"):
            out=folder/(mode+".pt")
            run=subprocess.run([sys.executable,"-B","-m","verification.frozen_storage_gate",
                                "--worker",mode,str(packed),str(positions),str(rank),str(tile),str(out)],
                cwd=ROOT,env=env,
                capture_output=True,text=True,timeout=240)
            if run.returncode:
                raise ValueError(f"{mode} worker failed: {run.stderr}")
            results[mode]=json.loads(run.stdout)
            paths[mode]=out
        export=folder/"exported"
        exported=subprocess.run([sys.executable,"-B","-m","axl","export-weights",str(source),
                                 "--model",str(packed),"--out",str(export)],cwd=ROOT,env=env,
                                capture_output=True,text=True,timeout=240)
        if exported.returncode:
            raise ValueError(f"Packed export failed: {exported.stderr}")
        export_exact=inputs[shard]==_digest(export/shard.name)
        torch=load_torch()
        states={mode:torch.load(out,weights_only=True) for mode,out in paths.items()}
        groups={name:_compare(states["reference"][name],states["bounded"][name],torch)
                for name in ("first","second")}
        unchanged=inputs=={p:_digest(p) for p in inputs}
        b=results["bounded"]
        ref=results["reference"]
        tiles=2*math.ceil(cols/tile)
        passed=(all(g["passed"] for g in groups.values()) and unchanged
                and export_exact
                and all(i["resume_exact"] and i["frozen_exact"] and i["packed_source_dtype"]=="BF16"
                        and i["packed_transpose"]==transpose for i in results.values())
                and b["base_tensor_bytes"]==2*width*cols and ref["base_tensor_bytes"]==4*width*cols
                and b["max_cast_elements"]<=width*tile and b["tiles_forward"]==b["tiles_backward"]==tiles
                and b["saved_fp32_base_bytes"]==0 and ref["saved_fp32_base_bytes"]==4*width*cols)
        return dict(passed=passed,source_dtype="BF16",packed_payload_bytes=2*width*cols,
                    packed_sha256=inputs[packed],base_file_unchanged=unchanged,
                    packed_export_bytes_exact=export_exact,
                    shape=[width,cols],positions=positions,rank=rank,tile_cols=tile,
                    transpose=transpose,source_rounding=rounding,comparison=groups,**results,
                    full_model_verified=False,gpu_verified=False,device_fit_verified=False,
                    runtime_enabled=False)


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--prepare":
        folder,w,c,tr=sys.argv[2:]
        *_,rounding=_prepare(Path(folder),int(w),int(c),bool(int(tr)),load_torch())
        print(json.dumps(rounding))
        return
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        mode,path,n,r,t,out=sys.argv[2:]
        _worker(mode,Path(path),int(n),int(r),int(t),Path(out))
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    estimate=storage_estimate()
    projection=compare_projection()
    report=dict(scope="Verification-only CPU projection, not real Qwen training",
                python=sys.version.split()[0],torch=load_torch().__version__,
                estimate=estimate,projection=projection)
    result=json.dumps(report,indent=2,sort_keys=True)+"\n"
    if args.out:
        args.out.write_text(result)
    else:
        print(result,end="")
    if not report["projection"]["passed"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()
