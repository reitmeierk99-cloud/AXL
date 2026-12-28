"""Verification-only, fail-closed CPU LoRA projection experiment.

Not an alternative AXL runtime, checkpoint format, or implementation of CUDA.
The existing eager dense adapter remains the reference and production path.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import shutil
import tempfile

from axl.compiler import Reader
from axl.ir import Fault, OPS, Record, parameter_axes
from axl.runtime import execution_precision, load_torch

ATOL = 2e-6
RTOL = 2e-5


def projection_sites(program, entry, targets):
    """Return exact call-site paths for declared weight leaves used only as RHS.

    Track relative record leaf paths across projections and calls, including
    compiler-expanded stacks. Reject return/transpose/other uses, not merely
    the first observed matmul. This is a static declaration check, not a
    runtime alias or cache proof.
    """
    from axl.recipe import parameter_types
    declared = parameter_types(program[entry])
    sites = {}
    seen = set()

    def reject(reason, **details):
        raise Fault("E-FACTOR-GATE", reason, "check", **details)

    for name, shape in targets.items():
        if name not in declared or tuple(declared[name]) != tuple(shape) or len(shape) != 2:
            reject("Target is not a declared matrix leaf.", target=name)

    def visit(name, incoming, path, ancestors):
        if name in ancestors:
            reject("Recursive call is not supported.", function=name)
        fn = program[name]
        slots = list(incoming)
        for ins in fn.code:
            slot = len(slots)
            values = [slots[i] for i in ins.operands]
            result = {}
            if ins.op.startswith("field:"):
                field = ins.op[6:]
                result = {relative[1:]: target for relative, target in values[0].items()
                          if relative and relative[0] == field}
                if () in values[0]:
                    reject("Matrix used as a record.", function=name, slot=slot)
            elif ins.op in program:
                if any(values):
                    visit(ins.op, values, path+(slot,), (*ancestors,name))
            elif any(values):
                if (ins.op != "matmul" or len(values) != 2 or values[0]
                        or set(values[1]) != {()}):
                    reject("Target has a non-projection use.", function=name,
                           slot=slot, operation=ins.op)
                target = values[1][()]
                sites[path+(slot,)] = target
                seen.add(target)
            slots.append(result)
        if slots[fn.output]:
            reject("Target escapes from function.", function=name)

    root = []
    for name in program[entry].params:
        root.append({tuple(target.split(".")[1:]):target for target in targets
                     if target.split(".")[0] == name})
    visit(entry,root,(),())
    if seen != set(targets):
        reject("Some target leaves have no proven projection use.", missing=sorted(set(targets)-seen))
    return sites


def factorized_project(x,w,a,b,scale):
    return (x @ w) + scale * ((x @ a) @ b)


def _evaluate(program, name, args, sites, factors, scale, torch, path=()):
    """Small independent eager evaluator: only ordinary registry ops/calls.

    No runtime cache, compact lowering, incremental decoding, or arbitrary
    test instructions. Use only checked experimental fixture graphs.
    """
    fn = program[name]
    slots = list(args)
    for ins in fn.code:
        here = path+(len(slots),)
        values = [slots[i] for i in ins.operands]
        if here in sites:
            target = sites[here]
            if ins.op != "matmul":
                raise ValueError("Projection proof no longer matches graph")
            result = factorized_project(*values,factors[target+".A"],factors[target+".B"],scale)
        elif ins.op.startswith("field:"):
            result = values[0][ins.op[6:]]
        elif ins.op in program:
            result = _evaluate(program,ins.op,values,sites,factors,scale,torch,here)
        elif ins.op in OPS:
            op = OPS[ins.op]
            if op.layout:
                layout = ins.detail
                if ins.op == "reshape":
                    dims = parameter_axes(fn.params.values(),args)
                    layout = tuple(dims.get(n,n) for n in layout)
                result = op.eager(*values,layout)
            else:
                result = op.eager(*values)
        else:
            raise ValueError(f"Unsupported verification evaluator op: {ins.op}")
        if not isinstance(ins.result,Record) and not torch.isfinite(result).all().item():
            raise ValueError("Nonfinite experimental result")
        slots.append(result)
    return slots[fn.output]


def memory_estimate(source,batch,positions,budget_bytes=16*2**30):
    """Shape-only accounting for the pinned Qwen text graph, not a peak."""
    from axl.recipe import parameter_types
    if any(type(v) != int or v <= 0 for v in (batch,positions,budget_bytes)):
        raise ValueError("Positive integer batch, positions and bytes required")
    reader = Reader(source.read_text(),source)
    program = reader.compile()
    plan = reader.adapters["attention_delta"]
    storage = plan.storage(reader.precision,parameter_types(program[plan.entry]))
    vocab = int(program[plan.entry].result[-1])
    logits = batch*positions*vocab*storage["bytes_per_element"]
    left = budget_bytes-storage["base_weight_bytes"]-storage["factor_weight_bytes"]
    return dict(batch=batch,positions=positions,vocab=vocab,budget_bytes=budget_bytes,
                base_weight_bytes=storage["base_weight_bytes"],
                factor_weight_bytes=storage["factor_weight_bytes"],
                dense_effective_weight_bytes=storage["dense_effective_weight_bytes"],
                full_logit_bytes=logits,base_and_factor_remaining_bytes=left,
                remaining_after_logits_bytes=left-logits,
                dense_remaining_after_logits_bytes=left-logits-storage["dense_effective_weight_bytes"],
                peak_memory_verified=False,device_fit_verified=False)


def _compare(ref,candidate,torch,exact=False):
    if set(ref) != set(candidate):
        raise ValueError("Comparison keys differ")
    count = violations = 0
    maximum = 0.
    for key in ref:
        a,b = ref[key].detach(),candidate[key].detach()
        if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Incompatible or nonfinite comparison tensor")
        delta = (a-b).abs()
        count += a.numel()
        maximum = max(maximum,delta.max().item())
        bound = 0. if exact else ATOL + RTOL*a.abs()
        violations += (delta > bound).sum().item()
    return dict(count=count,max_abs=maximum,violations=violations,passed=violations==0)


def _flatten(tree,prefix=""):
    result = {}
    for key,value in tree.items():
        path = prefix+key
        if isinstance(value,dict):
            result.update(_flatten(value,path+"."))
        else:
            result[path] = value
    return result


def tiny_receipt(example_root):
    from axl.cli import command, options, environment
    from axl.dataset import AdamW, bind_model_payload, load, encode_tensor, restore_tensors
    from axl.runtime import execute
    from axl.ir import masked_cross_entropy
    with tempfile.TemporaryDirectory() as folder, execution_precision("f32"):
        root = Path(folder)
        for file in (example_root/"tiny").iterdir():
            if file.is_file():
                shutil.copyfile(file,root/file.name)
        source = root/"text.axl"
        shutil.copyfile(example_root/"text.axl",source)
        reader = Reader(source.read_text(),source)
        program = reader.compile()
        adapter = reader.adapters["attention_delta"]
        fn = program[adapter.entry]
        # Separate proofs for forward and loss; full loss is still computed
        # with the same AXL masked CE operator on full logits.
        sites = projection_sites(program,fn.name,adapter.shapes)
        loss_sites = projection_sites(program,"adaptation_loss",adapter.shapes)
        torch,env = environment()
        packed = root/"base.axlw"
        command(options(["import-weights",str(source),"--out",str(packed)]))
        base = load(packed,"axl-model-2")
        data = json.loads((example_root/"lora-fixture/train.json").read_text())["inputs"]
        args,_,_ = bind_model_payload(base,{"tokens":data["tokens"]},reader,fn,torch,env)
        targets = torch.tensor(data["targets"],dtype=torch.int64)
        # Explicit mixed mask to exercise the real masked reduction.
        mask = torch.tensor([[1,1,0,1,1,1],[1,0,1,1,0,1]],dtype=torch.int64)
        frozen = _flatten({"p":args[0]})
        before = {name:t.detach().clone() for name,t in frozen.items()}
        start = adapter.initialize(13,torch)
        generator = torch.Generator().manual_seed(27)
        # Both A and B nonzero to test both gradient paths immediately.
        start = {name:(value if name.endswith(".A") else
                       torch.randn(value.shape,generator=generator)*.01)
                 for name,value in start.items()}
        def make_state():
            factors = {k:v.clone().requires_grad_() for k,v in start.items()}
            optim = AdamW((.9,.999,1e-8,.01),factors,list(factors),torch)
            return factors,optim
        def step(state,n,factorized):
            factors,optim = state
            if factorized:
                logits = _evaluate(program,fn.name,args,sites,factors,adapter.alpha/adapter.rank,torch)
            else:
                logits = execute(program,fn,adapter.apply(fn,args,factors),torch,reader)
            loss = masked_cross_entropy(logits,targets,mask)
            gradients = torch.autograd.grad(loss,list(factors.values()))
            grads = dict(zip(factors,gradients,strict=True))
            with torch.no_grad():
                for name,grad in grads.items():
                    optim.update(name,factors[name],grad,n,.005)
            return dict(logits={"logits":logits.detach()},loss={"loss":loss.detach()},
                        factor_gradients={k:v.detach().clone() for k,v in grads.items()},
                        factors={k:v.detach().clone() for k,v in factors.items()},
                        moments=_flatten(optim.moments))
        dense,factor = make_state(),make_state()
        steps = []
        for n in (1,2):
            d,f = step(dense,n,False),step(factor,n,True)
            groups = {key:_compare(d[key],f[key],torch) for key in d}
            steps.append(dict(step=n,groups=groups,dense_loss=d["loss"]["loss"].item(),
                              factorized_loss=f["loss"]["loss"].item()))
            if n==1:
                saved = json.loads(json.dumps(dict(factors={k:encode_tensor(v) for k,v in factor[0].items()},
                                                  moments=factor[1].snapshot())))
                resumed = make_state()
                with torch.no_grad():
                    restore_tensors(saved["factors"],resumed[0],torch)
                    resumed[1].restore(saved["moments"],torch)
        re = step(resumed,2,True)
        resume_groups = {key:_compare(f[key],re[key],torch,exact=True) for key in f}
        frozen_exact = _compare(before,frozen,torch,exact=True)["passed"]
        return dict(passed=all(g["passed"] for row in steps for g in row["groups"].values()) and
                    all(g["passed"] for g in resume_groups.values()) and frozen_exact,
                    runtime_enabled=False,gpu_verified=False,fixture="32-layer reduced-width synthetic CPU",
                    sites=[dict(call_slots=list(path),target=name) for path,name in sorted(sites.items())],
                    loss_sites=[dict(call_slots=list(path),target=name) for path,name in sorted(loss_sites.items())],
                    steps=steps,mask_active_tokens=mask.sum().item(),
                    factorized_resume_exact=all(g["passed"] for g in resume_groups.values()),
                    frozen_base_exact=frozen_exact,atol=ATOL,rtol=RTOL)


def _rss():
    """Linux process high-water RSS in bytes; unavailable on other platforms."""
    if not sys.platform.startswith("linux"):
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def _bound_projection(width,cols,positions,rank):
    if (any(type(n)!=int or n<=0 for n in (width,cols,positions,rank))
            or rank>min(width,cols) or width*cols>2560*8192
            or positions*max(width,cols)>128*8192):
        raise ValueError("Projection exceeds bounded experiment shapes")


def _projection_worker(mode,width,cols,positions,rank,output):
    _bound_projection(width,cols,positions,rank)
    torch = load_torch()
    torch.set_num_threads(1)
    seed = torch.Generator().manual_seed(71)
    phase = {}
    start = time.perf_counter()
    x = (torch.randn((1,positions,width),generator=seed)*.1).requires_grad_()
    w = torch.randn((width,cols),generator=seed)/math.sqrt(width)
    a = (torch.randn((width,rank),generator=seed)*.02).requires_grad_()
    b = (torch.randn((rank,cols),generator=seed)*.02).requires_grad_()
    phase["load"] = dict(seconds=time.perf_counter()-start, process_peak_rss_bytes=_rss())
    start = time.perf_counter()
    y = x @ (w + 2*(a@b)) if mode == "dense" else factorized_project(x,w,a,b,2.)
    loss = y.square().mean()
    phase["forward_loss"] = dict(seconds=time.perf_counter()-start,process_peak_rss_bytes=_rss())
    start = time.perf_counter()
    gx,ga,gb = torch.autograd.grad(loss,(x,a,b))
    phase["backward"] = dict(seconds=time.perf_counter()-start,process_peak_rss_bytes=_rss())
    torch.save(dict(output={"y":y.detach()},loss={"loss":loss.detach()},
                    input_gradient={"x":gx},factor_gradients={"A":ga,"B":gb}),output)
    print(json.dumps(dict(phases=phase,mode=mode,cpu_threads=1)))


def compare_projection(width,cols,positions,rank):
    """Fresh CPU processes for each route; compare every output/gradient."""
    _bound_projection(width,cols,positions,rank)
    torch = load_torch()
    with tempfile.TemporaryDirectory() as folder:
        results, reports = {}, {}
        for route in ("dense","factorized"):
            out = Path(folder)/(route+".pt")
            child = subprocess.run([sys.executable,"-B","-m","verification.factorized_lora_gate",
                        "--projection-worker",route,*map(str,(width,cols,positions,rank)),str(out)],
                        text=True,capture_output=True,check=True,timeout=90)
            reports[route]=json.loads(child.stdout)
            results[route]=torch.load(out,weights_only=True,map_location="cpu")
        groups={key:_compare(results["dense"][key],results["factorized"][key],torch)
                for key in results["dense"]}
    return dict(passed=all(group["passed"] for group in groups.values()),groups=groups,
                shape=dict(width=width,output=cols,positions=positions,rank=rank),
                measurement="single fresh CPU process per route; peak cumulative Linux RSS, not tensor or CUDA peak",
                reports=reports,gpu_verified=False,atol=ATOL,rtol=RTOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples",type=Path,default=Path("examples/qwen35-text"))
    parser.add_argument("--projection",action="store_true")
    parser.add_argument("--projection-worker",nargs=6,metavar=("MODE","WIDTH","COLS","POSITIONS","RANK","OUT"))
    options = parser.parse_args()
    if options.projection_worker:
        mode,w,c,n,r,out=options.projection_worker
        if mode not in ("dense","factorized"):
            parser.error("Select dense or factorized")
        _projection_worker(mode,*map(int,(w,c,n,r)),out)
        return 0
    if options.projection:
        receipt=compare_projection(2560,8192,128,4)
        print(json.dumps(receipt,indent=2,sort_keys=True))
        return 0 if receipt["passed"] else 1
    receipt=tiny_receipt(options.examples)
    receipt["memory_estimates"]=[memory_estimate(options.examples/"text.axl",1,n) for n in (128,256,512,1024)]
    print(json.dumps(receipt,indent=2,sort_keys=True))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
