"""Weight traffic and accuracy in the three feed-forward projections, CPU batch one."""
import argparse
from contextlib import contextmanager
import gc
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

from decode_costs import ROOT, bind_model_payload, local_profile, wide_profile
from projection_backend import projection_session
from weight_formats import Matrix, block
from axl import runtime


MODES = ("ordinary","fp32","bf16","int8","dynamic")


@contextmanager
def trial_backend(bank,mode):
    ordinary = runtime.execute
    def execute(program,fn,args,torch,reader,**kw):
        cache = kw.get("cache")
        checks = kw.get("finite_checks")
        plan = getattr(cache,"gate_plans",{}).get(fn.name)
        if (mode!="ordinary" and plan and cache.position and checks is not None and kw.get("trace") is None
                and not kw.get("last_only") and args[plan.source_slot].shape[:2]==(1,1)):
            matrices = bank[kw["call_path"]]
            return block(args[plan.source_slot],matrices,lambda i,v:checks.add(v,fn.name,fn.code[i]))
        return ordinary(program,fn,args,torch,reader,**kw)
    with patch.object(runtime,"execute",execute):
        yield


def tiny(torch,reader,program,entry,saved,prompt,spec,env):
    fn = program[entry]
    args,_,_ = bind_model_payload(saved,{"tokens":[prompt]},reader,fn,torch,env)
    return compare(torch,reader,program,fn,args,prompt,spec,upstream=True)


def compare(torch,reader,program,fn,args,prompt,spec,upstream=False):
    ids = torch.tensor([prompt])
    def session():
        return projection_session(program,fn,args,torch,reader,"separate")
    probe = session()
    probe.push(ids,last_only=True)
    sources = {}
    original = runtime.execute
    def discover(program,fn,args,torch,reader,**kw):
        plan = probe.cache.gate_plans.get(fn.name)
        if plan:
            path = kw["call_path"]
            c = probe.cache.constants[path]
            sources[path] = tuple(c[i] for i in (plan.gate_slot,plan.up_slot,plan.down_slot))
        return original(program,fn,args,torch,reader,**kw)
    with patch.object(runtime,"execute",discover):
        probe.push(ids[:,:1],last_only=True)
    del probe
    assert len(sources)==32
    banks,bytes_by_mode,setup = {"ordinary":{}},{},{}
    bytes_by_mode["ordinary"] = sum(w.nbytes for group in sources.values() for w in group)
    for mode in MODES[1:]:
        start = perf_counter()
        bank = banks[mode] = {}
        for path,weights in sources.items():
            matrices = []
            for w in weights:
                m = Matrix(torch,*w.shape,mode)
                m.put(0,w.T)
                m.finish()
                matrices.append(m)
            bank[path] = matrices
        setup[mode] = 1000*(perf_counter()-start)
        bytes_by_mode[mode] = sum(m.nbytes for g in bank.values() for m in g)

    def generate(mode,n,forced=None):
        model = session()
        chunk,rows,times = ids,[],[]
        with trial_backend(banks[mode],mode):
            for i in range(n):
                start = perf_counter()
                out = model.push(chunk,last_only=True)[:,-1]
                chunk = out.argmax(-1,keepdim=True)
                times.append(1000*(perf_counter()-start))
                if forced is not None:
                    chunk = forced[i:i+1].reshape(1,1)
                rows.append(out)
        return torch.cat(rows),[times[0],sum(times[1:])/(n-1),sum(times)]

    timings = {m:[] for m in MODES}
    free = {}
    for m in MODES:
        generate(m,3)
    for round_no in range(2*len(MODES)):
        order = MODES if round_no<len(MODES) else tuple(reversed(MODES))
        shift = round_no%len(MODES)
        for mode in order[shift:]+order[:shift]:
            free[mode],elapsed = generate(mode,spec["tokens"])
            timings[mode].append(elapsed)

    # Vary the input after prefill so repeated greedy IDs cannot hide numerical drift.
    forced = torch.tensor([(11*i+7)%43 for i in range(spec["tokens"])])
    gold,_ = generate("ordinary",len(forced),forced)
    logp = gold[1:].double().log_softmax(-1)
    accuracy = {}
    for m in MODES:
        actual,_ = generate(m,len(forced),forced)
        logits = actual[1:]
        err = logits-gold[1:]
        approx = logits.double().log_softmax(-1)
        accuracy[m] = dict(finite=bool(actual.isfinite().all()),teacher_positions=len(logits),
            teacher_top1=int((logits.argmax(-1)==gold[1:].argmax(-1)).sum()),
            free_greedy_matches=int((free[m].argmax(-1)==free["ordinary"].argmax(-1)).sum()),
            max_logit_error=float(err.abs().max()),rmse=float(err.square().mean().sqrt()),
            mean_kl_nats=max(0.,float((logp.exp()*(logp-approx)).sum(-1).mean())))
        assert accuracy[m]["finite"]
    result = dict(prompt_tokens=len(prompt),generated=spec["tokens"],ff_sites=len(sources),logical_ff_bytes=bytes_by_mode,
                quantized_engine=torch.backends.quantized.engine,
                setup_ms=setup,trials_ms=timings,accuracy=accuracy,
                median_ms={m:dict(zip(("first","later","total"),map(median,zip(*r)))) for m,r in timings.items()})
    if upstream:
        from axl.safeweights import Catalog
        fixture = ROOT/"examples/qwen35-text/tiny"
        probe_ids = torch.tensor(json.loads((fixture/"probes.json").read_bytes())["chunk_boundary"])
        ref,_ = Catalog(fixture/"upstream.safetensors",False).load("chunk_boundary.logits",torch)
        prefix = len(prompt)
        expected = ref[:,prefix:]
        comparisons = {}
        for mode in MODES:
            s = session()
            outs = []
            with trial_backend(banks[mode],mode):
                s.push(probe_ids[:,:prefix])
                for i in range(prefix,probe_ids.shape[1]):
                    outs.append(s.push(probe_ids[:,i:i+1],last_only=True))
            observed = torch.cat(outs,1)
            assert observed.shape==expected.shape and observed.isfinite().all()
            comparisons[mode] = dict(positions=expected.shape[1],
                matching_top1=int((observed.argmax(-1)==expected.argmax(-1)).sum()),
                max_logit_error=float((observed-expected).abs().max()))
        result["stored_transformers"] = comparisons
    return result


def operator(shape=None):
    torch = runtime.load_torch()
    torch.set_num_threads(1)
    cfg = json.loads((ROOT/"examples/qwen35-text/config.json").read_bytes())["text_config"]
    w,h = shape or (cfg["hidden_size"],cfg["intermediate_size"])
    timings = {m:[] for m in MODES}
    sizes,errors = {},{}
    with torch.inference_mode():
        x = torch.randn(1,1,w,generator=torch.Generator().manual_seed(717))
        gold = None
        for i in range(2*len(MODES)):
            order = MODES if i<len(MODES) else tuple(reversed(MODES))
            shift = i%len(MODES)
            for mode in order[shift:]+order[:shift]:
                gen = torch.Generator().manual_seed(3504)
                matrices = []
                for n,k in ((w,h),(w,h),(h,w)):
                    m = Matrix(torch,n,k,mode)
                    for j in range(0,k,32):
                        m.put(j,torch.randn(min(32,k-j),n,generator=gen).mul_(0.02))
                    m.finish()
                    matrices.append(m)
                sizes[mode] = sum(v.nbytes for v in matrices)
                out = block(x,matrices)
                if gold is None:
                    gold = out.clone()
                assert out.isfinite().all()
                errors[mode] = dict(max_abs=float((out-gold).abs().max()),
                                    relative_l2=float((out-gold).norm()/gold.norm()))
                times = []
                for _ in range(6):
                    start = perf_counter()
                    block(x,matrices)
                    times.append(1000*(perf_counter()-start))
                timings[mode].append(median(times))
                del m,matrices
                gc.collect()
    return dict(width=w,hidden=h,threads=1,quantized_engine=torch.backends.quantized.engine,logical_bytes=sizes,trials_ms=timings,
                median_ms={m:median(r) for m,r in timings.items()},errors=errors)


def allocation_trace():
    """CPU allocator events for one warmed projection, outside the timing trials."""
    torch = runtime.load_torch()
    torch.set_num_threads(1)
    k,n = 512,1536
    gen = torch.Generator().manual_seed(3504)
    with torch.inference_mode():
        x = torch.randn(1,1,k,generator=gen)
        rows = torch.randn(n,k,generator=gen)*0.02
        results = {}
        for mode in MODES:
            m = Matrix(torch,k,n,mode)
            m.put(0,rows)
            m.finish()
            m(x)
            with torch.autograd.profiler.profile(use_cpu=True,use_kineto=False,profile_memory=True) as p:
                out = m(x)
            assert out.isfinite().all()
            allocations = {}
            for e in p.function_events:
                if e.self_cpu_memory_usage>0:
                    allocations[e.name] = allocations.get(e.name,0)+e.self_cpu_memory_usage
            results[mode] = dict(weight_payload=m.nbytes,output_bytes=out.nbytes,allocations=allocations,
                                 positive_self_allocation_bytes=sum(allocations.values()))
    return dict(inputs=k,outputs=n,results=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("tiny","wide","operator","sweep","trace"),default="tiny")
    mode = parser.parse_args().profile
    result = {"tiny":lambda:local_profile(tiny),"wide":lambda:wide_profile(compare),"operator":operator,
              "sweep":lambda:[operator(s) for s in ((128,384),(512,1536),(1024,3072))],
              "trace":allocation_trace}[mode]()
    print(json.dumps(result,indent=2,allow_nan=False))
