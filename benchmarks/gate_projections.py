"""Paired CPU decode trials with ordinary, scheduled separate, and packed FF projections."""
import argparse
from collections import Counter
from itertools import permutations
import json
from statistics import median
from time import perf_counter

from decode_costs import ROOT,bind_model_payload,local_profile,wide_profile
from projection_backend import experiment,projection_session


def tiny(torch,reader,program,entry,saved,prompt,spec,env):
    fn = program[entry]
    args,_,_ = bind_model_payload(saved,{"tokens":[prompt]},reader,fn,torch,env)
    return compare(torch,reader,program,fn,args,prompt,spec)


def compare(torch,reader,program,fn,args,prompt,spec):
    from torch.utils._python_dispatch import TorchDispatchMode
    ids = torch.tensor([prompt])
    modes = ("ordinary","separate","packed")
    def session(mode):
        return projection_session(program,fn,args,torch,reader,mode)
    def step(s,x):
        out = s.push(x,last_only=True)[:,-1]
        return out,out.argmax(-1,keepdim=True)
    def generate(mode,n):
        s,x = session(mode),ids
        times,rows = [],[]
        for _ in range(n):
            t = perf_counter()
            out,x = step(s,x)
            times.append(1000*(perf_counter()-t))
            rows.append(out)
        return [times[0],times[1],sum(times[2:])/(n-2),sum(times),1000*s.cache.pack_seconds],torch.stack(rows),s.cache

    samples = {m:[] for m in modes}
    errors = dict.fromkeys(modes,0.)
    state_errors = dict.fromkeys(modes,0.)
    failures = {}
    def check(mode,actual,expected,where):
        if not torch.isclose(actual,expected,atol=spec["atol"],rtol=spec["rtol"]).all():
            failures.setdefault(mode,where)
        return float((actual-expected).abs().max())

    for mode in modes:
        generate(mode,3)
    for order in permutations(modes):
        outputs = {}
        for mode in order:
            times,out,cache = generate(mode,spec["tokens"])
            samples[mode].append(times)
            outputs[mode] = (out,cache)
        gold,base = outputs["ordinary"]
        for mode,(out,cache) in outputs.items():
            errors[mode] = max(errors[mode],check(mode,out,gold,"logits"))
            if not torch.equal(out.argmax(-1),gold.argmax(-1)):
                failures.setdefault(mode,"greedy IDs")
            assert cache.position==base.position and cache.states.keys()==base.states.keys()
            for k,v in cache.states.items():
                ref = base.states[k]
                if k in cache.kv_sites:
                    v,ref = v[:,:,:cache.position],ref[:,:,:base.position]
                state_errors[mode] = max(state_errors[mode],check(mode,v,ref,f"state {k}"))

    class Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = Counter()
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            self.ops[str(func)] += 1
            return func(*args,**(kwargs or {}))
    counts = {}
    for mode in modes:
        s = session(mode)
        _,x = step(s,ids)
        _,x = step(s,x)
        with Count() as counter:
            step(s,x)
        counts[mode] = dict(backend_matmuls={k:v for k,v in counter.ops.items()
                            if any(s in k for s in ("matmul","aten.mm.","aten.mv.","aten.bmm.","aten.addmm."))},
                            packed_sites=len(s.cache.packed_gates),
                            extra_weight_bytes=sum(v.numel()*v.element_size() for v in s.cache.packed_gates.values()))
        assert counts[mode]["backend_matmuls"],dict(counter.ops)
    return dict(prompt_tokens=len(prompt),output_tokens=spec["tokens"],max_logit_errors=errors,
                max_cache_errors=state_errors,parity_failures=failures,profile=counts,trials_ms=samples,
                median_ms={m:dict(zip(("first","first_decode","steady_decode","total","pack_once"),map(median,zip(*r))))
                           for m,r in samples.items()})


def official_pair(layout):
    from axl.runtime import load_torch
    torch = load_torch()
    torch.set_num_threads(1)
    cfg = json.loads((ROOT/"examples/qwen35-text/config.json").read_bytes())["text_config"]
    width,hidden = cfg["hidden_size"],cfg["intermediate_size"]
    # Refill one backing buffer in alternate layouts so the laptop never holds
    # two full sets of projection weights. The refill is outside all timings.
    with torch.inference_mode():
        store = torch.empty(2*width*hidden)
        x = torch.randn(1,1,width,generator=torch.Generator().manual_seed(39))
        samples = {"separate":[],"packed":[]}
        gold = None
        error = 0.
        for trial in range(6):
            for mode in (("separate","packed") if trial%2==0 else ("packed","separate")):
                output_major = layout=="output-major"
                packed = store.view(2*hidden,width).T if output_major else store.view(width,2*hidden)
                if mode=="packed":
                    halves = packed.split(hidden,1)
                elif output_major:
                    halves = tuple(w.T for w in store.view(2,hidden,width).unbind())
                else:
                    halves = store.view(2,width,hidden).unbind()
                gen = torch.Generator().manual_seed(3504)
                for half in halves:
                    for chunk in half.split(32,0):
                        chunk.copy_(torch.randn(chunk.shape,generator=gen).mul_(0.02))
                def step():
                    if mode=="packed":
                        return (x@packed).split(hidden,-1)
                    return x@halves[0],x@halves[1]
                out = step()
                if gold is None:
                    gold = tuple(v.clone() for v in out)
                torch.testing.assert_close(out,gold,rtol=1e-5,atol=2e-6)
                error = max(error,max(float((v-ref).abs().max()) for v,ref in zip(out,gold)))
                times = []
                for _ in range(6):
                    start = perf_counter()
                    step()
                    times.append(1000*(perf_counter()-start))
                samples[mode].append(median(times))
    return dict(scope="One FF gate/up pair, one input token, CPU FP32; no pretrained weights or model run.",
                width=width,hidden=hidden,layout=layout,weight_bytes=store.numel()*4,max_abs_error=error,
                trials_ms=samples,median_ms={k:median(v) for k,v in samples.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("tiny","wide","operator"),default="tiny")
    parser.add_argument("--layout",choices=("input-major","output-major"),default="input-major",
                        help="Physical storage order for the isolated operator probe.")
    opts = parser.parse_args()
    name = opts.profile
    if name!="operator" and opts.layout!="input-major":
        parser.error("--layout applies to the isolated operator probe")
    with experiment():
        run = {"tiny":lambda:local_profile(tiny),"wide":lambda:wide_profile(compare),
               "operator":lambda:official_pair(opts.layout)}[name]()
    print(json.dumps(run,indent=2))
