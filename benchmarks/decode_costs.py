"""Attribute cached decode latency using the local 32-layer checkpoint and matched greedy runs."""
import argparse
import json
from statistics import median
from time import perf_counter

from delta_prefill import ROOT, DecodeSession, Reader, bind_model_payload, local_profile, meter


def compare(torch,reader,program,entry,saved,prompt,spec,env):
    fn = program[entry]
    args,_,_ = bind_model_payload(saved,{"tokens":[prompt]},reader,fn,torch,env)
    return compare_bound(torch,reader,program,fn,args,prompt,spec)


def compare_bound(torch,reader,program,fn,args,prompt,spec):
    ids = torch.tensor([prompt])
    names = ["strict", "grouped", "plus_conv", "plus_norm", "plus_delta", "all"]
    def session(level):
        model = DecodeSession(program,fn,args,torch,reader,"incremental")
        (model.cache.grouped_checks,model.cache.single_token_conv,
         model.cache.single_token_norm,model.cache.single_token_delta,
         model.cache.share_rotations) = [level>=i for i in range(1,6)]
        return model

    def generate(level,steps):
        model = session(level)
        chunk,times,scores = ids,[],[]
        for _ in range(steps):
            start = perf_counter()
            out = model.push(chunk,last_only=True)[:,-1]
            chunk = out.argmax(-1,keepdim=True)
            times.append(1000*(perf_counter()-start))
            scores.append(out)
        return [times[0],sum(times[1:])/(steps-1),sum(times)],torch.stack(scores),model.cache

    rows = {n:[] for n in names}
    max_logit_error = 0.
    for level in range(len(names)):
        generate(level,2)
    for trial in range(len(names)):
        outputs = {}
        for level in list(range(trial,len(names)))+list(range(trial)):
            elapsed,out,cache = generate(level,spec["tokens"])
            rows[names[level]].append(elapsed)
            outputs[level] = (out,cache)
        gold,base = outputs[0]
        for level,(out,cache) in outputs.items():
            torch.testing.assert_close(out,gold,rtol=spec["rtol"],atol=spec["atol"])
            torch.testing.assert_close(out.argmax(-1),gold.argmax(-1))
            max_logit_error = max(max_logit_error,float((out-gold).abs().max()))
            assert cache.position==base.position and cache.states.keys()==base.states.keys()
            for key,expected in base.states.items():
                value = cache.states[key]
                if key in base.kv_sites:
                    value,expected = value[:,:,:base.position],expected[:,:,:base.position]
                torch.testing.assert_close(value,expected,rtol=spec["rtol"],atol=spec["atol"],
                    msg=lambda reason:f"{names[level]} prompt={len(prompt)} state={key}: {reason}")
    profile = {}
    for level in (0,len(names)-1):
        model = session(level)
        token = model.push(ids,last_only=True)[:,-1].argmax(-1,keepdim=True)
        with meter(torch) as (times,calls):
            start = perf_counter()
            for _ in range(8):
                token = model.push(token,last_only=True)[:,-1].argmax(-1,keepdim=True)
            total = 1000*(perf_counter()-start)
        times["remaining"] = total-sum(times.values())
        profile[names[level]] = dict(ms_per_op={k:v/8 for k,v in times.most_common()},
                                     calls_per_token={k:v/8 for k,v in calls.items()})
    return dict(prompt_tokens=len(prompt),output_tokens=spec["tokens"],max_abs_logit_error=max_logit_error,
                matched_all_ids_and_cache_states=True,profile=profile,trials_ms=rows,
                median_ms={n:dict(zip(("first","later","total"),map(median,zip(*r)))) for n,r in rows.items()})


def wide_profile(compare=compare_bound):
    from axl.cli import environment
    from axl.ir import Record
    from axl.runtime import execution_precision
    root = ROOT/"examples/qwen35-text"
    path = root/"performance_wide.axl"
    plan = Reader(path.read_text(),path)
    plan.compile()
    spec = plan.benchmarks["decode"]
    source = root/spec["source"]
    reader = Reader(source.read_text(),root/spec["profile"]/source.name)
    program = reader.compile()
    fn = program[reader.weight_imports[spec["weights"]].entry]
    with execution_precision("f32"):
        torch,env = environment()
        gen = torch.Generator().manual_seed(spec["synthetic_seed"])
        count = 0
        def parameter(t):
            nonlocal count
            if isinstance(t,Record):
                return {name:parameter(field) for name,field in t.fields}
            value = torch.randn(tuple(t),generator=gen)*0.02
            count += value.numel()
            return value
        with torch.inference_mode():
            weights = parameter(fn.params["p"])
            rows = []
            for prompt in json.loads((root/spec["inputs"]).read_bytes()):
                args = [weights if name=="p" else torch.tensor([prompt]) for name in fn.params]
                rows.append(compare(torch,reader,program,fn,args,prompt,spec))
    return dict(environment=env,threads=torch.get_num_threads(),parameters=count,seed=spec["synthetic_seed"],
                weights="AXL record order, synthetic normal values, shared between arms",results=rows)


def operator_probe():
    from types import SimpleNamespace
    import torch
    from axl.decode import SequenceCache
    from axl.hybrid import delta_chunk
    cfg = json.loads((ROOT/"examples/qwen35-text/config.json").read_bytes())["text_config"]
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(3504)
    def normal(*dims):
        return torch.randn(*dims,generator=gen)
    h,k,v = cfg["linear_num_value_heads"],cfg["linear_key_head_dim"],cfg["linear_value_head_dim"]
    c = 2*cfg["linear_num_key_heads"]*k+h*v
    width = cfg["linear_conv_kernel_dim"]
    state = normal(1,h,k,v)
    q,key,val = normal(1,h,1,k),normal(1,h,1,k),normal(1,h,1,v)
    gates,beta = normal(1,1,h).sigmoid(),normal(1,1,h).sigmoid()
    tail,x,w = normal(1,width-1,c),normal(1,1,c),normal(c,1,width)
    hidden = normal(1,1,cfg["hidden_size"])
    scale = normal(hidden.shape[-1])
    results = {}
    with torch.inference_mode():
        for op in ("gated_delta","causal_conv1d","rms_norm"):
            def run(fast):
                if op=="gated_delta":
                    return delta_chunk(q,key,val,gates,beta,state,single_step=fast)
                cache = SequenceCache(({},{}))
                if op=="causal_conv1d":
                    cache.states[0] = tail
                    cache.single_token_conv = fast
                    return cache.apply(0,SimpleNamespace(op=op),[x,w]),cache.states[0]
                cache.single_token_norm = fast
                return cache.apply(0,SimpleNamespace(op=op,detail=(2,1e-6)),[hidden,scale])
            torch.testing.assert_close(run(True),run(False),rtol=2e-5,atol=2e-6)
            samples = [[],[]]
            for i in range(20):
                for fast in (i%2,1-i%2):
                    start = perf_counter()
                    run(fast)
                    if i>=2:
                        samples[fast].append(1000*(perf_counter()-start))
            results[op] = dict(zip(("old_ms","new_ms"),map(median,samples)))
    return dict(device="cpu",dtype="f32",threads=1,batch=1,tokens=1,value_heads=h,key_width=k,
                value_width=v,hidden=hidden.shape[-1],convolution_channels=c,results=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("tiny","wide","operators"),default="tiny")
    name = parser.parse_args().profile
    run = {"tiny":lambda:local_profile(compare),"wide":wide_profile,"operators":operator_probe}[name]
    print(json.dumps(run(),indent=2))
