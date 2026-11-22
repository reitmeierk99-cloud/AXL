"""Paired recurrence ablation and separate operator profile on the local Qwen fixture."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from axl.compiler import Reader
from axl.dataset import bind_model_payload
from axl.decode import DecodeSession, SequenceCache
from axl.hybrid import delta_chunk
from axl.ir import OPS


@contextmanager
def meter(torch):
    # Exclusive elapsed time for eager operators, cache handlers and the torch.isfinite
    # primitive. Leave all patches outside the latency and parity measurements.
    times, calls = Counter(), Counter()
    active = False

    def timed(name, func, *args, **kwargs):
        nonlocal active
        if active:
            return func(*args,**kwargs)
        active = True
        start = perf_counter()
        try:
            return func(*args,**kwargs)
        finally:
            times[name] += 1000 * (perf_counter()-start)
            calls[name] += 1
            active = False

    apply = SequenceCache.apply
    def cached(session,key,ins,args):
        return timed(ins.op,apply,session,key,ins,args)

    with ExitStack() as stack:
        stack.enter_context(patch.dict(OPS,{name:replace(op,eager=partial(timed,name,op.eager))
                                            for name,op in OPS.items()}))
        stack.enter_context(patch.object(SequenceCache,"apply",cached))
        stack.enter_context(patch.object(torch,"isfinite",partial(timed,"isfinite",torch.isfinite)))
        stack.enter_context(patch.object(torch,"aminmax",partial(timed,"aminmax",torch.aminmax)))
        yield times,calls


def profile_prompt(torch,reader,program,entry,saved,prompt,spec,env):
    fn = program[entry]
    args,_,_ = bind_model_payload(saved,{"tokens":[prompt]},reader,fn,torch,env)
    ids = torch.tensor([prompt])
    def session():
        return DecodeSession(program,fn,args,torch,reader,"incremental")

    methods = {"serial":partial(delta_chunk,block_size=1),"auto":delta_chunk}
    samples = {name:[] for name in methods}
    for trial in range(6):
        order = list(methods) if trial%2==0 else list(reversed(methods))
        logits = {}
        for name in order:
            with patch("axl.decode.delta_chunk",methods[name]):
                model = session()
                start = perf_counter()
                logits[name] = model.push(ids,last_only=True)
                elapsed = 1000*(perf_counter()-start)
                if trial:
                    samples[name].append(elapsed)
        torch.testing.assert_close(logits["auto"],logits["serial"],atol=spec["atol"],rtol=spec["rtol"])

    result = {}
    for phase in ("prompt","next_token"):
        totals,counters,wall = Counter(),Counter(),0.
        for _ in range(5):
            model = session()
            chunk = ids if phase=="prompt" else model.push(ids,last_only=True)[:,-1].argmax(-1,keepdim=True)
            with meter(torch) as (times,calls):
                start = perf_counter()
                model.push(chunk,last_only=True)
                wall += 1000*(perf_counter()-start)
            totals.update(times)
            counters.update(calls)
        totals["remaining"] = wall-sum(totals.values())
        result[phase] = dict(mean_ms=wall/5,operator_ms={k:v/5 for k,v in totals.most_common()},
                             calls_per_forward={k:v/5 for k,v in counters.items()})
    # Same warmed greedy loop and metric boundaries as the native framework comparison.
    latencies = []
    for trial in range(4):
        model = session()
        chunk = ids
        elapsed = []
        for _ in range(spec["tokens"]):
            start = perf_counter()
            chunk = model.push(chunk,last_only=True)[:,-1].argmax(-1,keepdim=True)
            elapsed.append(1000*(perf_counter()-start))
        if trial:
            latencies.append((elapsed[0],sum(elapsed[1:])/(len(elapsed)-1),sum(elapsed)))

    def replay():
        model = session()
        chunk,rows = ids,[]
        for _ in range(spec["tokens"]):
            scores = model.push(chunk,last_only=True)[:,-1]
            chunk = scores.argmax(-1,keepdim=True)
            rows.append(scores)
        return torch.stack(rows)

    actual = replay()
    with patch("axl.decode.delta_chunk",methods["serial"]):
        expected = replay()
    torch.testing.assert_close(actual,expected,atol=spec["atol"],rtol=spec["rtol"])
    torch.testing.assert_close(actual.argmax(-1),expected.argmax(-1))
    return dict(prompt_tokens=len(prompt),paired_prompt_median_ms={k:median(v) for k,v in samples.items()},
                paired_prompt_trials_ms=samples,profile=result,
                serial_greedy_matches=actual.shape[0],serial_max_logit_error=(actual-expected).abs().max().item(),
                cached_ms=dict(zip(("ttft","next_token","total"),map(median,zip(*latencies)))))


def official_shape():
    import torch
    cfg = json.loads((ROOT/"examples/qwen35-text/config.json").read_bytes())["text_config"]
    kh,vh = cfg["linear_num_key_heads"],cfg["linear_num_value_heads"]
    kw,vw = cfg["linear_key_head_dim"],cfg["linear_value_head_dim"]
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(3504)
    def normal(*shape):
        return torch.randn(*shape,generator=gen)
    rows = []
    with torch.inference_mode():
        for n in (8,64,256):
            q,k = [normal(1,n,kh,kw).repeat_interleave(vh//kh,2) for _ in range(2)]
            v = normal(1,n,vh,vw)
            log_a,b = -normal(1,n,vh).abs(),normal(1,n,vh).sigmoid()
            args = (q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),log_a.exp(),b)
            arms = {"axl_serial":partial(delta_chunk,*args,block_size=1),
                    "axl_auto":partial(delta_chunk,*args)}
            gold = arms["axl_serial"]()
            timings = {k:[] for k in arms}
            errors = {}
            for trial in range(7):
                names = list(arms)
                shift = trial%len(names)
                for name in names[shift:]+names[:shift]:
                    start = perf_counter()
                    out = arms[name]()
                    elapsed = 1000*(perf_counter()-start)
                    if trial:
                        timings[name].append(elapsed)
                    torch.testing.assert_close(out,gold,atol=2e-6,rtol=1e-5)
                    errors[name] = [float((a-g).abs().max()) for a,g in zip(out,gold)]
                    del out
            rows.append(dict(tokens=n,median_ms={k:median(v) for k,v in timings.items()},
                             trials_ms=timings,max_abs_output_state_errors=errors))
    return dict(batch=1,key_heads=kh,value_heads=vh,key_width=kw,value_width=vw,threads=1,
                dtype="f32",seed=3504,results=rows)


def local_profile(compare=profile_prompt):
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from axl.cli import environment
    from axl.dataset import load
    from axl.runtime import execution_precision
    from axl.weight_import import import_weights
    root = ROOT/"examples/qwen35-text"
    path = root/"performance.axl"
    declaration = Reader(path.read_text(),path)
    declaration.compile()
    spec = declaration.benchmarks["decode"]
    source = root/spec["source"]
    reader = Reader(source.read_text(),root/spec["profile"]/source.name)
    program = reader.compile()
    with execution_precision("f32"),TemporaryDirectory() as temp:
        torch,env = environment()
        with torch.inference_mode():
            opts = SimpleNamespace(source=Path(reader.filename),case=spec["weights"],out=Path(temp)/"tiny.axlw")
            import_weights(opts,reader,program,torch,env)
            saved = load(opts.out,"axl-model-2")
            entry = reader.weight_imports[opts.case].entry
            try:
                results = [compare(torch,reader,program,entry,saved,p,spec,env)
                           for p in json.loads((root/spec["inputs"]).read_bytes())]
            finally:
                del saved
    return dict(environment=env,threads=torch.get_num_threads(),results=results)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-only",action="store_true",help="Compare official-width prompt recurrence in isolation")
    opts = parser.parse_args()
    print(json.dumps(official_shape() if opts.kernel_only else local_profile(),indent=2))
