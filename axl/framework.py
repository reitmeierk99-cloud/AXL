"""Local CPU framework comparisons declared in AXL; reference dependencies are optional."""
import json
import math
import platform
from pathlib import Path
import sys
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from .ir import Fault


def parse_benchmark(reader):
    from .testing import string, number
    from .authoring import unsigned
    name = reader.name()
    fields = {}
    reader.take("{")
    while not reader.accept("}"):
        k = reader.name()
        if k in fields:
            raise Fault("E-BENCHMARK","Repeated benchmark setting.",setting=k)
        if k in ("source","profile","inputs","checkpoint","entry","heldout","text_spec"):
            fields[k] = string(reader)
        elif k in ("weights","reference","candidate","policy"):
            fields[k] = reader.name()
        elif k=="accept":
            from .contracts import parse_accept
            fields[k] = parse_accept(reader)
        elif k in ("tokens","repeats","synthetic_seed"):
            fields[k] = unsigned(reader)
        elif k in ("atol","rtol"):
            fields[k] = number(reader)
        else:
            raise Fault("E-BENCHMARK","Unknown benchmark setting.",setting=k)
    contract = fields.get("reference") in ("axl_immediate","axl_grouped")
    required = {"source","inputs","reference","tokens","repeats"}
    if contract:
        required.update(("candidate","policy","accept"))
        if ("checkpoint" in fields)==("weights" in fields) or ("checkpoint" in fields and "entry" not in fields):
            raise Fault("E-CONTRACT","Choose a checkpoint with entry or a local weight import.")
        if "entry" in fields and "weights" in fields:
            raise Fault("E-CONTRACT","A weight import supplies its own entry.")
        if fields.get("policy") not in ("strict","approximate") or "synthetic_seed" in fields:
            raise Fault("E-CONTRACT","Select a strict or approximate local contract.")
        if ("heldout" in fields)!=("text_spec" in fields):
            raise Fault("E-CONTRACT","Pair heldout with the model's text_spec.")
        if fields.get("policy")=="approximate" and not {"min_top1","max_mean_kl","min_task_accuracy"}<=fields.get("accept",{}).keys():
            raise Fault("E-CONTRACT","Approximate contracts require min_top1, max_mean_kl and min_task_accuracy.")
    else:
        required.update(("weights","profile"))
        if fields.keys()-{"source","profile","inputs","weights","reference","tokens","repeats","synthetic_seed","rtol","atol"}:
            raise Fault("E-CONTRACT","Contract settings require a local AXL reference.")
    if required-fields.keys() or name in reader.benchmarks:
        raise Fault("E-BENCHMARK","Incomplete or duplicate benchmark.",missing=sorted(required-fields.keys()))
    fields.setdefault("atol",2e-6)
    fields.setdefault("rtol",1e-5)
    if ((not contract and fields["reference"]!="transformers_qwen35_text") or fields["tokens"]<2 or fields["repeats"]<1
            or any(not math.isfinite(fields[k]) or fields[k]<0 for k in ("rtol","atol"))):
        raise Fault("E-BENCHMARK","Use the Qwen3.5 text reference, at least two output IDs and positive repeats.")
    reader.benchmarks[name] = fields


def peak_rss():
    """Process lifetime high water, including both models, in bytes."""
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w
        class Counters(c.Structure):
            _fields_ = [("cb",w.DWORD),("faults",w.DWORD)]+[(n,c.c_size_t) for n in
                ("peak","working","paged_peak","paged","nonpaged_peak","nonpaged","pagefile","pagefile_peak")]
        data = Counters()
        data.cb = c.sizeof(data)
        if c.windll.psapi.GetProcessMemoryInfo(w.HANDLE(-1),c.byref(data),data.cb):
            return data.peak
    elif sys.platform.startswith("linux"):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return None


def benchmark(reader, case,replay=None):
    names = reader.benchmarks
    case = next(iter(names)) if case is None and len(names)==1 else case
    if case not in names:
        raise Fault("E-BENCHMARK","Select a declared benchmark.",expected=list(names))
    if "policy" in names[case]:
        from .contracts import run_contract
        return run_contract(reader,case,replay)
    if replay is not None:
        raise Fault("E-CONTRACT","Replay requires a benchmark contract.")
    return run(Path(reader.filename).parent,names[case])


def run(root, spec, probes=None):
    from .compiler import Reader
    from .runtime import execution_precision
    source = root/spec["source"]
    profile = root/spec["profile"]
    # Resolve the shared architecture against the selected local dimension and weight profile.
    model = Reader(source.read_text(encoding="utf-8-sig"),profile/source.name)
    program = model.compile()
    if model.precision!="f32":
        raise Fault("E-BENCHMARK","The upstream comparison profile requires CPU FP32.")
    try:
        import transformers
        from safetensors import safe_open
        from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
    except ImportError as e:
        raise Fault("E-BENCHMARK","Install the project's qwen-reference extra.") from e
    from .cli import environment
    from .dataset import load
    from .weight_import import import_weights
    from .safeweights import Catalog
    plan = model.weight_imports.get(spec["weights"])
    if plan is None or plan.format!="safetensors_index" or not plan.namespace:
        raise Fault("E-BENCHMARK","Select a namespace-scoped Safetensors index.")
    cfg = Qwen3_5TextConfig(**json.loads((profile/"config.json").read_bytes())["text_config"])
    cfg._attn_implementation = "eager"
    if probes is None:
        probes = json.loads((root/spec["inputs"]).read_bytes())
    if not isinstance(probes,list) or not probes or any(not isinstance(p,list) or not p or
            len(p)+spec["tokens"]-1>cfg.max_position_embeddings or
            any(type(t)!=int or not 0<=t<cfg.vocab_size for t in p) for p in probes):
        raise Fault("E-BENCHMARK","Use an array of nonempty token ID rows within the model context.")
    with execution_precision("f32"), TemporaryDirectory() as temp:
        torch,env = environment()
        with torch.inference_mode():
            path = Path(temp)/"base.axlw"
            opt = SimpleNamespace(source=Path(model.filename),case=spec["weights"],out=path)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(spec.get("synthetic_seed",0))
                hf = Qwen3_5ForCausalLM(cfg).cpu().float().eval()
            if "synthetic_seed" in spec:
                from safetensors.torch import save_file
                if Path(plan.source).name!=plan.source or Path(plan.source).suffix!=".json":
                    raise Fault("E-BENCHMARK","A synthetic profile needs a plain local index filename.")
                tensors = {plan.namespace+k:v for k,v in hf.model.state_dict().items()}
                shard = "fixture.safetensors"
                save_file(tensors,str(path.parent/shard))
                (path.parent/plan.source).write_text(json.dumps({"weight_map":dict.fromkeys(tensors,shard)}))
                opt.source = path.parent/source.name
            else:
                catalog = Catalog(profile/plan.source,True)
                ref = {}
                for shard in catalog.files.values():
                    with safe_open(str(shard),framework="pt",device="cpu") as f:
                        for k in f.keys():
                            if k.startswith(plan.namespace):
                                ref[k[len(plan.namespace):]] = f.get_tensor(k)
                hf.model.load_state_dict(ref,strict=True)
                del ref
            import_weights(opt,model,program,torch,env)
            saved = load(path,"axl-model-2")
            failure = None
            try:
                results = [compare_prompt(torch,hf,model,program,plan.entry,saved,p,spec,env) for p in probes]
            except Fault as e:
                failure = e.data.copy()
            finally:
                del saved
    if failure is not None:
        exc = Fault(failure["code"],failure["message"])
        exc.data = failure
        raise exc
    return dict(environment=env,threads=torch.get_num_threads(),transformers=transformers.__version__,
                model_parameters=sum(p.numel() for p in hf.parameters()),repeats=spec["repeats"],
                synthetic_seed=spec.get("synthetic_seed"),
                process_peak_rss_bytes=peak_rss(),platform=platform.platform(),processor=platform.processor(),
                fixture_parameters=sum(p.numel() for p in hf.parameters()),results=results)


def compare_prompt(torch,hf,reader,program,entry,saved,prompt,spec,env):
    from .decode import DecodeSession
    from .dataset import bind_model_payload
    fn = program[entry]
    args,_,_ = bind_model_payload(saved,{"tokens":[prompt]},reader,fn,torch,env)
    ids = torch.tensor([prompt])
    count = spec["tokens"]

    def arm(name):
        if name.startswith("axl"):
            session = DecodeSession(program,fn,args,torch,reader,"incremental" if name=="axl_cached" else "full")
            return lambda ids: session.push(ids,last_only=True),session
        history = past = None
        cached = name=="hf_cached"
        def push(ids):
            nonlocal history,past
            if not cached:
                history = ids if history is None else torch.cat((history,ids),1)
            result = hf(input_ids=ids if cached else history,past_key_values=past,use_cache=cached,logits_to_keep=1)
            past = result.past_key_values
            return result.logits
        return push,None

    def measure(name,n):
        push,session = arm(name)
        chunk = ids
        elapsed,rows = [],[]
        for _ in range(n):
            start = perf_counter()
            scores = push(chunk)[:,-1]
            chunk = scores.argmax(-1,keepdim=True)
            elapsed.append(1000*(perf_counter()-start))
            rows.append(scores.clone())
        size = session.cache.kv_bytes() if session and session.cache else None
        return torch.stack(rows), (elapsed[0],sum(elapsed[1:])/(n-1),sum(elapsed)),size

    methods = ["axl_cached","hf_cached","axl_full","hf_full"]
    times = {k:[] for k in methods}
    errors = {k:0. for k in methods}
    for k in methods:
        measure(k,2)
    for trial in range(spec["repeats"]):
        outputs = {}
        for name in methods[trial%4:]+methods[:trial%4]:
            out,timing,size = measure(name,count)
            if size is not None:
                cache_bytes = size
            times[name].append(timing)
            outputs[name] = out
        gold = outputs["hf_full"]
        for name,out in outputs.items():
            errors[name] = max(errors[name],(out-gold).abs().max().item())
            close = torch.isclose(out,gold,atol=spec["atol"],rtol=spec["rtol"]).all(-1)
            good = close & (out.argmax(-1)==gold.argmax(-1))
            if not good.all().item():
                step = int((~good).nonzero()[0,0])
                detail = {}
                if name.startswith("axl"):
                    detail = diagnose(torch,hf,arm(name)[1],ids,out,step,spec)
                raise Fault("E-BENCHMARK-PARITY","Framework output mismatch.",method=name,step=step,
                            max_logit_error=(out[step]-gold[step]).abs().max().item(),**detail)
    return dict(prompt_tokens=len(prompt),generated_tokens=count,greedy_matches=count,vocabulary=hf.config.vocab_size,
                max_abs_logit_errors=errors,attention_cache_capacity_bytes=cache_bytes,
                timings={k:dict(zip(("ttft_ms","next_token_ms","total_ms"),map(median,zip(*v))))
                         for k,v in times.items()})


def diagnose(torch,hf,session,ids,outputs,step,spec):
    states,gold = [],[]
    def capture(fn,slot,ins,value):
        if fn is session.fn and ins.op.endswith(".forward"):
            states.append(value[:,-1])
    chunk = ids
    for i in range(step+1):
        session.push(chunk,last_only=True,trace=capture if i==step else None)
        chunk = outputs[i].argmax(-1,keepdim=True)
    prefix = torch.cat((ids,outputs[:step,0].argmax(-1)[None]),1)
    hooks = [layer.register_forward_hook(lambda mod,inputs,out:gold.append(out[:,-1])) for layer in hf.model.layers]
    try:
        hf(input_ids=prefix,use_cache=False,logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    if len(states)!=len(gold):
        return dict(layer_comparison="unavailable for this graph layout")
    for i,(a,b) in enumerate(zip(states,gold)):
        if not torch.allclose(a,b,atol=spec["atol"],rtol=spec["rtol"]):
            return dict(first_mismatching_layer=i)
    return dict(first_mismatching_layer=None,layer_comparison="all layer boundaries within tolerance")

