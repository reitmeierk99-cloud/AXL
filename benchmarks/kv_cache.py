"""Compare incremental KV and full-prefix execution of the shipped CPU decoder."""
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from axl.cli import command, options
from axl.runtime import load_torch


def benchmark():
    torch = load_torch()
    torch.set_num_threads(1)
    f = torch.nn.functional
    ex = ROOT/"examples"
    model = json.loads((ex/"orders.model.json").read_bytes())["payload"]
    def unpack(obj):
        if "shape" in obj:
            return torch.tensor(obj["data"],dtype=torch.float64).reshape(obj["shape"])
        return {key:unpack(value) for key,value in obj.items()}
    p = unpack(model["parameters"]["p"])
    # Use exactly the same PyTorch operations and weights in both benchmark arms.
    def logits(ids,offset,cache):
        x = f.embedding(torch.tensor([ids]),p["embed"])+p["pos"][offset:offset+len(ids)]
        for name in ("first","second"):
            b = p[name]
            n = f.rms_norm(x,(24,),b["attn_scale"],1e-5)
            q,k,v = [(n@b[field]).unflatten(-1,(2,12)).transpose(1,2) for field in ("q","k","v")]
            if offset:
                prev_k,prev_v = cache[name]
                k,v = torch.cat((prev_k,k),2),torch.cat((prev_v,v),2)
            if cache is not None:
                cache[name] = k,v
            a = f.scaled_dot_product_attention(q,k,v,is_causal=offset==0)
            x = x + a.transpose(1,2).flatten(2)@b["out"]
            x = x + f.relu(f.rms_norm(x,(24,),b["ff_scale"],1e-5)@b["up"])@b["down"]
        return (x@p["head"])[0,-1]
    rows = command(options(["generate",str(ex/"orders.axl"),"--evaluate","validation","--after"," -> "]))["rows"]
    def run(cached,record=False):
        traces = []
        for row in rows:
            ids = [256,*row["prompt"].encode()]
            cache = {} if cached else None
            steps = []
            for i in range(12):
                offset = len(ids)-1 if cached and i else 0
                score = logits(ids[offset:],offset,cache)
                eligible = score.clone()
                eligible[[256,258]] = -float("inf")
                token = int(eligible.argmax())
                if record:
                    steps.append((token,score))
                if token==257:
                    break
                ids.append(token)
            if record:
                traces.append(steps)
        return traces
    with torch.inference_mode():
        full,cached = run(False,True),run(True,True)
        errors = []
        for row,a,b in zip(rows,full,cached,strict=True):
            assert [t for t,_ in a]==[t for t,_ in b]==row["generated_ids"]
            for (_,x),(_,y) in zip(a,b,strict=True):
                torch.testing.assert_close(x,y,atol=1e-12,rtol=1e-12)
                errors.append((x-y).abs().max().item())
        times = {False:[],True:[]}
        for i in range(10):
            for mode in (bool(i%2),not bool(i%2)):
                start = perf_counter()
                run(mode)
                times[mode].append(1000*(perf_counter()-start))
    return dict(python=platform.python_version(),torch=str(torch.__version__),threads=1,
                prompts=len(rows),decisions=len(errors),max_logit_error=max(errors),repeats=10,
                full_ms=statistics.median(times[False]),cached_ms=statistics.median(times[True]),
                scope="matched PyTorch CPU kernels, all 16 prompts, including prefill, excluding model loading")


if __name__=="__main__":
    print(json.dumps(benchmark(),indent=2))
