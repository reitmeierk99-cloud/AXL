"""Fresh-process RSS qualification of actual AXL CPU adapter recipe routes.

Retains the synthetic tiny Qwen graph and non-embedding tensor bytes, replacing
only its vocabulary table with seeded synthetic FP32 values. No vendor weights
or network access. Linux process high-water RSS, not allocator/device memory.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from verification.factorized_lora_gate import ATOL, RTOL, _compare
from axl.runtime import load_torch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/qwen35-text"
ROUTES = ("dense","factorized","tiled","tiled_batched")
# Fresh interpreter invokes the identical axl CLI entry point. The extra
# resource call happens after main returns; RSS includes interpreter startup,
# input verification/loading, training, both epoch evaluations and export.
WORKER = """
import json, resource, sys
from pathlib import Path
from axl.cli import main
status = main(sys.argv[2:])
Path(sys.argv[1]).write_text(json.dumps({"process_peak_rss_bytes":
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, "status": status}))
raise SystemExit(status)
"""


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _limits(vocab, tokens, train, valid, tile, eval_examples):
    if (any(type(n) is not int or n <= 0 for n in (vocab,tokens,train,valid,tile,eval_examples))
            or not 43 <= vocab <= 248320 or tokens > 64
            or not 3 <= train <= 8 or not 3 <= valid <= 8
            or not tile <= 128 or not eval_examples <= min(train,valid)
            or max(train,valid)*tokens*vocab > 512*248320):
        raise ValueError("Exceeds the bounded synthetic native CPU experiment.")


def _prepare(example, folder, vocab, tokens, train, valid, torch):
    from axl.safeweights import Catalog, write_shard
    folder.mkdir()
    tiny = example / "tiny"
    config = json.loads((tiny/"config.json").read_text())
    text = config["text_config"]
    if text["hidden_size"] != 16 or text["vocab_size"] != 43 or text["num_hidden_layers"] != 32:
        raise ValueError("Expected unchanged reduced synthetic Qwen fixture dimensions.")
    text["vocab_size"] = vocab
    cfg = folder/"config.json"
    cfg.write_text(json.dumps(config,sort_keys=True))
    dimensions = (tiny/"dimensions.axl").read_text()
    dimensions, count = re.subn(r'(?<=config "config.json" sha256 ")[a-f0-9]{64}',
                                _digest(cfg),dimensions,count=1)
    if count != 1:
        raise ValueError("Expected pinned synthetic config declaration.")
    (folder/"dimensions.axl").write_text(dimensions)
    source = (example/"text.axl").read_text()
    if source.count("batch_size 2 epochs 2 shuffle false seed 13") != 1:
        raise ValueError("Expected fixed batch, seed and epoch declaration.")
    (folder/"text.axl").write_text(source.replace("epochs 2 shuffle false","epochs 1 shuffle false"))
    catalog = Catalog(tiny/"model.safetensors.index.json",True)
    key = "model.language_model.embed_tokens.weight"
    if catalog.entries[key][2]["shape"] != [43,16]:
        raise ValueError("Expected the original synthetic tied vocabulary table.")
    rows = {}
    gen = torch.Generator(device="cpu").manual_seed(701)
    table = torch.randn((vocab,16),generator=gen,dtype=torch.float32)*.02
    for name,(_,_,desc) in catalog.entries.items():
        rows[name] = (([vocab,16],"F32",ctypes.string_at(table.data_ptr(),table.numel()*table.element_size())) if name == key
                      else (desc["shape"],desc["dtype"],catalog.raw(name)))
    shard = folder/"synthetic.safetensors"
    write_shard(shard,rows)
    (folder/"model.safetensors.index.json").write_text(json.dumps(
        {"weight_map":{name:shard.name for name in rows}},sort_keys=True))
    dataset = folder/"lora-fixture"
    dataset.mkdir()
    shutil.copyfile(example/"lora-fixture/dataset.json",dataset/"dataset.json")
    active_counts = {}
    for label, n in (("train",train),("validation",valid)):
        xs = torch.randint(vocab,(n,tokens),generator=gen)
        mask = torch.tensor([[int(j%3!=1) for j in range(tokens)] for _ in range(n)])
        # Batched evaluation must handle an entirely inactive first evaluation batch.
        if label == "validation":
            mask[:2] = 0
        y = (xs+1)%vocab
        y[mask==0] = -99
        active_counts[label] = int(mask.sum())
        if not active_counts[label]:
            raise ValueError("Full split must have active tokens.")
        (dataset/(label+".json")).write_text(json.dumps(dict(
            ids=[f"{label}-{i}" for i in range(n)],
            inputs=dict(tokens=xs.tolist(),targets=y.tolist(),mask=mask.tolist())),sort_keys=True))
    return active_counts


def _cli(folder, name, *args):
    # Only this child is measured; one worker per route, no audit-history tensor copies.
    stats = folder/(name+".rss.json")
    env = dict(os.environ, OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    start = time.perf_counter()
    run = subprocess.run([sys.executable,"-B","-c",WORKER,str(stats),*map(str,args)],
                         cwd=ROOT,env=env,capture_output=True,text=True,timeout=360)
    elapsed = time.perf_counter()-start
    if run.returncode:
        raise ValueError(f"{name} CLI exited {run.returncode}: {run.stderr}")
    receipt = json.loads(stats.read_text())
    if receipt["status"] != 0 or receipt["process_peak_rss_bytes"] <= 0:
        raise ValueError("Invalid CLI process receipt.")
    return json.loads(run.stdout), dict(seconds=elapsed,process_peak_rss_bytes=receipt["process_peak_rss_bytes"])


def compare_routes(example=EXAMPLE, *, vocab=248320,tokens=64,train=8,valid=5,tile=16,eval_examples=2):
    _limits(vocab,tokens,train,valid,tile,eval_examples)
    if not sys.platform.startswith("linux"):
        raise ValueError("Linux process high-water RSS is required.")
    torch = load_torch()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/"fixture"
        active = _prepare(example,folder,vocab,tokens,train,valid,torch)
        source = folder/"text.axl"
        base = folder/"base.axlw"
        _, imported = _cli(folder,"import","import-weights",source,"--out",base)
        paths = [p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".rss.json")]
        original = {p.relative_to(folder).as_posix():_digest(p) for p in paths}
        outputs, reports, factors = {},{},{}
        for name in ROUTES:
            flags = []
            if name != "dense":
                flags += ["--factorized-lora"]
            if name.startswith("tiled"):
                flags += ["--bounded-loss-rows",str(tile)]
            if name == "tiled_batched":
                flags += ["--bounded-eval-examples",str(eval_examples)]
            adapter = folder/(name+".json")
            result, timing = _cli(folder,name,"build",source,"--recipe","adapt","--target","torch-cpu",
                                  "--adapter-out",adapter,"--trace-updates",*flags)
            payload = json.loads(adapter.read_text())["payload"]
            factors[name] = {k:torch.tensor(v["data"],dtype=torch.float32).reshape(v["shape"])
                             for k,v in payload["factors"].items()}
            outputs[name] = result
            reports[name] = dict(timing,updates=result["step"],metrics=result["metrics"],
                                 base_content_sha256=payload["base_content_sha256"],
                                 adapter_sha256=_digest(adapter),
                                 **{k:result[k] for k in ("lora_execution","loss_execution","loss_tiles","eval_batches")
                                    if k in result})
        unchanged = original == {p.relative_to(folder).as_posix():_digest(p) for p in paths}
        baseline = outputs["dense"]
        expected_steps = math.ceil(train/2)
        groups = {}
        for name,result in outputs.items():
            if name == "dense":
                continue
            metrics = lambda x:{f"{row['epoch']}.{k}":torch.tensor(v,dtype=torch.float64)
                               for row in x["metrics"] for k,v in row.items() if k!="epoch"}
            groups[name] = dict(factors=_compare(factors["dense"],factors[name],torch),
                                metrics=_compare(metrics(baseline),metrics(result),torch),
                                same_schedule=result["updates"]==baseline["updates"],
                                same_split=result["validation_digest"]==baseline["validation_digest"])
        counters = all(
            reports[n]["loss_tiles"]["training_eval"]["projected_rows"] == train*tokens
            and reports[n]["loss_tiles"]["validation_eval"]["projected_rows"] == valid*tokens
            and all(r["max_tile_rows"] <= tile for r in reports[n]["loss_tiles"].values())
            for n in ("tiled","tiled_batched"))
        batch_counts = reports["tiled_batched"]["eval_batches"]
        counters &= all(batch_counts[f"{label}_eval"] == dict(calls=math.ceil(n/eval_examples),
                                                              max_examples=eval_examples,examples=n)
                        for label,n in (("training",train),("validation",valid)))
        complete = all(r["complete"] and r["step"]==r["model_step"]==expected_steps
                       and r["training_rows"]==train and r["validation_rows"]==valid
                       and len(r["metrics"])==1 for r in outputs.values())
        same_base = len({r["base_content_sha256"] for r in reports.values()})==1
        passed = (unchanged and complete and same_base and counters and all(
            g["factors"]["passed"] and g["metrics"]["passed"] and g["same_schedule"] and g["same_split"]
            for g in groups.values()))
        return dict(passed=passed, fixture=dict(vocab=vocab,width=16,blocks=32,tokens=tokens,
                    training_examples=train,validation_examples=valid,fit_rows=2*tokens,
                    train_active_tokens=active["train"],valid_active_tokens=active["validation"],
                    full_eval_logit_bytes=4*train*tokens*vocab,base_bytes=base.stat().st_size,
                    input_sha256=original),import_process=imported,routes=reports,groups=groups,
                    input_bytes_unchanged=unchanged,same_base=same_base,counters_verified=counters,
                    complete=complete, tile_rows=tile,eval_examples=eval_examples,
                    runtime_enabled=True,gpu_verified=False,full_pretrained_model_verified=False,
                    device_fit_verified=False,atol=ATOL,rtol=RTOL,
                    environment=dict(python=sys.version.split()[0],torch=str(torch.__version__),threads=1),
                    measurement="Fresh Linux CPU CLI process per route; whole-run RSS high-water includes packed base load through export, not allocator peaks or isolated phase peaks.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in (("vocab",248320),("tokens",64),("train",8),("valid",5),("tile",16),("eval_examples",2)):
        p.add_argument("--"+key.replace("_","-"),type=int,default=default)
    result=compare_routes(**vars(p.parse_args()))
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
