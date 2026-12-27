"""A fixed-budget crossed-SKU transfer comparison, with no hidden Python model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil

from .inventory_order import axl, ROOT

PROJECT = ROOT / "examples/inventory-spec/recombination"
TRAIN_SKUS = ("A2", "A3", "B1", "B3", "C1", "C2")
HELD_OUT_SKUS = ("A1", "B2", "C3")
STEPS = 192


def rows():
    previous = ROOT / "examples/inventory-spec/ordering/train.jsonl"
    definitions = [row for row in map(json.loads, previous.read_text().splitlines())
                   if "call" not in row]
    lookups = [dict(user=f"Stock {sku}?", call={"lookup_stock":{"sku":sku}},
                    result=value, answer=f" answer {value}")
               for sku in TRAIN_SKUS for value in (0,8)]
    return definitions, lookups


def schedule(seed):
    rng = random.Random(seed)
    definitions, lookups = rows()

    def batches(task):
        for _ in range(STEPS // len(task)):
            shuffled = rng.sample(task, len(task))
            for j in range(0, len(task), 2):
                yield shuffled[j:j+2]

    return [row for a,b in zip(batches(definitions), batches(lookups), strict=True)
            for row in a+b]


def run(out, seed):
    folder = out / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    model_dir = folder / "tool-training"
    model_dir.mkdir()
    shutil.copyfile(PROJECT.parent / "tool-training/model.axl", model_dir / "model.axl")
    src = folder / "recombination"
    src.mkdir()
    project = src / "project.axl"
    shutil.copyfile(PROJECT / "project.axl", project)
    training = schedule(seed)
    corpus = "".join(json.dumps(row, separators=(",",":")) + "\n" for row in training)
    (src / "train.jsonl").write_bytes(corpus.encode())
    model = folder / "step-192.model.json"
    fit = axl("build",project,"--recipe","crossed","--max-steps",STEPS,"--model-out",model,"--trace-updates")
    if fit["model_step"] != STEPS or fit["sampler"] != "sequential-v1" or fit["training_rows"] != len(training):
        raise RuntimeError("Unexpected fixed-budget schedule.")
    expected = [dict(step=i,lr=0.001,rows=2) for i in range(1,STEPS+1)]
    if fit["updates"] != expected:
        raise RuntimeError("Unexpected optimizer updates.")
    result = axl("test",project,"--case","crossed_sku","--model",model,evaluation=True)
    case, = result["tests"]
    if case.get("model_step") != STEPS or case.get("total_rows") != 26:
        raise RuntimeError(f"Unexpected evaluation output: {case.get('error')}")
    result["source"] = "recombination/project.axl"
    (folder / "test-192.json").write_text(json.dumps(result,separators=(",",":"))+"\n")
    counts = Counter((r["call"]["lookup_stock"]["sku"],r["result"]) for r in training if "call" in r)
    definitions = Counter(r["user"] for r in training if "call" not in r)
    receipt = dict(seed=seed, model_step=STEPS, corpus_sha256=hashlib.sha256(corpus.encode()).hexdigest(),
                   source_digest=result["source_digest"], model_digest=case["model_digest"],
                   environment=result["environment"], coverage=case["coverage"],
                   definitions=definitions, lookup_exposures=[dict(sku=sku,value=v,visits=n)
                        for (sku,v),n in sorted(counts.items())])
    (folder / "run.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",choices=(17,29),type=int,nargs="+",default=[17,29])
    opt = parser.parse_args()
    for seed in opt.seed:
        result = run(opt.output.resolve(),seed)
        print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
