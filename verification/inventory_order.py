"""Compare task ordering with identical within-task minibatches and fixed weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "examples/inventory-spec/ordering"
ARMS = ("alternate-DL", "alternate-LD", "block-DL", "block-LD")
STEPS = (48, 96, 192)


def schedule(rows, seed, arm):
    rng = random.Random(seed)
    tasks = {}
    for task, lookup in (("D", False), ("L", True)):
        ids = [i for i, row in enumerate(rows) if ("call" in row) == lookup]
        if len(ids) != 4:
            raise ValueError("Expected four rows of each task.")
        batches = []
        for _ in range(24):
            shuffled = rng.sample(ids, len(ids))
            batches.extend((shuffled[:2], shuffled[2:]))
        tasks[task] = batches
    mode, order = arm.split("-")
    first, second = (tasks[t] for t in order)
    if mode == "alternate":
        return [batch for pair in zip(first, second, strict=True) for batch in pair]
    if mode == "block":
        return first + second
    raise ValueError(f"Unknown schedule: {arm}")


def axl(*args, evaluation=False):
    proc = subprocess.run([sys.executable, "-m", "axl", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode not in ((0, 1) if evaluation else (0,)):
        raise RuntimeError(proc.stderr or proc.stdout)
    result = json.loads(proc.stdout)
    if evaluation and ("tests" not in result or proc.returncode != int(not result["passed"])):
        raise RuntimeError(proc.stderr or proc.stdout)
    return result


def run(out, seed, arm):
    rows = [json.loads(line) for line in (PROJECT / "train.jsonl").read_text().splitlines()]
    batches = schedule(rows, seed, arm)
    folder = out / f"seed-{seed}" / arm
    folder.mkdir(parents=True, exist_ok=False)
    # Preserve the relative import emitted by the normal AXL source.
    model_dir = folder / "tool-training"
    model_dir.mkdir()
    shutil.copyfile(PROJECT.parent / "tool-training/model.axl", model_dir / "model.axl")
    src = folder / "ordering"
    src.mkdir()
    project = src / "project.axl"
    shutil.copyfile(PROJECT / "project.axl", project)
    corpus = "".join(json.dumps(rows[i], separators=(",", ":")) + "\n" for batch in batches for i in batch)
    (src / "train.jsonl").write_bytes(corpus.encode())
    receipt = dict(seed=seed, arm=arm, corpus_sha256=hashlib.sha256(corpus.encode()).hexdigest(),
                   epoch_minibatches=batches, checkpoints=[])
    for step in STEPS:
        model = folder / f"step-{step}.model.json"
        # Fresh deterministic prefixes avoid perturbing AdamW state at evaluation boundaries.
        fit = axl("build", project, "--recipe", "ordered", "--max-steps", step, "--model-out", model,
                  "--trace-updates")
        if (fit["model_step"] != step or fit["sampler"] != "sequential-v1" or fit["training_rows"] != 192
                or fit["updates"] != [dict(step=i, lr=0.001, rows=2) for i in range(1, step+1)]):
            raise RuntimeError("Unexpected update schedule.")
        result = axl("test", project, "--case", "ordering", "--model", model, evaluation=True)
        case, = result["tests"]
        if case.get("model_step") != step or case.get("total_rows") != 14:
            raise RuntimeError(f"Invalid reload report: {case.get('error')}")
        result["source"] = "ordering/project.axl"
        (folder / f"test-{step}.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        counts = Counter(i for batch in (batches * 2)[:step] for i in batch)
        receipt["checkpoints"].append(dict(step=step, visits=[counts[i] for i in range(8)],
            model_digest=case["model_digest"], case_id=case["case_id"], coverage=case["coverage"]))
        receipt.update(environment=result["environment"], source_digest=result["source_digest"])
    (folder / "run.json").write_text(json.dumps(receipt, separators=(",", ":")) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=(17, 29), nargs="+", default=[17, 29])
    parser.add_argument("--arm", choices=ARMS, nargs="+", default=ARMS)
    opt = parser.parse_args()
    for seed in opt.seed:
        for arm in opt.arm:
            receipt = run(opt.output.resolve(), seed, arm)
            print(seed, arm, receipt["checkpoints"][-1]["coverage"], flush=True)


if __name__ == "__main__":
    main()
