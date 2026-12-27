"""Preregistered 6x6 SKU study: fixed split, crossed init/order seeds."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

from .inventory_order import axl, ROOT

PROJECT = ROOT / "examples/inventory-spec/balanced-grid"
LETTERS = "KLMNOP"
DIGITS = "123456"
STEPS = 216
INIT_OFFSETS = (0, 1000)
ORDER_SEEDS = (17, 29, 43)
ROTATION = 0


def partition(k):
    if k not in range(6):
        raise ValueError("Rotation must be an integer in 0..5.")
    splits = [[], [], []]
    for i, letter in enumerate(LETTERS):
        for j, digit in enumerate(DIGITS):
            offset = (j-i-k) % 6
            splits[0 if offset < 3 else 1 if offset == 3 else 2].append(letter+digit)
    return tuple(tuple(s) for s in splits)


def schedule(seed):
    rng = random.Random(seed)
    previous = ROOT / "examples/inventory-spec/ordering/train.jsonl"
    definitions = [row for row in map(json.loads, previous.read_text().splitlines())
                   if "call" not in row]
    lookups = [dict(user=f"Stock {sku}?", call={"lookup_stock":{"sku":sku}},
                    result=value, answer=f" answer {value}")
               for sku in partition(ROTATION)[0] for value in (0,8)]
    def batches(task):
        if STEPS % len(task) != 0:
            raise RuntimeError("Budget is not divisible by population size.")
        for _ in range(STEPS // len(task)):
            shuffled = rng.sample(task, len(task))
            for j in range(0, len(task), 2):
                yield shuffled[j:j+2]
    return [row for a,b in zip(batches(definitions), batches(lookups), strict=True)
            for row in a+b]


def initialized_model(offset):
    if offset not in INIT_OFFSETS:
        raise ValueError("Not a preregistered initialization.")
    original = (PROJECT.parent / "tool-training/model.axl").read_text()
    text,n = re.subn(r"xavier_uniform\((\d+)\)",
                     lambda m:f"xavier_uniform({int(m[1])+offset})",original)
    if n != 8:
        raise RuntimeError("Unexpected model initializers.")
    return text


def _actual_ok(row):
    run = row.get("transcript") or {}
    outcome = run.get("outcome")
    reply = run.get("reply")
    if not outcome or not reply:
        return False
    expected = f" answer {outcome['value']}" if outcome["kind"] == "result" else " answer unknown"
    return bool(reply["utf8_valid"] and reply["stop_reason"] == "eos"
                and reply["continuation"] == expected)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        for tag in row["tags"]:
            grouped[tag].append(row)
    report = {}
    def counts(values):
        return dict(correct=sum(bool(v) for v in values),total=len(values))
    for tag,pop in grouped.items():
        calls = [r for r in pop if r.get("expected_call") is not None]
        pairs = defaultdict(list)
        for row in calls:
            pairs[row["row"].rsplit("/",1)[0]].append(row)
        report[tag] = dict(rows=counts([r["passed"] for r in pop]),
                           pairs=counts([all(r["passed"] for r in p) for p in pairs.values()]),
                           tool_choice=counts([r.get("tool_choice_ok") for r in pop]),
                           arguments=counts([r.get("arguments_ok") for r in calls]),
                           answer_given_expected=counts([r.get("answer_given_result_ok") for r in pop]),
                           actual_tool_reply=counts([_actual_ok(r) for r in calls]))
    return report


def fixture_control():
    """Independent literal parser/fixture control, not a learned model."""
    from axl.tool_execution import Fixture
    from axl.tool_tables import score
    sig = {"lookup_stock":{"arguments":{"sku":"string"},"result":"i64","errors":["unknown_sku"]}}
    fixture = Fixture("lookup_stock",{},"unknown_sku")
    group = dict(prompt="Stock {arg.sku}?",expect=" answer {result}")
    def literal(wrong):
        def complete(prompt,until=None):
            if until:
                match = re.fullmatch(r"Stock ([K-P][1-6])\?",prompt)
                if not match:
                    raise ValueError("Unsupported literal-control prompt.")
                continuation = " call lookup_stock(" + ("L2" if wrong else match[1]) + ")"
            else:
                continuation = " answer unknown" if prompt.endswith(" error unknown_sku") else " answer 8"
            return dict(prompt=prompt,continuation=continuation,utf8_valid=True,
                        stop_reason="call" if until else "eos",generated_ids=list(continuation.encode()))
        return complete
    return tuple(score(literal(w),fixture,sig,group,("K1",),("result",8)) for w in (False,True))


def validate_tokenizer(project):
    examples = ["Stock K1?", " call lookup_stock(K1)", "Stock P6?", " call lookup_stock(P6)"]
    evidence = []
    for text in examples:
        r = axl("tokenize",project,"--case","stock_bytes","--text",text)
        if r["ids"] != list(text.encode("utf-8")) or r["contract"]["tokenizer"] != "utf8_bytes":
            raise RuntimeError("Unexpected tokenizer factorization.")
        evidence.append(dict(text=text,ids=r["ids"],contract_sha256=r["contract"]["sha256"]))
    return evidence


def run(out, init, seed):
    folder = out / f"init-{init}-order-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    model_dir = folder / "tool-training"
    model_dir.mkdir()
    model_text = initialized_model(init)
    (model_dir / "model.axl").write_text(model_text,encoding="utf-8")
    src = folder / "balanced-grid"
    src.mkdir()
    project = src / "project.axl"
    shutil.copyfile(PROJECT / "project.axl",project)
    training = schedule(seed)
    corpus = "".join(json.dumps(row,separators=(",",":"))+"\n" for row in training)
    (src / "train.jsonl").write_bytes(corpus.encode())
    tokenizer = validate_tokenizer(project)
    model = folder / "step-216.model.json"
    fit = axl("build",project,"--recipe","crossed_grid","--max-steps",STEPS,"--model-out",model,"--trace-updates")
    if fit["model_step"] != STEPS or fit["sampler"] != "sequential-v1" or fit["training_rows"] != len(training):
        raise RuntimeError("Unexpected fixed-budget schedule.")
    expected = [dict(step=i,lr=0.001,rows=2) for i in range(1,STEPS+1)]
    if fit["updates"] != expected:
        raise RuntimeError("Unexpected optimizer updates.")
    reports = {}
    for name, total in (("grid_development",24),("grid_transfer",128)):
        result = axl("test",project,"--case",name,"--model",model,evaluation=True)
        case, = result["tests"]
        if case.get("model_step") != STEPS or case.get("total_rows") != total:
            raise RuntimeError(f"Unexpected evaluation output: {case.get('error')}")
        result["source"] = "balanced-grid/project.axl"
        (folder/f"{name}.json").write_text(json.dumps(result,separators=(",",":"))+"\n")
        reports[name] = dict(source_digest=result["source_digest"],model_digest=case["model_digest"],
                             environment=result["environment"],metrics=summarize(case["rows"]))
    if reports["grid_transfer"]["model_digest"] != reports["grid_development"]["model_digest"]:
        raise RuntimeError("Evaluation model identity differs.")
    control = fixture_control()
    with model.open("rb") as weights:
        weight_digest = hashlib.file_digest(weights,"sha256").hexdigest()
    receipt = dict(init_offset=init,order_seed=seed,model_step=STEPS,rotation=ROTATION,
                   corpus_sha256=hashlib.sha256(corpus.encode()).hexdigest(),
                   model_source_sha256=hashlib.sha256(model_text.encode()).hexdigest(),
                   model_file_sha256=weight_digest,
                   tokenizer=tokenizer,fixture_control=dict(correct=control[0]["passed"],
                       wrong_sku_rejected=not control[1]["passed"]),
                   reports=reports)
    (folder/"run.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--init",choices=INIT_OFFSETS,type=int,nargs="+",default=list(INIT_OFFSETS))
    parser.add_argument("--seed",choices=ORDER_SEEDS,type=int,nargs="+",default=list(ORDER_SEEDS))
    opt = parser.parse_args()
    for init in opt.init:
        for seed in opt.seed:
            result = run(opt.output.resolve(),init,seed)
            print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
