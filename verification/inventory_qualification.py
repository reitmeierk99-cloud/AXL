"""Train the two registered seeds and qualify both saved models together."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from axl.compiler import Reader
from axl.conversation_tables import examples
from axl.dataset import model_roots
from axl.identity import Graph

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "examples/inventory-spec/qualification/project.axl"
SEALED = PROJECT.with_name("sealed.axl")
SEEN = PROJECT.with_name("seen.axl")
SEAL_SHA256 = "58308b281e4eb0576a211f31af5017c04bc730f0b9ebd128ddd49cc040535993"
SEEDS = (17, 29)


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def compile_project(path):
    reader = Reader(path.read_text(encoding="utf-8"), path)
    reader.compile()
    return reader


def preflight():
    # Normalize checkout line endings so the frozen file also works on Windows.
    seal = hashlib.sha256(SEALED.read_text(encoding="utf-8").encode()).hexdigest()
    if seal != SEAL_SHA256:
        raise ValueError("The frozen acceptance source has changed.")
    train, sealed, seen = map(compile_project, (PROJECT, SEALED, SEEN))
    roots = model_roots(train.functions["InventoryLM.forward"])
    contract = Graph(train).contract(roots)
    if any(Graph(reader).contract(roots) != contract for reader in (sealed, seen)):
        raise ValueError("Evaluation sources must bind the same saved model.")
    reference = compile_project(PROJECT.parent.parent / "capabilities/project.axl")
    if Graph(train).cases["acceptance"] != Graph(reference).cases["acceptance"]:
        raise ValueError("The historical regression suite has changed.")
    tool = "lookup_stock"
    signature = train.tool_contracts[tool]
    seen_rows = [row for _, row in examples(seen.tests["seen"].groups, tool, signature)]
    reserved = list(examples(sealed.tests["sealed"].groups, tool, signature))
    prompts = {row["user"] for _, row in reserved}
    skus = {row["call"][tool]["sku"] for _, row in reserved if "call" in row}
    doubles = {row["result"] for _, row in reserved if row.get("result", 0) >= 10}
    for seed in SEEDS:
        recipe = train.recipes[f"seed{seed}"]
        if recipe.seed != seed:
            raise ValueError(f"Sampler seed mismatch for {seed}.")
        corpus = recipe.turn_tables["corpus"]["groups"]
        known = {json.dumps(row, sort_keys=True) for _, row in examples(corpus, tool, signature)}
        if any(json.dumps(row, sort_keys=True) not in known for row in seen_rows):
            raise ValueError("The seen-example diagnostic contains an unseen intervention.")
        tables = [table["groups"] for table in recipe.turn_tables.values()]
        tables.extend(case.groups for case in train.tests.values())
        for groups in tables:
            for group, row in examples(groups, tool, signature):
                sku = row.get("call", {}).get(tool, {}).get("sku")
                if (row["user"] in prompts or sku in skus or row.get("result") in doubles
                        or group.get("wording") == "on_hand"):
                    raise ValueError(f"Acceptance overlap in {group['name']}: {row['user']}")
    return train, sealed


def axl(*args):
    run = subprocess.run([sys.executable, "-m", "axl", *map(str, args)],
                         cwd=ROOT, capture_output=True, text=True)
    if run.returncode not in (0, 1):
        raise RuntimeError(run.stderr or run.stdout)
    report = json.loads(run.stdout)
    if "passed" not in report or run.returncode != int(not report["passed"]):
        raise RuntimeError(str(report))
    return report


def qualify(out, train, sealed):
    receipt = dict(source_digest=train.source_digest(), sealed_source_digest=sealed.source_digest(),
                   sealed_case_id=Graph(sealed).cases["sealed"], sealed_sha256=SEAL_SHA256,
                   seeds={}, status="development_failed", sealed_opened=False)
    models = {}
    for seed in SEEDS:
        folder = out / f"seed-{seed}"
        study = json.loads((folder / "study.json").read_text())
        if study["source_digest"] != train.source_digest() or study["study"] != f"qualify{seed}":
            raise ValueError(f"Study/source mismatch for seed {seed}.")
        eligible = [check for check in study["development"] if check["qualifies"]]
        step = study["selected_step"]
        if step != (eligible[0]["step"] if eligible else None):
            raise ValueError(f"Selection mismatch for seed {seed}.")
        endpoint = study["development"][-1]
        entry = dict(selected_step=step, endpoint_development=endpoint["metrics"]["end_to_end"],
                     endpoint_model_digest=endpoint["model_digest"],
                     environment=study["environment"], regression=None)
        receipt["seeds"][str(seed)] = entry
        if step is None:
            continue
        model = folder / study["selected_model"]
        entry["model_digest"] = eligible[0]["model_digest"]
        if study["final"]["model_digest"] != entry["model_digest"]:
            raise ValueError("Regression evaluated another model.")
        entry["regression"] = study["final"]["metrics"]["end_to_end"]
        if study["final"]["passed"]:
            models[seed] = model
            entry["file_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()

    if len(models) != len(SEEDS):
        if all(entry["selected_step"] is not None for entry in receipt["seeds"].values()):
            receipt["status"] = "regression_failed"
        write(out / "qualification.json", receipt)
        return receipt

    write(out / "locked-models.json", receipt["seeds"])
    receipt.update(status="sealed_in_progress", sealed_opened=True)
    write(out / "qualification.json", receipt)
    passed = []
    for seed, model in models.items():
        entry = receipt["seeds"][str(seed)]
        report = axl("test", SEALED, "--case", "sealed", "--model", model)
        write(out / f"seed-{seed}" / "sealed.json", report)
        case, = report["tests"]
        if (case.get("model_digest") != entry["model_digest"]
                or case["case_id"] != receipt["sealed_case_id"]
                or case["model_step"] != entry["selected_step"]
                or case["total_rows"] != 32):
            raise ValueError("Reloaded model or acceptance suite identity mismatch.")
        entry["sealed"] = case["metrics"]["end_to_end"]
        passed.append(case["passed"])
    receipt["status"] = "qualified" if all(passed) else "sealed_failed"
    write(out / "qualification.json", receipt)
    return receipt


def diagnose_endpoints(out, receipt):
    for seed in SEEDS:
        folder = out / f"seed-{seed}"
        study = json.loads((folder / "study.json").read_text())
        report = axl("test", SEEN, "--case", "seen", "--model", folder / study["last_model"])
        case, = report["tests"]
        if case.get("model_digest") != receipt["seeds"][str(seed)]["endpoint_model_digest"]:
            raise ValueError("Diagnostic could not reload the fixed-budget endpoint.")
        write(folder / "seen.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for transcripts and saved models")
    out = parser.parse_args().output.resolve()
    train, sealed = preflight()
    out.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        axl("study", PROJECT, "--case", f"qualify{seed}", "--keep-last", "--out", out / f"seed-{seed}")
    receipt = qualify(out, train, sealed)
    diagnose_endpoints(out, receipt)
    print(json.dumps(receipt, indent=2))
    return int(receipt["status"] != "qualified")


if __name__ == "__main__":
    sys.exit(main())
