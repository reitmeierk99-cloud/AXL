"""Compare full-budget native training with saved AXL endpoints on the same runner."""
import json
from pathlib import Path
import sys

import torch
from torch_loop import train_inventory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from axl.authoring import resolved_initializers
from axl.cli import environment
from axl.compiler import Reader
from axl.corpus import read_corpora
from axl.dataset import bind_split, export_model, load
from axl.tool_tables import assess


def compare_arm(arm, directory, reader, program, source, env):
    recipe = reader.recipes[arm]
    # Refuse to compare a changed AXL recipe with the fixed native reference.
    settings = (recipe.batch_size, recipe.epochs, recipe.seed, recipe.optimizer,
                recipe.lr, recipe.beta1, recipe.beta2, recipe.epsilon, recipe.weight_decay)
    assert settings == (2, 13, 17, "adamw", 0.001, 0.9, 0.999, 1e-8, 0.0)
    study = json.loads((directory / "study.json").read_text())
    updates = study["trained_updates"]
    assert updates == 804
    raw, _, _ = read_corpora(source, recipe)
    loss = program[recipe.loss]
    split = bind_split(raw, loss, resolved_initializers(reader, loss), torch)
    weights = split.args["p"]
    visits = train_inventory(weights, split.args["tokens"], split.args["targets"], split.args["mask"])
    groups = study["development"][-1]["exposure"]
    assert visits == {key: sum(g[key] for g in groups.values()) for key in visits}

    axl_model = load(directory / study["last_model"], "axl-model-2")
    assert axl_model["step"] == updates
    saved = axl_model["parameters"]["p"]
    assert weights.keys() == saved.keys()
    max_delta = 0.0
    for name, weight in weights.items():
        reference = torch.tensor(saved[name]["data"], dtype=weight.dtype).reshape(saved[name]["shape"])
        assert weight.shape == reference.shape and weight.isfinite().all() and reference.isfinite().all()
        max_delta = max(max_delta, (weight.detach() - reference).abs().max().item())

    path = directory / "native.model.json"
    export_model(path, reader, loss, {"p": weights}, env, updates,
                 text_spec=reader.text_specs[recipe.text])
    native = assess(reader.tests["acceptance"], reader, program, path, torch, env)
    axl = json.loads((directory / "endpoint.json").read_text())
    def indexed(report):
        return {row["row"]: row for row in report["rows"]}
    left, right = indexed(axl), indexed(native)
    assert left.keys() == right.keys() and len(left) == len(axl["rows"]) == len(native["rows"]) == 32
    changed = [key for key in left if left[key]["passed"] != right[key]["passed"]]
    transcripts = [key for key in left if left[key].get("transcript") != right[key].get("transcript")]
    return {"updates": updates, **visits, "max_absolute_weight_difference": max_delta,
            "cases": len(left), "axl_passed": axl["passed_rows"], "native_passed": native["passed_rows"],
            "changed_verdicts": changed, "changed_transcripts": transcripts}


if __name__ == "__main__":
    results = Path(sys.argv[1])
    source = ROOT / "examples/inventory-spec/capabilities/project.axl"
    reader = Reader(source.read_text(), source)
    program = reader.compile()
    _, env = environment()
    report = {arm: compare_arm(arm, results / "run" / arm, reader, program, source, env)
              for arm in ("baseline", "candidate")}
    encoded = json.dumps(report, indent=2)
    (results / "native-comparison.json").write_text(encoded + "\n")
    print(encoded)
