"""Trace inventory definition answers from an independently reloaded AXL model."""
import argparse
import json
from pathlib import Path

from axl.cli import environment
from axl.compiler import Reader
from axl.conversation_tables import examples
from axl.corpus import windows
from axl.dataset import bind_model_payload, load
from axl.generation import prepare
from axl.runtime import execute
from axl.tool_objective import conversation

PROJECT = Path(__file__).resolve().parents[1] / "examples/inventory-spec/definitions/project.axl"


def compare_tokens(expected, actual):
    """Return the one-based first divergence, including short or extra generations."""
    for i, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            return i + 1
    if len(expected) != len(actual):
        return min(len(expected), len(actual)) + 1
    return None


def trace(model):
    reader = Reader(PROJECT.read_text(), PROJECT)
    program = reader.compile()
    recipe = reader.recipes["seed17"]
    gen = reader.generations["reply"]
    spec = gen.spec(reader)
    fn = program[gen.entry]
    torch, env = environment()
    payload = load(model, "axl-model-2")
    complete, meta = prepare("reply", gen, model, reader, program, torch, env, payload=payload)
    args, _, _ = bind_model_payload(payload, {"tokens": [[spec.bos]]}, reader, fn, torch, env,
                                    text_spec=spec, require_text=True)
    slot = list(fn.params).index("tokens")
    eligible = torch.tensor(spec.eligible(), dtype=torch.int64)
    cases = {"known": recipe.turn_tables["corpus"]["groups"], "development": reader.tests["transfer"].groups}
    report = dict(environment=env, model_digest=meta["model_digest"], step=meta["model_step"],
                  training_source_digest=payload["source"], trace_source_digest=reader.source_digest(),
                  eos=spec.eos, rows=[])
    with torch.inference_mode():
        for split, groups in cases.items():
            for _, row in examples(groups, *recipe.objective):
                prompt, answer = row["user"], row["answer"]
                line = conversation(row, recipe.objective, spec.context)
                batch = windows([line], spec.context, spec)["inputs"]
                positions = [i for i, flag in enumerate(batch["mask"][0]) if flag]
                expected = [batch["targets"][0][i] for i in positions]
                if expected != [*spec.encode(answer), spec.eos]:
                    raise ValueError("The loss mask does not match the expected answer and EOS.")
                padded = torch.tensor(batch["tokens"], dtype=torch.int64)
                args[slot] = padded
                teacher = execute(program, fn, args, torch, reader)[0]
                free = complete(prompt)
                steps = []
                max_delta = 0.
                for i, token in zip(positions, expected, strict=True):
                    args[slot] = padded[:, :i+1]
                    scores = execute(program, fn, args, torch, reader, last_only=True)[0, -1]
                    delta = (teacher[i] - scores).abs().max().item()
                    max_delta = max(delta, max_delta)
                    legal = scores[eligible]
                    steps.append(dict(expected=token, teacher=eligible[teacher[i, eligible].argmax()].item(),
                                      prefix=eligible[legal.argmax()].item(),
                                      expected_rank=1 + (legal > scores[token]).sum().item()))
                teacher_ids = [s["teacher"] for s in steps]
                prefix_ids = [s["prefix"] for s in steps]
                report["rows"].append(dict(split=split, prompt=prompt, expected_answer=answer,
                    steps=steps, generated_ids=free["generated_ids"], continuation=free["continuation"],
                    stop_reason=free["stop_reason"], max_logit_delta=max_delta,
                    first_teacher_error=compare_tokens(expected, teacher_ids),
                    first_free_error=compare_tokens(expected, free["generated_ids"]),
                    prefix_disagreements=sum(a != b for a, b in zip(teacher_ids, prefix_ids, strict=True))))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(args.model), separators=(",", ":"), allow_nan=False))
