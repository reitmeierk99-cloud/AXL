"""Named assertions about exact generated continuations and retention."""
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from .corpus import EOS, encode
from .dataset import load
from .generation import prepare
from .ir import Fault
from .testing import string


@dataclass(frozen=True)
class Behavior:
    generation: str
    cases: dict


def parse_behavior(reader):
    name = reader.name()
    reader.take("for")
    reader.take("generation")
    policy = reader.name()
    if name in reader.behaviors or policy not in reader.generations:
        raise Fault("E-BEHAVIOR","Choose a unique behavior name and a preceding generation policy.")
    reader.take("{")
    cases = {}
    while not reader.accept("}"):
        rule, label = reader.name(), reader.name()
        if rule not in ("pass","retain") or label in cases:
            raise Fault("E-BEHAVIOR","Each pass or retain assertion needs a unique case name.",case=label)
        reader.take("prompt")
        prompt = string(reader)
        reader.take("expect")
        cases[label] = dict(rule=rule,prompt=prompt,expected=string(reader))
    if not cases:
        raise Fault("E-BEHAVIOR","Declare at least one named assertion.")
    reader.behaviors[name] = Behavior(policy,cases)


def first_difference(expected,actual):
    return next((dict(offset=i,expected_id=e,actual_id=a)
                 for i,(e,a) in enumerate(zip_longest(expected,actual)) if e!=a),None)


def assess(name,artifact,reader,torch,env):
    spec = reader.behaviors[name]
    policy = reader.generations[spec.generation]
    base_path = policy.model_path(Path(reader.filename))
    base = load(base_path,"axl-model-2")
    baseline, meta = prepare(spec.generation,policy,base_path,reader,reader.functions,torch,env,payload=base)
    candidate = artifact.read()
    if artifact.kind == "adapter":
        adapted,_ = prepare(spec.generation,policy,base_path,reader,reader.functions,torch,env,payload=base,adapter=candidate)
    else:
        if candidate.get("lineage",{}).get("parent_digest")!=meta["model_digest"]:
            raise Fault("E-LINEAGE","Behavior comparison requires a direct child of the declared baseline.")
        adapted,_ = prepare(spec.generation,policy,artifact.path,reader,reader.functions,torch,env,payload=candidate)
    cases = {}
    for label,case in spec.cases.items():
        text = policy.spec(reader)
        target = [*text.encode(case["expected"]),text.eos]
        before, after = [first_difference(target,generate(case["prompt"])["generated_ids"])
                         for generate in (baseline,adapted)]
        passed = after is None and (case["rule"]=="pass" or before is None)
        row = dict(rule=case["rule"],passed=passed,parent_correct=before is None,candidate_correct=after is None)
        if not passed:
            side = "parent" if case["rule"]=="retain" and before is not None else "candidate"
            row.update(side=side,prompt=case["prompt"],first_difference=before if side=="parent" else after)
        cases[label] = row
    return dict(behavior=name,base_digest=meta["model_digest"],candidate_digest=artifact.digest,
                passed=all(c["passed"] for c in cases.values()),cases=cases)
