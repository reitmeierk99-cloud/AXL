"""AXL publication suites, including candidate-only decoding in a fresh interpreter."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess
import sys

from .behavior import first_difference
from .cli import digest
from .compiler import Reader
from .dataset import load, model_roots
from .generation import prepare
from .ir import Fault
from .runtime import bind
from .testing import literal, string


@dataclass(frozen=True)
class Suite:
    generation: str
    logits: dict
    prompts: dict


def parse_suite(reader):
    name = reader.name()
    reader.take("for")
    reader.take("generation")
    policy = reader.name()
    if name in reader.suites or policy not in reader.generations:
        raise Fault("E-SUITE","Choose a unique suite name and a preceding generation policy.")
    fn = reader.functions[reader.generations[policy].entry]
    input_fn = replace(fn,params={n:t for n,t in fn.params.items() if n not in model_roots(fn)})
    reader.take("{")
    logits,prompts = {},{}
    while not reader.accept("}"):
        kind,label = reader.name(),reader.name()
        if label in logits or label in prompts:
            raise Fault("E-SUITE","Duplicate verification case.",case=label)
        if kind=="logits":
            inputs = literal(reader,preserve_integers=True)
            bind(input_fn,inputs)
            logits[label] = inputs
        elif kind=="generate":
            prompts[label] = string(reader)
        else:
            raise Fault("E-SUITE","Expected logits or generate.",actual=kind)
    if not logits and not prompts:
        raise Fault("E-SUITE","Declare at least one verification case.")
    reader.suites[name] = Suite(policy,logits,prompts)


def decode(reader,spec,path,payload,torch,env,adapter=None):
    generate,_ = prepare(spec.generation,reader.generations[spec.generation],path,reader,reader.functions,
                         torch,env,payload=payload,adapter=adapter)
    rows = {}
    for label,prompt in spec.prompts.items():
        try:
            result = generate(prompt)
        except Fault as exc:
            exc.data["case"] = label
            raise
        rows[label] = [result["generated_ids"],result["stop_reason"]]
    return rows


def fresh_decode(reader,name,path,model_digest,env):
    request = dict(source=str(Path(reader.filename).resolve()),source_digest=reader.source_digest(),suite=name,
                   candidate=str(path.resolve()),model_digest=model_digest,environment=env)
    proc = subprocess.run([sys.executable,"-m","axl.publication"],input=json.dumps(request),
                          capture_output=True,text=True)
    if proc.returncode:
        try:
            detail = json.loads(proc.stderr)
        except ValueError:
            detail = {"message":proc.stderr[-1000:]}
        raise Fault("E-SUITE-RELOAD","Fresh-process generation failed.",suite=name,case=detail.get("case"),detail=detail)
    return json.loads(proc.stdout)


def verify_suite(name,reader,fn,base,adapter,merged,path,torch,env):
    from .merge import verify_merge
    spec = reader.suites[name]
    elements = 0
    for label,inputs in spec.logits.items():
        try:
            elements += verify_merge(inputs,reader,fn,base,adapter,merged,torch,env)["elements"]
        except Fault as exc:
            exc.data.update(suite=name,case=label)
            raise
    decisions = 0
    if spec.prompts:
        expected = decode(reader,spec,path,base,torch,env,adapter)
        actual = fresh_decode(reader,name,path,digest(merged),env)
        for label,(tokens,stop) in expected.items():
            observed,reason = actual[label]
            diff = first_difference(tokens,observed)
            if diff or reason!=stop:
                raise Fault("E-MERGE-PARITY","Standalone generation differs from the attached adapter.",
                            suite=name,case=label,first_difference=diff,expected_stop=stop,actual_stop=reason)
            decisions += len(tokens)
    return dict(suite=name,exact=True,logit_cases=len(spec.logits),elements=elements,
                max_abs_error=0. if elements else None,generation_cases=len(spec.prompts),
                token_decisions=decisions,fresh_process=bool(spec.prompts))


def worker():
    from .runtime import load_torch
    import platform
    request = json.load(sys.stdin)
    source,path = Path(request["source"]),Path(request["candidate"])
    reader = Reader(source.read_text(encoding="utf-8-sig"),source)
    reader.compile()
    payload = load(path,"axl-model-2")
    torch = load_torch()
    torch.set_num_threads(1)
    from .cli import environment
    _,env = environment()
    if (reader.source_digest()!=request["source_digest"] or digest(payload)!=request["model_digest"]
            or env!=request["environment"]):
        raise Fault("E-SUITE-RELOAD","Candidate, source or runtime changed during verification.")
    return decode(reader,reader.suites[request["suite"]],path,payload,torch,env)


if __name__=="__main__":
    try:
        print(json.dumps(worker()))
    except Fault as exc:
        print(json.dumps(exc.data),file=sys.stderr)
        sys.exit(1)
