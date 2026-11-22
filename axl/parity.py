"""Replay independently produced f64 outputs against an imported model."""
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .dataset import bind_model_payload, load
from .ir import Fault, Function, Record
from .runtime import execute, tensor


@dataclass(frozen=True)
class ParityCase:
    name: str
    entry: Function
    model: str
    reference: str
    atol: float
    rtol: float
    offset: int
    adapter: str | None = None


def parse_reference(reader, name, entry, model, offset, adapter=None):
    from .testing import number, string
    reference = string(reader)
    reader.take("compare")
    reader.take("logits")
    if not model or not reference or not isinstance(entry.result, tuple) or not any(
            isinstance(t, Record) for t in entry.params.values()):
        raise Fault("E-REFERENCE", "Choose an imported model, a reference file and an f64 tensor entry.")
    tolerances = {}
    while reader.token in ("rtol", "atol"):
        key = reader.token
        reader.take(key)
        value = number(reader)
        if key in tolerances or value < 0:
            raise Fault("E-TOLERANCE", "Reference tolerances must be unique and nonnegative.")
        tolerances[key] = value
    if not tolerances:
        raise Fault("E-TOLERANCE", "Specify atol or rtol explicitly.")
    reader.take("}")
    return ParityCase(name, entry, model, reference, tolerances.get("atol", 0.), tolerances.get("rtol", 0.), offset,adapter)


def run_reference(case, reader, program, torch, env, item):
    from .testing import compare
    folder = Path(reader.filename).parent
    raw = (folder / case.reference).read_bytes()
    reference = json.loads(raw)
    if (not isinstance(reference, dict) or reference.get("format") != "axl-reference-1"
            or reference.get("entry") != case.entry.name or not isinstance(reference.get("cases"), list)
            or not reference["cases"]):
        raise Fault("E-REFERENCE", "Expected a nonempty axl-reference-1 fixture for this entry.")
    model = load(folder / case.model, "axl-model-2")
    adapter = load(folder / case.adapter,"axl-adapter-1") if case.adapter is not None else None
    origin = model.get("origin")
    source_hash = origin.get("file_sha256") if isinstance(origin, dict) else None
    if (not isinstance(source_hash, str) or not re.fullmatch("[0-9a-f]{64}", source_hash)
            or source_hash != reference.get("source_sha256")):
        raise Fault("E-REFERENCE-ORIGIN", "Reference and imported model identify different source checkpoints.",
                    expected=source_hash, actual=reference.get("source_sha256"))
    item.update(reference=case.reference, reference_sha256=hashlib.sha256(raw).hexdigest())
    seen = set()
    elements = 0
    maximum = 0.
    detail = dict(expression="compare logits", comparison="~=", atol=case.atol, rtol=case.rtol)
    ins = SimpleNamespace(offset=case.offset, detail=detail)
    with torch.inference_mode():
        for row in reference["cases"]:
            if (not isinstance(row, dict) or row.keys() != {"id", "inputs", "logits"}
                    or not isinstance(row["id"], str) or not row["id"] or row["id"] in seen):
                raise Fault("E-REFERENCE", "Each case needs a unique ID, inputs and logits.")
            seen.add(row["id"])
            args, _, _ = bind_model_payload(model, row["inputs"], reader, case.entry, torch, env,
                                            evidence=item if len(seen) == 1 else None,adapter=adapter)
            expected = tensor(row["logits"], torch)
            if not expected.numel():
                raise Fault("E-REFERENCE", "Reference logits must contain at least one value.", case=row["id"])
            actual = execute(program, case.entry, args, torch, reader)
            check = compare(actual, expected, ins, reader, case.name, torch)
            if not check["passed"]:
                if "index" in check:
                    error = abs(check["actual"] - check["expected"])
                    bound = case.atol + case.rtol * abs(check["expected"])
                    check.update(abs_error=error if math.isfinite(error) else "overflow",
                                 allowed_error=bound if math.isfinite(bound) else "overflow")
                return dict(check, case=row["id"], note=f"Reference case {row['id']}")
            elements += expected.numel()
            maximum = max(maximum, (actual - expected).abs().max().item())
    return dict(check, cases=len(seen), elements=elements, max_abs_error=maximum if math.isfinite(maximum) else "overflow",
                note=f"{len(seen)} cases, {elements} logits, maximum absolute error {maximum:.5g}")
