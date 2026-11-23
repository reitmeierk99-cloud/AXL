"""Run literal numeric result assertions on the backend that produced the weights."""
from pathlib import Path
from types import SimpleNamespace

from .dataset import read_json, split_inputs
from .ir import Fault, IndexTensor, Record
from .portable import run_inputs
from .portable_recipe import ENV, saved_inputs
from .reference import compute, coordinates
from .testing import Case
from .verification import require_close


def check_values(actual, expected, ins, reader, case):
    check = dict(ins.detail, location=dict(reader.location(ins.offset), definition=case.name))
    if actual.shape != expected.shape:
        return dict(check, passed=False, code="E-ASSERT-SHAPE",
                    actual_shape=list(actual.shape), expected_shape=list(expected.shape))
    for i, (a, b) in enumerate(zip(actual.data, expected.data, strict=True)):
        if isinstance(ins.result, IndexTensor):
            if a.value == b.value:
                continue
            return dict(check, passed=False, code="E-ASSERT", index=coordinates(i, actual.shape),
                        actual=a.value, expected=b.value)
        try:
            require_close(b.value, a.value, check["atol"], check["rtol"], {}, [], case.name)
        except Fault:
            return dict(check, passed=False, code="E-ASSERT", index=coordinates(i, actual.shape),
                        actual=a.value, expected=b.value)
    return dict(check, passed=True)


def run_cases(reader, program, selected, model=None):
    if not reader.tests or (selected is not None and selected not in reader.tests):
        raise Fault("E-TEST", "Choose a declared test.", expected=list(reader.tests))
    results = []
    root = Path(reader.filename).parent
    for name, case in reader.tests.items():
        if selected is not None and name != selected:
            continue
        item = dict(name=name, entry=case.entry.name, assertions=[], passed=False)
        results.append(item)
        try:
            if not isinstance(case, Case) or case.corpus:
                raise Fault("E-CAPABILITY", "Choose a numeric result assertion on stdlib-cpu.")
            if model and not any(isinstance(t, Record) for t in case.entry.params.values()):
                raise Fault('E-USAGE', 'Choose a numeric test with model parameters for --model.')
            inputs = read_json(root / case.fixture) if case.fixture else case.inputs
            if case.split:
                inputs = split_inputs(inputs, case.entry)
            if model or case.model:
                inputs, item["model_step"] = saved_inputs(model or root / case.model, reader, case.entry, inputs)
            opts = SimpleNamespace(action="run", entry=case.entry.name)
            result = run_inputs(opts, reader, program, inputs, return_array=True)
            slots = [result]
            for ins in case.body.code:
                if (ins.op.startswith("constant:") or ins.op == "literal:tensor") and len(ins.result or ()) <= 2:
                    slots.append(compute(ins, [], [], {}))
                elif (ins.op == "check:assert" and ins.operands[0] == 0 and ins.operands[1] > 0
                      and ins.detail["comparison"] in ("==", "~=") and "through" not in ins.detail):
                    item["assertions"].append(check_values(result, slots[ins.operands[1]], ins, reader, case))
                    slots.append(None)
                else:
                    raise Fault("E-CAPABILITY", "Use assert result == literal or assert result ~= literal "
                                "with a tolerance on stdlib-cpu.", location=reader.location(ins.offset))
            item["passed"] = all(check["passed"] for check in item["assertions"])
        except Fault as exc:
            item["error"] = dict(exc.data)
            item["error"].setdefault("location", dict(reader.location(case.offset), definition=name))
    return dict(format="axl-test-1", source=reader.filename, source_digest=reader.source_digest(),
                environment=ENV, passed=all(item["passed"] for item in results), tests=results)
