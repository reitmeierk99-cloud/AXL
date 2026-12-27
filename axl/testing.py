"""Native test declarations, pure numeric assertions and bounded reports."""
from dataclasses import dataclass, replace
from fractions import Fraction
import json
import math
import platform
from pathlib import Path
import re

from .compiler import NUMBER
from .ir import Fault, Function, Record, IndexTensor, parameter_axes
from .runtime import bind, execute, gradients, load_torch


def string(reader):
    token = reader.token
    if not token.startswith('"') or len(token) < 2:
        raise Fault("E-TEST", "Expected a double-quoted string.")
    try:
        result = json.loads(token)
    except ValueError as exc:
        raise Fault("E-TEST", "Invalid string escape.") from exc
    reader.i += 1
    return result


def number(reader):
    if not re.fullmatch(NUMBER, reader.token):
        raise Fault("E-LITERAL", "Expected a finite numeric literal.")
    value = float(reader.token)
    if not math.isfinite(value):
        raise Fault("E-LITERAL", "Numeric literal exceeds finite f64.")
    reader.i += 1
    return value


def literal(reader, preserve_integers=False):
    if reader.accept("["):
        values = []
        if reader.token != "]":
            values.append(literal(reader,preserve_integers))
            while reader.accept(","):
                values.append(literal(reader,preserve_integers))
        reader.take("]")
        return values
    if reader.accept("{"):
        fields = {}
        while reader.token != "}":
            name = reader.name()
            reader.take(":")
            if name in fields:
                raise Fault("E-FIELDS", f"Repeated record field {name}.")
            fields[name] = literal(reader,preserve_integers)
            if not reader.accept(","):
                break
        reader.take("}")
        return fields
    if preserve_integers and re.fullmatch(r"-?[0-9]+",reader.token):
        result = int(reader.token)
        reader.i += 1
        return result
    return number(reader)


def gradient_path(reader):
    fn = reader.test_entry
    if fn.result not in (None, ()):
        raise Fault("E-LOSS", "grad requires a scalar or rank-zero test entry.")
    path = reader.name()
    if path not in fn.params:
        raise Fault("E-PARAM", f"Unknown gradient argument {path}.")
    typ = fn.params[path]
    while reader.accept("."):
        field = reader.name()
        path += "." + field
        if not isinstance(typ, Record) or field not in dict(typ.fields):
            raise Fault("E-PARAM", f"Unknown gradient leaf {path}.")
        typ = dict(typ.fields)[field]
    if isinstance(typ, Record):
        raise Fault("E-PARAM", f"Choose a numeric leaf under {path}.")
    if isinstance(typ,IndexTensor):
        raise Fault("E-GRAD-DTYPE",f"Integer leaf {path} has no gradient.")
    return path, typ


def gradient_leaf(reader, offset):
    path, typ = gradient_path(reader)
    reader.take(")")
    return reader.emit("test:grad", [], typ, offset, path)


def slice_indices(reader):
    def index():
        if reader.token.isascii() and reader.token.isdigit():
            value = int(reader.token)
            reader.i += 1
            return value
        return None
    result = []
    while True:
        first = index()
        if reader.accept(":"):
            result.append([first,index()])
        elif first is not None:
            result.append(first)
        else:
            raise Fault("E-SLICE","Expected a nonnegative index or start:stop range.")
        if not reader.accept(","):
            break
    reader.take("]")
    return result


def sliced_type(typ,indices):
    if typ is None or len(indices)>len(typ):
        raise Fault("E-SLICE","Too many indices for this tensor.")
    shape = []
    for axis,(extent,item) in enumerate(zip(typ,indices)):
        known = isinstance(extent,int)
        if isinstance(item,int):
            if known and item>=extent:
                raise Fault("E-SLICE","Index outside tensor.",axis=axis,actual=item,extent=extent)
            continue
        start,stop = item
        start = 0 if start is None else start
        if (stop is not None and stop<start) or (known and max(start,stop or 0)>extent):
            raise Fault("E-SLICE","Invalid half-open range.",axis=axis,actual=item,extent=extent)
        if stop is None and start==0:
            shape.append(extent)
        elif stop is None and not known:
            shape.append(f"$slice{axis}:{extent}-{start}")
        else:
            shape.append((extent if stop is None else stop)-start)
    shape.extend(typ[len(indices):])
    return IndexTensor(tuple(shape)) if isinstance(typ,IndexTensor) else tuple(shape)


def rerun_expression(reader,offset):
    fn = reader.test_entry
    overrides = {}
    types,values = {},{}
    while True:
        name = reader.name()
        if name not in fn.params or isinstance(fn.params[name],Record) or name in overrides:
            raise Fault("E-RERUN","Override a unique data argument of the test entry.",actual=name)
        typ = fn.params[name]
        indices = slice_indices(reader) if reader.accept("[") else None
        reader.take("=")
        value = literal(reader,isinstance(typ,IndexTensor))
        types[name] = typ if indices is None else sliced_type(typ,indices)
        values[name] = value
        overrides[name] = value if indices is None else {"$slice":indices,"value":value}
        if not reader.accept(","):
            break
    reader.take(")")
    bind(replace(fn,params=types),values)
    return reader.emit("test:rerun",[],fn.result,offset,overrides)


def verify_statement(reader):
    offset = reader.tokens[reader.i][1]
    reader.take("verify")
    each = reader.accept("each")
    reader.take("grad")
    reader.take("(")
    path, typ = gradient_path(reader)
    index = []
    if reader.accept("["):
        if each:
            raise Fault("E-GRAD-INDEX", "Use each with an entire numeric leaf.")
        if reader.token != "]":
            while True:
                if not re.fullmatch(r"[0-9]+",reader.token):
                    raise Fault("E-GRAD-INDEX", "A gradient coordinate requires nonnegative integer indices.")
                index.append(int(reader.token))
                reader.i += 1
                if not reader.accept(","):
                    break
        reader.take("]")
    if not each:
        shape = typ or ()
        if len(index) != len(shape) or any(isinstance(n,int) and i>=n for i,n in zip(index,shape)):
            raise Fault("E-GRAD-INDEX", f"Choose one valid coordinate of {path} or use verify each.",
                        parameter=path, coordinate=index, shape=list(shape))
    reader.take(")")
    reader.emit("test:verify", [0], reader.test_entry.result, offset,
                dict(path=path, index=None if each else index))


def assertion(reader):
    start = reader.tokens[reader.i][1]
    reader.take("assert")
    left = reader.expr()
    op = reader.token
    if op not in ("==", "~=", ">="):
        raise Fault("E-ASSERT", "Use ==, ~= with tolerances, or a scalar >= threshold.")
    reader.take(op)
    if isinstance(reader.types[left], IndexTensor) and reader.token == "[":
        from .runtime import check_indices, input_shape
        offset = reader.tokens[reader.i][1]
        value = literal(reader, preserve_integers=True)
        check_indices(value)
        shape = input_shape(value)
        if len(shape) > 2:
            raise Fault("E-RANK", "Tensor literals support at most two dimensions.")
        right = reader.emit("literal:tensor", [], IndexTensor(shape), offset, value)
    else:
        right = reader.expr()
    a, b = reader.types[left], reader.types[right]
    if op==">=" and (a not in (None,()) or b not in (None,())):
        raise Fault("E-TYPE","Threshold assertions require scalar values.")
    if isinstance(a,IndexTensor) != isinstance(b,IndexTensor) or isinstance(a,IndexTensor) and op != "==":
        raise Fault("E-TYPE","Integer assertions require exact equality between i64 tensors.")
    if isinstance(a, Record) or isinstance(b, Record) or (a is None) != (b is None):
        raise Fault("E-TYPE", "Compare two tensors or two scalars. Explicitly extract rank-zero tensors.")
    if a is not None and (len(a) != len(b) or any(isinstance(x, int) and isinstance(y, int) and x != y
                                                   for x,y in zip(a, b))):
        raise Fault("E-SHAPE", "Assertion operand shapes are incompatible.",
                    actual=[str(d) if not isinstance(d,(str,int)) else d for d in a],
                    expected=[str(d) if not isinstance(d,(str,int)) else d for d in b])
    prefix = {}
    if reader.accept("through"):
        if not isinstance(a,tuple) or len(a)!=3 or not re.fullmatch(r"[0-9]+",reader.token):
            raise Fault("E-ASSERT","through requires [batch,time,features] outputs and a nonnegative position.")
        prefix["through"] = int(reader.token)
        reader.i += 1
    tolerances = {}
    while reader.token in ("rtol", "atol"):
        key = reader.token
        reader.take(key)
        value = number(reader)
        if op != "~=" or key in tolerances or value < 0:
            raise Fault("E-TOLERANCE", "Tolerances must be unique, nonnegative and used with ~=.")
        tolerances[key] = value
    if op == "~=" and not tolerances:
        raise Fault("E-TOLERANCE", "Specify atol or rtol explicitly.")
    end_token, end = reader.tokens[reader.i - 1]
    expression = reader.source[start:end + len(end_token)]
    note = string(reader) if reader.accept(",") else None
    detail = dict(expression=expression, note=note, atol=tolerances.get("atol", 0.0),
                  rtol=tolerances.get("rtol", 0.0), comparison=op, **prefix)
    reader.emit("check:assert", [left, right], a, start, detail)


@dataclass
class Case:
    name: str
    entry: Function
    body: Function
    inputs: dict
    fixture: str | None
    model: str | None
    offset: int
    split: bool = False
    corpus: tuple[str,str] | None = None


def parse_test(reader):
    offset = reader.tokens[reader.i - 1][1]
    name = reader.name()
    reader.active = name
    if name in reader.tests:
        raise Fault("E-TEST", f"Duplicate test {name}.")
    reader.take("for")
    if reader.accept("generation"):
        from .generation import GenerationCase
        policy = reader.name()
        if policy not in reader.generations:
            raise Fault("E-GENERATION",f"Declare generation {policy} first.")
        reader.take("{")
        if reader.accept("table"):
            from .tool_tables import parse_table
            parse_table(reader, name, policy, offset)
            return
        reader.take("prompt")
        prompt = string(reader)
        reader.take("expect")
        expected = string(reader)
        reader.take("}")
        fn = reader.functions[reader.generations[policy].entry]
        reader.tests[name] = GenerationCase(name,fn,policy,prompt,expected,offset)
        reader.active = None
        return
    entry = reader.name()
    if reader.accept("."):
        reader.take("forward")
        entry += ".forward"
    if entry not in reader.functions:
        raise Fault("E-ENTRY", f"Test entry {entry} must be declared first.")
    fn = reader.functions[entry]
    reader.take("{")
    model = string(reader) if reader.accept("model") else None
    adapter = string(reader) if reader.accept("adapter") else None
    if adapter is not None or reader.token=="reference":
        reader.take("reference")
        from .parity import parse_reference
        reader.tests[name] = parse_reference(reader, name, fn, model, offset, adapter)
        reader.active = None
        return
    split = reader.accept("split")
    fixture = string(reader) if split or reader.accept("inputs") else None
    corpus = None
    if fixture is None and reader.accept("corpus"):
        recipe_name,partition = reader.name(),reader.name()
        recipe = reader.recipes.get(recipe_name)
        if recipe is None or recipe.corpus is None or partition not in ("train","validation"):
            raise Fault("E-TEST","Choose a preceding text recipe and its train or validation split.")
        if model is None or fn.params!=reader.functions[recipe.loss].params:
            raise Fault("E-TEST","Corpus tests require a model and an entry matching the text loss inputs.")
        corpus = (recipe_name,partition)
    inputs = {}
    while reader.accept("given"):
        arg = reader.name()
        if fixture is not None or corpus is not None or arg in inputs:
            raise Fault("E-TEST", "Use either unique given arguments or one inputs file.")
        reader.take("=")
        inputs[arg] = literal(reader,preserve_integers=isinstance(fn.params.get(arg),IndexTensor))
    if fixture is None and corpus is None:
        data_params = {n:t for n,t in fn.params.items() if not isinstance(t, Record)}
        external_roots = model is not None or (inputs.keys() == data_params.keys() and not fn.params.keys() == data_params.keys())
        input_fn = replace(fn, params=data_params) if external_roots else fn
        from .authoring import initialized_inputs
        bind(input_fn, initialized_inputs(reader,input_fn,inputs))
    reader.names, reader.types, reader.code = {"result": 0}, [fn.result], []
    reader.input_axes = parameter_axes(fn.params.values())
    reader.dims = set(reader.input_axes)
    reader.test_entry = fn
    reader.statements()
    if not any(ins.op in ("check:assert","test:verify") for ins in reader.code):
        raise Fault("E-TEST", "A test needs an assertion or a gradient verification.")
    reader.take("}")
    body = Function(name, {"result": fn.result}, fn.result, reader.code, 0)
    reader.tests[name] = Case(name, fn, body, inputs, fixture, model, offset, split, corpus)
    reader.test_entry = reader.active = None


def compare(actual, expected, ins, reader, definition, torch):
    detail = ins.detail
    location = dict(reader.location(ins.offset), definition=definition)
    record = dict(detail, location=location)
    if actual.shape != expected.shape:
        return dict(record, passed=False, code="E-ASSERT-SHAPE", actual_shape=list(actual.shape),
                    expected_shape=list(expected.shape))
    with torch.no_grad():
        if "through" in detail:
            end = detail["through"]
            if end >= actual.shape[1]:
                return dict(record,passed=False,code="E-INDEX",message="Prefix exceeds the time axis.")
            actual,expected = actual[:,:end+1,:],expected[:,:end+1,:]
        if detail["comparison"] == "==":
            matches = actual == expected
        elif detail["comparison"] == ">=":
            record.update(value=actual.item(),minimum=expected.item())
            matches = actual>=expected
        else:
            delta = (actual - expected).abs()
            bound = detail["atol"] + detail["rtol"] * expected.abs()
            matches = delta <= bound
            # For finite operands, resolve double overflow without accepting inf <= inf.
            for index in (torch.isinf(delta) & torch.isinf(bound)).nonzero().tolist():
                idx = tuple(index)
                a, e = Fraction(actual[idx].item()), Fraction(expected[idx].item())
                matches[idx] = abs(a-e) <= Fraction(detail["atol"]) + Fraction(detail["rtol"]) * abs(e)
        if matches.all().item():
            return dict(record, passed=True)
        diff = ~matches
        if "through" in detail:
            diff = diff.transpose(0,1)
        flat = diff.reshape(-1)
        first = flat.to(torch.int8).argmax().item()
        index = []
        for size in reversed(diff.shape):
            first, component = divmod(first, size)
            index.insert(0, component)
        if "through" in detail:
            index[0],index[1] = index[1],index[0]
            row,pos,_ = index
            record.update(position=pos,row=row,actual_logits=actual[row,pos].tolist(),
                          expected_logits=expected[row,pos].tolist())
        idx = tuple(index)
        return dict(record, passed=False, code="E-ASSERT", index=index, shape=list(actual.shape),
                    actual=actual[idx].item(), expected=expected[idx].item(), mismatches=flat.sum().item())


def run_cases(reader, program, selected, model=None, row=None):
    from .tool_tables import ToolTable, assess
    if row is not None and not isinstance(reader.tests.get(selected), ToolTable):
        raise Fault('E-USAGE','Select one tool table with --case to replay a row.')
    from .cli import digest
    from .identity import Graph
    if selected is not None and selected not in reader.tests:
        raise Fault("E-TEST", f"Unknown test {selected}.", expected=list(reader.tests))
    if not reader.tests:
        raise Fault("E-TEST", "No tests declared in this source.")
    torch = load_torch()
    torch.set_num_threads(1)
    from .cli import environment
    _,env = environment()
    results = []
    graph = Graph(reader)
    from .generation import GenerationCase, prepare
    from .parity import ParityCase, run_reference
    from .corpus import EOS, encode
    for case in reader.tests.values():
        if selected is not None and case.name != selected:
            continue
        checks = []
        item = dict(name=case.name, entry=case.entry.name, assertions=checks, case_id=graph.cases[case.name],
                    entry_id=graph.entries[case.entry.name])
        try:
            if isinstance(case, ToolTable):
                item.update(assess(case, reader, program, model, torch, env, row))
                results.append(item)
                continue
            if model is not None and (not isinstance(case, Case) or case.corpus or not any(isinstance(t,Record) for t in case.entry.params.values())):
                raise Fault("E-USAGE","Choose a numeric test with model parameters for --model.")
            if isinstance(case, ParityCase):
                check = run_reference(case, reader, program, torch, env, item)
                checks.append(check)
                item["passed"] = check["passed"]
                results.append(item)
                continue
            if isinstance(case,GenerationCase):
                policy = reader.generations[case.generation]
                generation_model = policy.model_path(Path(reader.filename))
                complete,report = prepare(case.generation,policy,generation_model,reader,program,torch,env)
                result = complete(case.prompt)
                spec = policy.spec(reader)
                passed = result["generated_ids"]==[*spec.encode(case.expected),spec.eos]
                check = dict(passed=passed,expression="expect "+json.dumps(case.expected)+" through EOS",
                             location=dict(reader.location(case.offset),definition=case.name))
                if not passed:
                    check.update(code="E-ASSERT",note=f"Generated {json.dumps(result['continuation'])}, stopped at {result['stop_reason']}.")
                checks.append(check)
                item.update(passed=passed,model_digest=report["model_digest"],generation=case.generation,**result)
                results.append(item)
                continue
            inputs = case.inputs
            if case.corpus is not None:
                from .corpus import read_corpora
                from .dataset import split_inputs
                recipe_name,partition = case.corpus
                train,valid,_ = read_corpora(Path(reader.filename),reader.recipes[recipe_name])
                raw = train if partition=="train" else valid
                item.update(recipe=recipe_name,split=partition,split_digest=digest(raw))
                inputs = split_inputs(raw,case.entry)
            if case.fixture is not None:
                path = Path(reader.filename).parent / case.fixture
                inputs = json.loads(path.read_text(encoding="utf-8-sig"))
                if case.split:
                    from .dataset import split_inputs
                    item["split_digest"] = digest(inputs)
                    inputs = split_inputs(inputs,case.entry)
            item["inputs_digest"] = digest(inputs)
            if model is None and case.model is None:
                from .authoring import initialized_inputs
                args, leaves = bind(case.entry, initialized_inputs(reader,case.entry,inputs), torch)
            else:
                from .dataset import bind_model_inputs
                path = model or Path(reader.filename).parent / case.model
                args, leaves, item["model_step"] = bind_model_inputs(path, inputs, reader, case.entry, torch, env,
                                                                    evidence=item)
            paths = list(dict.fromkeys(i.detail for i in case.body.code if i.op == "test:grad"))
            for path in paths:
                leaves[path].requires_grad_(True)
            scores = []
            with torch.set_grad_enabled(bool(paths)):
                result = execute(program, case.entry, args, torch, reader,scores=scores)
                grads = gradients(result, leaves, paths, torch) if paths else {}
            if scores:
                item["scores"] = scores
            def patched_args(overrides):
                call_args = list(args)
                for i,(name,typ) in enumerate(case.entry.params.items()):
                    if name in overrides:
                        concrete = None if typ is None else tuple(args[i].shape)
                        if isinstance(typ,IndexTensor):
                            concrete = IndexTensor(concrete)
                        value = overrides[name]
                        indices = value.get("$slice") if isinstance(value,dict) else None
                        if indices is not None:
                            concrete = sliced_type(concrete,indices)
                            value = value["value"]
                        override,_ = bind(replace(case.entry,params={name:concrete}),{name:value},torch)
                        if indices is None:
                            call_args[i] = override[0]
                        else:
                            target = tuple(slice(*item) if isinstance(item,list) else item for item in indices)
                            call_args[i] = args[i].clone()
                            call_args[i][target] = override[0]
                return call_args
            def rerun(ins):
                call_args = patched_args(ins.detail)
                return execute(program,case.entry,call_args,torch,reader)

            def explain(ins,slots,check):
                sides = {}
                for label,slot in zip(("actual_inputs","expected_inputs"),ins.operands):
                    overrides = {}
                    if slot:
                        origin = case.body.code[slot-1]
                        if origin.op!="test:rerun":
                            return {}
                        overrides = origin.detail
                    actual = patched_args(overrides)
                    sample = {}
                    for i,(name,typ) in enumerate(case.entry.params.items()):
                        if isinstance(typ,Record):
                            continue
                        raw = actual[i]
                        if "row" in check and args[i].ndim and args[i].shape[0]==slots[slot].shape[0]:
                            raw = raw[check["row"]]
                        sample[name] = raw.tolist() if hasattr(raw,"tolist") else raw
                    sides[label] = sample
                return sides
            def verify_check(ins):
                return verify_coordinates(reader, program, case, ins, args, leaves, torch)
            with torch.no_grad():
                execute(program, case.body, [result], torch, reader, test_gradients=grads, checks=checks,
                        verify_check=verify_check, dimensions=parameter_axes(case.entry.params.values(),args),
                        rerun=rerun,failure_context=explain)
            item["passed"] = all(check["passed"] for check in checks)
        except (Fault, ValueError, OSError, RuntimeError, OverflowError) as exc:
            error = dict(exc.data) if isinstance(exc, Fault) else Fault("E-TEST-RUN", str(exc), "test").data
            error.setdefault("location", dict(reader.location(case.offset), definition=case.name))
            item.update(passed=False, error=error)
        results.append(item)
    return dict(format="axl-test-1", source=reader.filename, source_digest=reader.source_digest(),
                environment=env, passed=all(r["passed"] for r in results), tests=results)


def verify_coordinates(reader, program, case, ins, args, leaves, torch):
    from itertools import product
    from .verification import verify_bound, Tolerances
    path, index = ins.detail["path"], ins.detail["index"]
    leaf = leaves[path]
    loc = dict(reader.location(ins.offset),definition=case.name)
    if index is None:
        indices = product(*(range(n) for n in leaf.shape))
        expression = f"verify each grad({path})"
    else:
        indices = [tuple(index)]
        suffix = "["+",".join(map(str,index))+"]" if index else ""
        expression = f"verify grad({path}{suffix})"
    record = dict(parameter=path, expression=expression, location=loc, checked=0)
    if not leaf.numel() or (index is not None and any(i>=n for i,n in zip(index,leaf.shape))):
        return dict(record, passed=False, code="E-GRAD-INDEX", coordinate=index, shape=list(leaf.shape),
                    message="The selected leaf has no such coordinate.")
    policy = Tolerances()
    max_reverse, max_central = 0.,0.
    direction = torch.zeros_like(leaf)
    for coordinate in indices:
        direction[coordinate] = 1.
        try:
            with torch.enable_grad():
                report = verify_bound(reader,program,case.entry,args,leaves,{path:direction},torch,policy)
        except Fault as exc:
            failure = dict(exc.data)
            failure.setdefault("location",loc)
            return dict(record | failure, passed=False, coordinate=list(coordinate), verification_location=loc)
        direction[coordinate] = 0.
        d = report["derivative"]
        if index is not None:
            record.update(coordinate=index, derivative=d)
        max_reverse = max(max_reverse,abs(d["reference_forward"]-d["eager_reverse"]))
        max_central = max(max_central,abs(d["reference_forward"]-d["central_difference"]))
        record["checked"] += 1
    return dict(record, passed=True, max_reverse_error=max_reverse, max_central_error=max_central,
                tolerances=vars(policy))


def render(report):
    lines = []
    for case in report["tests"]:
        lines.append(f"{'PASS' if case['passed'] else 'FAIL'} {case['name']} ({case['entry']})")
        if "total_rows" in case:
            lines.append(f"  {case['passed_rows']}/{case['total_rows']} rows passed")
            for row in case["rows"]:
                if not row["passed"]:
                    lines.append(f"  {row['row']} failed at {row['failed_stage']}")
        for score in case.get("scores",[]):
            lines.append(f"  {score['correct']}/{score['total']} {score['unit']} correct")
        records = case["assertions"] + ([case["error"]] if "error" in case else [])
        for check in records:
            loc = check["location"]
            label = "ok" if check.get("passed") else check.get("code", "failed")
            message = check.get("expression") or check.get("message")
            lines.append(f"  {loc['source']}:{loc['line']}:{loc['column']} {label}  {message}")
            if "checked" in check:
                lines.append(f"    {check['checked']} coordinates verified")
                if not check.get("passed"):
                    lines.append(f"    parameter={check['parameter']} coordinate={check.get('coordinate')} "
                                 f"operation={check.get('op','')} {check.get('message','')}")
            if check.get("note"):
                lines.append(f"    {check['note']}")
            if "actual" in check:
                lines.append(f"    expected={check.get('expected')} actual={check['actual']} index={check.get('index')}")
            if "actual_shape" in check:
                lines.append(f"    expected shape={check['expected_shape']} actual shape={check['actual_shape']}")
            if "actual_inputs" in check:
                lines.append(f"    actual inputs={check['actual_inputs']} expected inputs={check['expected_inputs']}")
            if "position" in check:
                lines.append(f"    row {check['row']}, position {check['position']}: "
                             f"actual logits={check['actual_logits']} expected logits={check['expected_logits']}")
    return "\n".join(lines)
