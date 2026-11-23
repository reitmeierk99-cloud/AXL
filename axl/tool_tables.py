"""Source-authored counterfactual tool tests and per-group coverage."""
from collections import defaultdict
from dataclasses import dataclass
import re

from .ir import Fault
from .model_spec import names
from .testing import string
from .tool_execution import Fixture, arguments, take_error, take_value, turn, wire


@dataclass
class ToolTable:
    name: str
    entry: object
    offset: int
    generation: str
    fixture: str
    groups: list


def items(reader, take):
    reader.take("[")
    result = [take()]
    while reader.accept(","):
        result.append(take())
    reader.take("]")
    if len(result) != len(set(result)):
        raise Fault("E-TOOL-TABLE", "Duplicate axis value.")
    return result


FIELD = re.compile(r"\{([^{}]*)\}")


def expand(template, fields):
    def substitute(match):
        key = match.group(1)
        if key not in fields:
            raise Fault("E-TOOL-TABLE","Unknown template field.",actual=key)
        v = fields[key]
        return v if isinstance(v,str) else wire(v)
    return FIELD.sub(substitute,template)


def parse_table(reader, name, generation, offset):
    fixture_name = reader.name()
    fixture = reader.tool_fixtures.get(fixture_name)
    if not fixture:
        raise Fault("E-TOOL-TABLE","Expected a declared fixture.",actual=fixture_name)
    sig = reader.tool_contracts[fixture.tool]
    groups = parse_groups(reader,sig)
    reader.take("}")
    policy = reader.generations[generation]
    reader.tests[name] = ToolTable(name,reader.functions[policy.entry],offset,generation,fixture_name,groups)
    reader.active = None


def result_values(reader, kind):
    if not reader.accept("range"):
        return items(reader,lambda: take_value(reader,kind))
    if kind != "i64":
        raise Fault("E-TOOL-TABLE","An inclusive range requires an i64 result.")
    reader.take("(")
    start = take_value(reader,kind)
    reader.take(",")
    end = take_value(reader,kind)
    reader.take(")")
    if not 1 <= end-start+1 <= 100000:
        raise Fault("E-TOOL-TABLE","Use an ascending range of at most 100000 results.")
    return list(range(start,end+1))


def parse_groups(reader,sig):
    groups = []
    labels = set()
    reader.take("{")
    while reader.accept("group"):
        label = reader.name()
        if label in labels:
            raise Fault("E-TOOL-TABLE","Repeated group name.",actual=label)
        labels.add(label)
        reader.take("tags")
        tags = names(reader)
        if not tags:
            raise Fault("E-TOOL-TABLE", "Give each group at least one coverage tag.")
        family = reader.name() if reader.accept("wording") else None
        if reader.accept("direct"):
            keys, outcomes = [()], [None]
        else:
            reader.take("args")
            keys = items(reader,lambda: arguments(reader,sig))
            if reader.accept("results"):
                kind = "result"
                values = result_values(reader,sig["result"])
            else:
                reader.take("errors")
                kind = "error"
                values = items(reader,lambda: take_error(reader,sig))
            outcomes = [(kind,v) for v in values]
        reader.take("prompt")
        variants = items(reader,lambda: string(reader)) if reader.token == "[" else [string(reader)]
        reader.take("expect")
        expected = string(reader)
        if any("\n" in s for s in [*variants,expected]):
            raise Fault("E-TOOL-TABLE","Use single-line prompts and expectations.")
        fields = {} if outcomes == [None] else {"arg."+k:"" for k in sig["arguments"]}
        for prompt in variants:
            expand(prompt,fields)
        if outcomes != [None]:
            fields[outcomes[0][0]] = ""
        expand(expected,fields)
        for i,prompt in enumerate(variants,1):
            group = dict(name=label if i==1 else f"{label}@{i}",tags=tags,keys=keys,outcomes=outcomes,
                         prompt=prompt,expect=expected)
            if family:
                group["wording"] = family
            groups.append(group)
    if not groups:
        raise Fault("E-TOOL-TABLE","Declare at least one group.")
    reader.take("}")
    return groups


def exact(reply, expected):
    return bool(reply and reply["utf8_valid"] and reply["stop_reason"]=="eos" and reply["continuation"]==expected)


def score(complete, fixture, signatures, group, args, outcome):
    tool = fixture.tool
    params = dict(zip(signatures[tool]["arguments"],args))
    fields = {"arg."+k:v for k,v in params.items()}
    prompt = expand(group["prompt"],fields)
    entries = fixture.entries
    if outcome:
        kind, val = outcome
        fields[kind] = val
        entries = {**entries,args:outcome}
    expected = expand(group["expect"],fields)
    run = turn(complete,prompt,{tool:Fixture(tool,entries,fixture.missing)},signatures)
    call = run["call"]
    if outcome:
        chosen = bool(call and call["tool"] == tool)
        args_ok = chosen and call["arguments"] == params
        stage = ("call" if not chosen else "arguments" if not args_ok else
                 "dispatch" if run["outcome"] != dict(kind=kind,value=val) else
                 "answer" if not exact(run["reply"],expected) else None)
    else:
        chosen = call is None and run["failure"] not in ("incomplete_call","trailing_call_data")
        args_ok = None
        stage = "unexpected_call" if not chosen else "answer" if not exact(run["first"],expected) else None
    answer_reply = run["first"]
    if outcome:
        from .tool_objective import call_text
        supplied = prompt + call_text(tool,args) + " " + kind + " " + wire(val)
        if run["reply"] and run["reply"]["prompt"] == supplied:
            answer_reply = run["reply"]
        else:
            try:
                answer_reply = complete(supplied)
            except Fault as exc:
                answer_reply = None
                run["supplied_answer_diagnostic"] = exc.data
    return dict(answer_given_result_ok=exact(answer_reply,expected),
                supplied_reply=answer_reply if outcome and answer_reply is not run["reply"] else None,
                expected_call=tool if outcome else None,expected_args=params if outcome else None,
                expected_outcome=outcome,expected_answer=expected,tool_choice_ok=chosen,arguments_ok=args_ok,
                passed=stage is None,failed_stage=stage,transcript=run)


def assess(case, reader, program, model, torch, env, selected_row=None):
    from pathlib import Path
    from .generation import prepare
    policy = reader.generations[case.generation]
    path = policy.model_path(Path(reader.filename), model)
    complete, meta = prepare(case.generation,policy,path,reader,program,torch,env)
    fixture = reader.tool_fixtures[case.fixture]
    # The generator seeds each continuation independently. Reuse identical prompt phases.
    from functools import lru_cache
    complete = lru_cache(maxsize=64)(complete)
    rows = []
    coverage = defaultdict(lambda: dict(total=0,passed=0))
    for group in case.groups:
        for i,args in enumerate(group["keys"],1):
            for j,outcome in enumerate(group["outcomes"],1):
                row_id = f"{group['name']}/{i}/{j}"
                if selected_row and selected_row != row_id:
                    continue
                try:
                    row = score(complete,fixture,reader.tool_contracts,group,args,outcome)
                except Fault as exc:
                    row = dict(passed=False,failed_stage="generation",expected_call=fixture.tool if outcome else None,
                               arguments_ok=False,answer_given_result_ok=False,diagnostic=exc.data)
                rows.append(dict(row=row_id,tags=group["tags"],**row))
                for tag in group["tags"]:
                    coverage[tag]["total"] += 1
                    coverage[tag]["passed"] += int(row["passed"])
    if not rows:
        raise Fault("E-TOOL-TABLE","Unknown table row.",actual=selected_row)
    groups = {}
    for row in rows:
        name = row["row"].split("/",1)[0]
        counts = groups.setdefault(name,dict(total=0,passed=0))
        counts["total"] += 1
        counts["passed"] += int(row["passed"])
    by_tag = {tag: metric_counts([r for r in rows if tag in r["tags"]]) for tag in coverage}
    metrics = metric_counts(rows)
    return dict(capabilities=by_tag,metrics=metrics,groups=groups,model_digest=meta["model_digest"],model_step=meta["model_step"],fixture=case.fixture,
                coverage=dict(coverage), rows=rows, passed=all(row["passed"] for row in rows),
                passed_rows=sum(row["passed"] for row in rows),total_rows=len(rows))


def metric_counts(rows):
    call_rows = [r for r in rows if r["expected_call"] is not None]
    return {name: dict(correct=sum(bool(r[key]) for r in population),total=len(population))
               for name,key,population in (("arguments","arguments_ok",call_rows),
                                           ("answer","answer_given_result_ok",rows),("end_to_end","passed",rows))}
