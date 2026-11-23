"""Typed table expansion and literal split reservations for tool conversations."""
from .ir import Fault
from .tool_objective import conversation
from .tool_tables import expand, items, parse_groups, result_values
from .tool_execution import take_value


def parse_corpus(reader):
    name = reader.name()
    if name in reader.conversations or name in reader.corpora:
        raise Fault("E-CORPUS","Duplicate corpus name.",actual=name)
    reader.take("for")
    tool = reader.name()
    if tool not in reader.tool_contracts:
        raise Fault("E-TOOL","Declare the corpus tool first.",actual=tool)
    groups = []
    parent = None
    if reader.accept("extends"):
        parent = reader.name()
        base = reader.conversations.get(parent)
        if base is None or base["tool"] != tool:
            raise Fault("E-CORPUS","Extend a preceding corpus for the same tool.",actual=parent)
        groups.extend(base["groups"])
    additions = parse_groups(reader,reader.tool_contracts[tool])
    if {g["name"] for g in groups} & {g["name"] for g in additions}:
        raise Fault("E-CORPUS","An extension must give new groups distinct names.")
    reader.conversations[name] = dict(tool=tool,groups=groups+additions)
    if parent is not None:
        reader.conversations[name]["extends"] = parent


def examples(groups, tool, sig):
    for group in groups:
        for args in group["keys"]:
            params = dict(zip(sig["arguments"],args))
            fields = {"arg."+name:value for name,value in params.items()}
            prompt = expand(group["prompt"],fields)
            for outcome in group["outcomes"]:
                row = dict(user=prompt)
                if outcome:
                    kind,value = outcome
                    row.update(call={tool:params}, **{kind:value})
                row["answer"] = expand(group["expect"],fields | (dict([outcome]) if outcome else {}))
                yield group,row


def training_turns(table, recipe):
    tool,sig = recipe.objective
    rows = []
    seen = set()
    for group,row in examples(table["groups"],tool,sig):
        turn = conversation(row,recipe.objective,recipe.context)
        if turn in seen:
            raise Fault("E-CORPUS","Duplicate generated training conversation.",actual=row)
        seen.add(turn)
        turn.group = group['name']
        turn.example = row
        rows.append(turn)
    return rows


def parse_reservation(reader,recipe):
    split = reader.name()
    if split not in ("development","final") or set(recipe.turn_tables or {}) != {"corpus","validation"}:
        raise Fault("E-SPLIT","Axis reservations require generated training and validation tables and a development or final split.")
    _,sig = recipe.objective
    axis = reader.name()
    if axis == "wording":
        values = items(reader,reader.name)
    elif axis == "result":
        values = result_values(reader,sig["result"])
    elif axis == "arg":
        reader.take(".")
        name = reader.name()
        if name not in sig["arguments"]:
            raise Fault("E-SPLIT","Unknown reserved argument.",actual=name)
        axis = "arg."+name
        values = items(reader,lambda:take_value(reader,sig["arguments"][name]))
    else:
        raise Fault("E-SPLIT","Reserve a tool argument, result or wording family.",actual=axis)
    return dict(split=split,axis=axis,values=values)


def validate_splits(reader,recipe,dev,final,rules):
    """Check actual typed expansion, including the axes used by each eval table."""
    tool,sig = recipe.objective
    partitions = {name:t["groups"] for name,t in recipe.turn_tables.items()}
    partitions.update(development=dev.groups,final=final.groups)
    if any(reader.tool_fixtures[c.fixture].tool != tool for c in (dev,final)):
        raise Fault("E-SPLIT","Reserved evaluation tables must use the training tool.")
    axes = {rule["axis"] for rule in rules}
    observed = {}
    families = {}
    for split,groups in partitions.items():
        observed[split] = {axis:set() for axis in axes}
        for g,row in examples(groups,tool,sig):
            if "wording" in axes:
                family = g.get("wording")
                if not family or families.setdefault(g["prompt"],family)!=family:
                    raise Fault("E-SPLIT","Assign each prompt template one explicit wording family across all partitions.",actual=g["prompt"])
                observed[split]["wording"].add(family)
            for axis in axes-{"wording"}:
                if axis=="result" and "result" in row:
                    observed[split][axis].add(row["result"])
                elif axis.startswith("arg.") and "call" in row:
                    observed[split][axis].add(row["call"][tool][axis[4:]])
    for rule in rules:
        axis,split = rule["axis"],rule["split"]
        values = set(rule["values"])
        missing = values-observed[split][axis]
        if missing:
            raise Fault("E-SPLIT","Reserved values must be exercised by their evaluation table.",split=split,axis=axis,actual=sorted(missing))
        forbidden = ["corpus","final"] if split=="development" else ["corpus","validation","development"]
        for other in forbidden:
            overlap = observed[other][axis] & values
            if overlap:
                raise Fault("E-SPLIT","Reserved values appear in another split.",split=other,axis=axis,actual=sorted(overlap))
