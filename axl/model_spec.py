"""Static, allocation-free contracts for a full-weight training recipe."""
import math
from functools import lru_cache

from .dataset import model_roots
from .ir import Fault, OPS
from .recipe import parameter_types, selection
from .testing import string


def names(reader):
    reader.take("[")
    items = []
    if not reader.accept("]"):
        while True:
            item = reader.name()
            if item in items:
                raise Fault("E-SPEC", "Repeated list item.", actual=item)
            items.append(item)
            if reader.accept("]"):
                break
            reader.take(",")
    return items


def tool_type(reader):
    kind = reader.name()
    if kind not in ("string", "i64", "bool"):
        raise Fault("E-TOOL-TYPE", "Expected string, i64 or bool.", actual=kind)
    return kind


def parse_tool(reader):
    name = reader.name()
    if name in reader.tool_contracts:
        raise Fault("E-TOOL", "Duplicate tool declaration.", actual=name)
    reader.take("(")
    arguments = {}
    if not reader.accept(")"):
        while True:
            field = reader.name()
            if field in arguments:
                raise Fault("E-TOOL", "Duplicate argument.", actual=field)
            reader.take(":")
            arguments[field] = tool_type(reader)
            if reader.accept(")"):
                break
            reader.take(",")
    reader.take("->")
    result = tool_type(reader)
    reader.take("errors")
    reader.tool_contracts[name] = dict(arguments=arguments, result=result, errors=names(reader))


def count_literal(reader):
    word = reader.token
    if not word.isascii() or not word.isdigit():
        raise Fault("E-SPEC-BUDGET", "Use a nonnegative whole parameter count.", actual=word)
    reader.i += 1
    return int(word)


def output_ops(reader, fn):
    """Trace each return value through the specific arguments used by its callees."""
    @lru_cache(maxsize=None)
    def summary(name):
        func = reader.functions[name]
        arity = len(func.params)
        used, ops, seen = set(), {}, set()
        pending = [func.output]
        while pending:
            slot = pending.pop()
            if slot in seen:
                continue
            seen.add(slot)
            if slot < arity:
                used.add(slot)
                continue
            ins = func.code[slot - arity]
            if ins.op in reader.functions:
                args, nested = summary(ins.op)
                ops.update(nested)
                pending.extend(ins.operands[i] for i in args)
            else:
                if ins.op in OPS:
                    ops.setdefault(ins.op, dict(reader.location(ins.offset,function=name),definition=name))
                pending.extend(ins.operands)
        return used, ops
    return summary(fn.name)[1]


def parse_spec(reader):
    name = reader.name()
    if name in reader.model_specs:
        raise Fault("E-SPEC", "Duplicate model specification.", actual=name)
    reader.take("for")
    recipe_name = reader.name()
    if recipe_name not in reader.recipes:
        raise Fault("E-SPEC", "Declare the training recipe before its specification.", actual=recipe_name)
    recipe = reader.recipes[recipe_name]
    if recipe.adapter:
        raise Fault("E-SPEC", "This parameter budget supports full-weight recipes.")
    fn = reader.functions[recipe.loss]
    reader.take("{")
    reader.take("parameters")
    budget_location = dict(reader.location(), definition=name)
    target = count_literal(reader)
    reader.take("tolerance")
    tolerance = count_literal(reader)
    if target == 0 or tolerance >= target:
        raise Fault("E-SPEC-BUDGET", "Require a positive target and a tolerance smaller than the target.")
    reader.take("start")
    start = reader.name()
    actual_start = ("from_weights" if recipe.from_weights else "from_model" if recipe.from_model
                    else "native" if recipe.use_native else "fixture")
    if start != actual_start:
        raise Fault("E-SPEC-START", "Requested initialization differs from the recipe.", expected=start, actual=actual_start)
    reader.take("requires_ops")
    ops = names(reader)
    forward = output_ops(reader, fn)
    for op in ops:
        if op not in OPS or op not in forward:
            raise Fault("E-SPEC-OP", "Required operation is absent from the compiled loss graph.", actual=op)
    reader.take("task")
    task = string(reader)
    if not task.strip():
        raise Fault("E-SPEC", "Supply a task description.")
    reader.take("tools")
    tools = names(reader)
    for tool in tools:
        if tool not in reader.tool_contracts:
            raise Fault("E-TOOL", "Declare the tool before referencing it.", actual=tool)
    reader.take("}")

    counts = {}
    for path, shape in parameter_types(fn).items():
        if any(not isinstance(axis, int) for axis in shape or ()):
            raise Fault("E-SPEC-SHAPE", "A parameter extent is unresolved.", actual=path)
        counts[path] = math.prod(shape or ())
    total = sum(counts.values())
    if abs(total - target) > tolerance:
        raise Fault("E-SPEC-BUDGET", "Declared parameter count falls outside the inclusive budget.",
                    target=target, tolerance=tolerance, actual=total, by_leaf=counts, location=budget_location)
    trainable = selection(fn, recipe.trainable, recipe.exclude)["trainable"]
    reader.model_specs[name] = dict(
        format="axl-model-spec-1", spec=name, recipe=recipe_name, loss=recipe.loss, roots=model_roots(fn),
        passed=True, evidence="static", source_digest=reader.source_digest(), task=task,
        parameters=dict(target=target, tolerance=tolerance, total=total, by_leaf=counts,
                        trainable=sum(counts[p] for p in trainable)),
        start=start, start_reference=recipe.from_weights or recipe.from_model,
        requires_ops={op:forward[op] for op in ops}, text=recipe.text, context=recipe.context,
        tokenizer=recipe.tokenizer, tools={t:reader.tool_contracts[t] for t in tools},
        unverified=["training","task_quality"] + (["tool_behavior"] if tools else []))
