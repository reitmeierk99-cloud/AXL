"""Typed JSONL conversation data and byte-aligned assistant target masks."""
import json

from .ir import Fault
from .tool_execution import wire


class TurnText(str):
    def __new__(cls, segments, context):
        text = super().__new__(cls, "".join(part for _, part in segments))
        text.user = segments[0][1]
        text.roles = tuple((role, len(part.encode("utf-8"))) for role, part in segments)
        # Mask indexes next-token targets. BOS is an input only and EOS is an assistant target.
        text.target_mask = [int(role in ("call", "answer")) for role, size in text.roles for _ in range(size)] + [1]
        if len(text.target_mask) > context:
            raise Fault("E-TOOL-CONTEXT", "A complete tool conversation must fit one training window.",
                        expected=context, actual=len(text.target_mask))
        return text


def single_line(value):
    return isinstance(value, str) and not any(c in value for c in "\r\n")


def typed(value, kind):
    if kind == "string":
        return single_line(value)
    if kind == "bool":
        return type(value) is bool
    return type(value) is int and -(2**63) <= value < 2**63


def call_text(name, arguments):
    return " call " + name + "(" + ",".join(wire(arg) for arg in arguments) + ")"


def conversation(row, objective, context):
    tool, sig = objective
    if not isinstance(row, dict) or not all(single_line(row.get(k)) for k in ("user", "answer")):
        raise Fault("E-TOOL-DATA", "Each row needs single-line user and answer strings.")
    segments = [("user", row["user"])]
    if set(row) != {"user", "answer"}:
        outcomes = set(row) & {"result", "error"}
        if len(outcomes) != 1 or set(row) != {"user","call","answer"} | outcomes:
            raise Fault("E-TOOL-DATA", "A tool turn requires a call and exactly one result or error.")
        call = row["call"]
        if not isinstance(call, dict) or set(call) != {tool}:
            raise Fault("E-TOOL-DATA", "Call the objective's declared tool.", expected=tool)
        args = call[tool]
        fields = sig["arguments"]
        if not isinstance(args, dict) or args.keys() != fields.keys() or not all(typed(args[k],t) for k,t in fields.items()):
            raise Fault("E-TOOL-DATA", "Call arguments must match the tool signature.", expected=fields)
        kind, = outcomes
        val = row[kind]
        if kind == "error" and val not in sig["errors"] or kind == "result" and not typed(val,sig["result"]):
            raise Fault("E-TOOL-DATA", "Outcome does not match the declared result or errors.", actual=val)
        segments.extend([("call",call_text(tool,[args[k] for k in fields])), (kind," "+kind+" "+wire(val))])
    segments.append(("answer",row["answer"]))
    return TurnText(segments, context)


def unique_fields(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise Fault("E-TOOL-DATA","Duplicate conversation field.",actual=key)
        result[key] = value
    return result


def read_turns(path, recipe):
    from .corpus import documents
    turns = []
    for line, raw in enumerate(documents(path), 1):
        try:
            turns.append(conversation(json.loads(raw,object_pairs_hook=unique_fields),recipe.objective,recipe.context))
        except (ValueError, UnicodeError) as exc:
            raise Fault("E-TOOL-DATA","Invalid conversation JSON or Unicode.",path=str(path),line=line) from exc
        except Fault as exc:
            exc.data.update(path=str(path),line=line)
            raise
    return turns
