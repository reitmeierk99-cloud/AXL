"""Typed, deterministic, in-memory tool fixtures for a single generation turn."""
from dataclasses import dataclass
import json
import re

from .ir import Fault

IDENT = r"[A-Za-z_][A-Za-z_0-9]*"
ATOM = re.compile(r'"(?:[^"\\\r\n]|\\.)*"|[^\s,()"]+')
CALL = re.compile(r"^ call (" + IDENT + r")\(")


def value(token, kind, *, generated=False):
    if kind == "string":
        if token.startswith('"'):
            try:
                decoded = json.loads(token)
            except ValueError:
                decoded = None
            if isinstance(decoded, str) and not any(c in decoded for c in "\r\n"):
                return decoded
        elif generated and re.fullmatch(IDENT, token) and token not in ("true","false"):
            return token
    if kind == "bool" and token in ("true","false"):
        return token == "true"
    if kind == "i64" and re.fullmatch(r"-?(?:0|[1-9][0-9]{0,18})", token):
        n = int(token)
        if -(2**63) <= n < 2**63:
            return n
    raise Fault("E-TOOL-TYPE", f"Expected a single-line {kind} value.", actual=token)


def take_value(reader, kind):
    result = value(reader.token, kind)
    reader.i += 1
    return result


def arguments(reader, signature):
    reader.take("(")
    args = []
    for kind in signature["arguments"].values():
        if args:
            reader.take(",")
        args.append(take_value(reader, kind))
    reader.take(")")
    return tuple(args)


def take_error(reader, signature):
    name = reader.name()
    if name not in signature["errors"]:
        raise Fault("E-TOOL", "Undeclared tool error.", actual=name)
    return name


@dataclass
class Fixture:
    tool: str
    entries: dict
    missing: str | None

    def identity(self):
        return [self.tool, list(self.entries.items()), self.missing]


def parse_fixture(reader):
    name = reader.name()
    if name in reader.tool_fixtures:
        raise Fault("E-TOOL", "Duplicate fixture name.", actual=name)
    reader.take("for")
    tool = reader.name()
    if tool not in reader.tool_contracts:
        raise Fault("E-TOOL", "Declare the tool before its fixture.", actual=tool)
    sig = reader.tool_contracts[tool]
    reader.take("{")
    entries = {}
    while reader.token == "(":
        args = arguments(reader, sig)
        if args in entries:
            raise Fault("E-TOOL", "Duplicate fixture key.", actual=args)
        reader.take("->")
        entries[args] = (("error", take_error(reader,sig)) if reader.accept("error")
                         else ("result", take_value(reader,sig["result"])))
    missing = take_error(reader,sig) if reader.accept("missing") else None
    reader.take("}")
    reader.tool_fixtures[name] = Fixture(tool, entries, missing)


def call_end(text):
    """Find the first closing parenthesis outside a quoted argument."""
    match = CALL.match(text)
    if not match:
        return None
    quoted = escape = False
    for index in range(match.end(),len(text)):
        c = text[index]
        if escape:
            escape = False
        elif quoted and c == "\\":
            escape = True
        elif c == '"':
            quoted = not quoted
        elif not quoted and c == ")":
            return index + 1
    return None


def decode_args(raw, signature):
    pos = 0
    args = []
    raw = raw.strip()
    for index, kind in enumerate(signature["arguments"].values()):
        if index:
            sep = re.compile(r"\s*,\s*").match(raw,pos)
            if not sep:
                raise Fault("E-TOOL-ARGS", "Expected another argument.")
            pos = sep.end()
        match = ATOM.match(raw,pos)
        if not match:
            raise Fault("E-TOOL-ARGS", "Missing argument.")
        args.append(value(match.group(),kind,generated=True))
        pos = match.end()
    if pos != len(raw):
        raise Fault("E-TOOL-ARGS", "Unexpected data in argument list.")
    return tuple(args)


def wire(v):
    if isinstance(v,str) and re.fullmatch(IDENT,v) and v not in ("true","false"):
        return v
    return json.dumps(v,ensure_ascii=False)


def turn(complete, prompt, bindings, signatures):
    first = complete(prompt, until=call_end)
    text = first["continuation"]
    trace = dict(prompt=prompt, first=first, call=None, outcome=None, reply=None, failure=None)
    if not first["utf8_valid"]:
        trace["failure"] = "invalid_utf8"
        return trace
    end = call_end(text)
    if end is None:
        if text.startswith(" call "):
            trace["failure"] = "incomplete_call"
        elif first["stop_reason"] != "eos":
            trace["failure"] = "unfinished_direct_answer"
        return trace
    match = CALL.match(text)
    tool = match.group(1)
    trace["call"] = dict(tool=tool, text=text[:end], arguments=None)
    if text[end:].strip():
        trace["failure"] = "trailing_call_data"
        return trace
    fixture = bindings.get(tool)
    if fixture is None:
        trace["failure"] = "unbound_tool"
        return trace
    try:
        args = decode_args(text[match.end():end-1],signatures[tool])
    except Fault as exc:
        trace.update(failure="invalid_arguments", diagnostic=exc.data)
        return trace
    trace["call"]["arguments"] = dict(zip(signatures[tool]["arguments"],args))
    outcome = fixture.entries.get(args)
    if outcome is None:
        if fixture.missing is None:
            trace["failure"] = "unmapped_arguments"
            return trace
        outcome = ("error",fixture.missing)
    kind, result = outcome
    trace["outcome"] = dict(kind=kind,value=result)
    try:
        trace["reply"] = complete(prompt + text[:end] + " " + kind + " " + wire(result))
        if not trace["reply"]["utf8_valid"] or trace["reply"]["stop_reason"] != "eos":
            trace["failure"] = "unfinished_reply"
    except Fault as exc:
        trace.update(failure="reply_generation", diagnostic=exc.data)
    return trace


def run_bound(opt, reader, complete, meta, prompt):
    from .cli import digest
    from .dataset import read_json
    saved = None
    names = opt.fixture
    if opt.replay:
        saved = read_json(opt.replay)
        if not isinstance(saved,dict) or saved.get("format") != "axl-tool-turn-1":
            raise Fault("E-REPLAY", "Expected a recorded AXL tool turn.")
        names = saved.get("fixtures")
        prompt = saved.get("prompt")
        if opt.fixture or not isinstance(prompt,str) or not isinstance(names,list) or not names:
            raise Fault("E-REPLAY", "Replay uses the recorded fixture names and prompt.")
    bindings = {}
    for name in names:
        fixture = reader.tool_fixtures.get(name) if isinstance(name,str) else None
        if not fixture or fixture.tool in bindings:
            raise Fault("E-TOOL", "Choose one declared fixture per tool.", actual=name)
        bindings[fixture.tool] = fixture
    identity = dict(model_digest=meta["model_digest"], adapter_digest=meta.get("adapter_digest"),
                    source_digest=reader.source_digest(), policy=meta["policy"],generation=meta["generation"],
                    fixture_digest=digest([[name,reader.tool_fixtures[name].identity()] for name in names]))
    if saved is not None and saved.get("identity") != identity:
        raise Fault("E-REPLAY","Model, source, fixtures or generation policy changed.")
    transcript = turn(complete,prompt,bindings,reader.tool_contracts)
    result = dict(format="axl-tool-turn-1",identity=identity,fixtures=names,prompt=prompt,
                  transcript=transcript,passed=transcript["failure"] is None)
    if saved is not None:
        if saved.get("transcript") != transcript:
            raise Fault("E-REPLAY","Generated transcript differs from the recording.",actual=transcript)
        result["reproduced"] = True
    return result
