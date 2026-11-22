"""Local source transactions. Participating writers serialize on a per-file OS lock."""
import base64
from contextlib import contextmanager
from difflib import unified_diff
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from .compiler import Reader
from .identity import Graph, fingerprint
from .ir import Fault
from .recipe import parameter_types


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic_write(path, data, mode=None):
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        if mode is not None:
            os.chmod(temporary.name, mode)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


@contextmanager
def locked(path):
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


class Store:
    def __init__(self, source):
        self.source = source.resolve()
        directory = self.source.parent / ".axl-history"
        self.lock = directory / (self.source.name + ".lock")
        self.journal = directory / (self.source.name + ".json")

    @contextmanager
    def access(self, write=False):
        if write:
            self.lock.parent.mkdir(exist_ok=True)
        if write or self.lock.exists():
            with locked(self.lock):
                yield self.read()
        else:
            yield self.read()

    def read(self):
        raw = self.source.read_bytes()
        events = []
        if self.journal.exists():
            state = json.loads(self.journal.read_text(encoding="utf8"))
            events = state["events"]
            pending = state["pending"]
            if pending:
                # Source replacement is the commit point. Recover either side of it.
                if checksum(raw) == pending["receipt"]["after"]:
                    events.append(pending)
                elif checksum(raw) != pending["receipt"]["before"]:
                    raise Fault("E-EDIT-RECOVERY", "Source changed outside AXL during an interrupted transaction.", "edit")
        head = events[-1]["receipt"] if events else None
        content = checksum(raw)
        if head and head["after"] == content:
            revision = head["revision"]
        else:
            revision = fingerprint("working-copy", [str(self.source), head and head["revision"], content])
        return raw, revision, events

    def save(self, events, pending=None):
        data = json.dumps(dict(format="axl-history-1", events=events, pending=pending), ensure_ascii=True)
        atomic_write(self.journal, data.encode("utf8"))


def compile_bytes(path, raw):
    reader = Reader(raw.decode("utf-8-sig"), path)
    reader.compile()
    return reader


def change(reader, raw, target, value):
    append = target == "tests:+"
    if not append and target not in reader.targets:
        raise Fault("E-EDIT-TARGET", "Unknown declaration handle.", "edit", expected=list(reader.targets))
    value = value.strip()
    if not value:
        raise Fault("E-EDIT-VALUE", "Supply a replacement value.", "edit")
    if append:
        newline = "\r\n" if "\r\n" in reader.source else "\n"
        prefix_text = reader.source + newline
        start = len(prefix_text)
        updated = prefix_text + value + newline
    else:
        start, end = reader.targets[target]
        updated = reader.source[:start] + value + reader.source[end:]
    candidate = Reader(updated, reader.filename)
    candidate.compile()
    span = (start, start + len(value))
    exact = span in candidate.test_spans.values() if append else candidate.targets.get(target) == span
    if not exact:
        raise Fault("E-EDIT-VALUE", "Replacement must be exactly one value at the selected handle.", "edit")
    prefix = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    return prefix + updated.encode("utf8"), candidate


def impact(old, new):
    a, b = Graph(old), Graph(new)
    functions = [n for n in a.entries if a.entries[n] != b.entries[n]]
    models = {}
    for name in old.models:
        fn = name + ".forward"
        left, right = parameter_types(old.functions[fn]), parameter_types(new.functions[fn])
        if a.entries[fn] != b.entries[fn]:
            models[name] = dict(before=a.model({"self": name}), after=b.model({"self": name}), saved_weights="incompatible",
                parameters=[dict(path=p, before=None if t is None else list(t),
                                 after=None if right[p] is None else list(right[p]), shape_changed=t != right[p])
                            for p,t in left.items()])
    tests = {}
    for name in sorted(old.tests.keys() | new.tests.keys()):
        if name not in old.tests or name not in new.tests:
            tests[name] = "new; run test" if name in new.tests else "removed"
            continue
        case = old.tests[name]
        affected = a.cases[name] != b.cases[name]
        if case.model:
            roots = {t.name for t in case.entry.params.values() if hasattr(t, "fields")}
            affected |= bool(roots.intersection(models))
        tests[name] = "rerun" if affected else "unchanged dependencies"
    recipes = {name: ("rerun training and evaluation" if recipe.loss in functions else "unchanged loss")
               for name, recipe in old.recipes.items()}
    return dict(changed_functions=functions, changed_models=models, test_evidence=tests, training_evidence=recipes,
                evidence_scope="static source dependencies; data, runtime and weights must also match",
                training_checkpoints="source-pinned; original source required", tests_executed=False)


def transaction(opt):
    store = Store(opt.source)
    undo = opt.action == "undo"
    publish = not opt.dry_run if undo else opt.commit
    with store.access(write=publish) as (raw, head, events):
        value = getattr(opt, "value", None)
        if getattr(opt, "value_file", None):
            value = opt.value_file.read_text(encoding="utf-8-sig")
        request = dict(action=opt.action, base=opt.base, target=getattr(opt,"target",None),
                       value=value, reason=opt.reason, expected=opt.expect)
        key = getattr(opt, "request_id", None)
        if key and publish:
            for event in events:
                if event["key"] == key:
                    if request != event["request"]:
                        raise Fault("E-EDIT-ID", "Request ID already used for different content.", "edit")
                    return event["receipt"]
        if opt.base != head:
            raise Fault("E-EDIT-CONFLICT", "Source revision changed. Inspect the current revision.", "edit",
                        expected=opt.base, actual=head)
        old = compile_bytes(store.source, raw)
        if undo:
            if not events or events[-1]["receipt"]["revision"] != head:
                raise Fault("E-UNDO", "No committed edit at this revision to undo.", "edit")
            event = events[-1]
            updated = base64.b64decode(event["original"], validate=True)
            if checksum(updated) != event["receipt"]["before"]:
                raise Fault("E-UNDO", "Prior source snapshot failed its content check.", "edit")
            new = compile_bytes(store.source, updated)
            target = event["receipt"]["target"]
        else:
            target = opt.target
            updated, new = change(old, raw, target, value)
        if updated == raw:
            raise Fault("E-EDIT-NOOP", "Replacement is identical to the current source.", "edit")
        after = checksum(updated)
        if opt.expect and opt.expect != after:
            raise Fault("E-EDIT-CONFLICT", "Preview digest differs from the candidate.", "edit", actual=after)
        revision = fingerprint("revision", [head, after, request["action"], target, opt.reason])
        diff = "".join(unified_diff(old.source.splitlines(True), new.source.splitlines(True),
                                    fromfile=store.source.name, tofile=store.source.name))
        receipt = dict(status="committed" if publish else "preview", action=opt.action, base=head,
                       revision=revision, target=target, reason=opt.reason, before=checksum(raw), after=after,
                       diff=diff, impact=impact(old, new))
        if publish:
            event = dict(key=key, request=request, receipt=receipt, original=base64.b64encode(raw).decode("ascii"))
            if store.source.read_bytes() != raw:
                raise Fault("E-EDIT-CONFLICT", "Working file changed during validation.", "edit")
            store.save(events, pending=event)
            atomic_write(store.source, updated, stat.S_IMODE(store.source.stat().st_mode))
            store.save([*events, event])
        return receipt


def render(receipt):
    lines = [f"{receipt['status']} {receipt['action']} {receipt['target']}", receipt["diff"].rstrip()]
    if receipt["reason"]:
        lines.append("Reason: " + receipt["reason"])
    for name, model in receipt["impact"]["changed_models"].items():
        lines.append(f"{name}: existing inference weights incompatible")
        for p in model["parameters"]:
            lines.append(f"  {p['path']}  {p['before']} -> {p['after']}")
    for name, status in receipt["impact"]["test_evidence"].items():
        lines.append(f"test {name}: {status}")
    for name, status in receipt["impact"]["training_evidence"].items():
        lines.append(f"training {name}: {status}")
    lines.extend(["Static review only; no tests executed.", "Revision " + receipt["revision"]])
    return "\n".join(lines)
