"""Canonical, dependency-linked typed graph for the local eager f64 profile."""
import hashlib
import json

from .ir import Record, Quotient, IndexTensor


PROFILE = "axl.cpu-f64.typed-ir.v1"


def fingerprint(domain, value):
    encoded = json.dumps([PROFILE, domain, value], ensure_ascii=True, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def definition(fn, dependencies):
    dimensions = {}

    def extent(d):
        if isinstance(d, Quotient):
            # Products commute. Order variables by formal position for alpha-equivalent identities.
            return {"quotient": [sorted((extent(v) for v in part),key=lambda v: (1,v["dim"]) if isinstance(v,dict)
                                        else (0,v)) for part in (d.numerator,d.denominator)]}
        return d if isinstance(d,int) else {"dim": dimensions.setdefault(d,len(dimensions))}

    def typ(value):
        if isinstance(value, Record):
            return {"record": value.name, "fields": [[n, typ(t)] for n, t in value.fields]}
        if value is None:
            return "f64"
        return {"tensor_i64" if isinstance(value,IndexTensor) else "tensor_f64": [extent(d) for d in value]}

    arguments = [[name, typ(t)] for name, t in fn.params.items()]
    instructions = []
    for ins in fn.code:
        op, detail = ins.op, ins.detail
        if op in dependencies:
            detail, op = dependencies[op], "call"
        elif op.startswith("constant:"):
            detail, op = float(op[9:]).hex(), "constant"
        elif op == "check:assert":
            detail = {k: detail[k] for k in ("comparison","atol","rtol","through") if k in detail}
        elif op == "reshape":
            detail = [extent(d) for d in detail]
        elif op == "cumsum" and len(ins.result)==3 and detail==1:
            op, detail = "cumsum_time", None
        instructions.append({"op": op, "detail": detail, "args": list(ins.operands), "type": typ(ins.result)})
    return dict(params=arguments, instructions=instructions, result=typ(fn.result), output=fn.output)


class Graph:
    def __init__(self, reader):
        self.reader = reader
        self.nodes = {}
        self.entries = {}
        for name, fn in reader.functions.items():
            node = definition(fn, self.entries)
            key = fingerprint("function", node)
            self.nodes[key] = node
            self.entries[name] = key
        self.cases = {}
        from .generation import GenerationCase
        from .parity import ParityCase
        from .tool_tables import ToolTable
        for name, case in reader.tests.items():
            if isinstance(case, ParityCase):
                self.cases[name] = fingerprint("parity-test", [self.entries[case.entry.name], case.model,
                                                               case.reference, case.atol, case.rtol] + ([case.adapter] if case.adapter else []))
                continue
            if isinstance(case,ToolTable):
                policy = reader.generations[case.generation]
                fixture = reader.tool_fixtures[case.fixture]
                self.cases[name] = fingerprint("tool-table",[self.entries[case.entry.name],policy.policy(reader),
                    policy.spec(reader).contract(),fixture.identity(),reader.tool_contracts[fixture.tool],
                    list(reader.tool_contracts[fixture.tool]["arguments"].items()),case.groups])
                continue
            if isinstance(case,GenerationCase):
                config = reader.generations[case.generation]
                recipe = config.spec(reader)
                self.cases[name] = fingerprint("generation-test",[self.entries[case.entry.name],config.policy(reader),
                                                   recipe.context,recipe.tokenizer,case.prompt,case.expected]+([recipe.contract()] if hasattr(recipe,"asset_sha256") else []))
                continue
            content = [self.entries[case.entry.name], definition(case.body, self.entries), case.inputs, case.fixture, case.model]
            if case.split:
                content.append("dataset-split")
            if case.corpus:
                content.append(["corpus",*case.corpus])
            self.cases[name] = fingerprint("test",content)

    def model(self, roots):
        forwards = {name: self.entries[name + ".forward"] for name in roots.values()}
        return fingerprint("model", [self.reader.module, forwards])

    def contract(self, roots):
        entries = {}
        for name, fn in self.reader.functions.items():
            actual = {k: t.name for k, t in fn.params.items() if isinstance(t, Record)}
            if actual == roots:
                entries[name] = self.entries[name]
        return dict(profile=PROFILE, model_id=self.model(roots), entries=entries)

    def export(self):
        return dict(profile=PROFILE, module=self.reader.module, entries=self.entries,
                    nodes=self.nodes, tests=self.cases)
