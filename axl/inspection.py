"""Read-only views of the checked program and observed eager values."""
from dataclasses import asdict
import platform

from .dataset import bind_saved, read_json
from .ir import Fault, Record, IndexTensor, axis_name
from .recipe import parameter_types, selection
from .identity import Graph
from .runtime import bind, execute, load_torch


def type_name(typ):
    if isinstance(typ, Record):
        return typ.name + ".params"
    if typ is None:
        return "f64"
    dtype = "i64" if isinstance(typ,IndexTensor) else "f64"
    return f"Tensor[{', '.join(map(str, typ))}; {dtype}]"


def axes(typ):
    return [str(axis_name(d)) for d in typ] if isinstance(typ,(tuple,IndexTensor)) else None


def sample(value):
    if isinstance(value, dict):
        return {"fields": list(value)}
    flat = value.detach().flatten()
    return {"shape": list(value.shape), "count": flat.numel(), "first": flat[:4].tolist(),
            "min": flat.min().item() if flat.numel() else None,
            "max": flat.max().item() if flat.numel() else None}


def definition(fn, reader):
    names = {}
    for name, slot in reader.bindings[fn.name].items():
        names.setdefault(slot, []).append(name)
    ops = []
    for slot, ins in enumerate(fn.code, len(fn.params)):
        location = reader.location(ins.offset, function=fn.name)
        ops.append(dict(slot=slot, names=names.get(slot, []), op=ins.op, operands=ins.operands,
                        type=type_name(ins.result), line=location["line"], column=location["column"]))
        ops[-1]["axes"] = axes(ins.result)
        if ins.op == "check:assert":
            ops[-1]["assertion"] = ins.detail
        if ins.op in ("reshape", "transpose"):
            ops[-1]["layout"] = ins.detail
        if ins.op == "time_at":
            ops[-1]["position"] = ins.detail
        if ins.op == "cumsum":
            ops[-1]["axis"] = dict(name=axis_name(ins.result[ins.detail]),index=ins.detail)
        if ins.op == "rms_norm":
            axis,eps = ins.detail
            ops[-1].update(axis=dict(name=axis_name(ins.result[axis]),index=axis),epsilon=eps)
        if ins.op == "split_heads":
            ops[-1]["heads"] = dict(count=ins.detail,width=ins.result[-1])
    return dict(source=reader.owners.get(fn.name,reader).filename,
                arguments={n: type_name(t) for n, t in fn.params.items()},
                argument_axes={n:axes(t) for n,t in fn.params.items()},result_axes=axes(fn.result),
                parameters={n: type_name(t) for n, t in parameter_types(fn).items()},
                operations=ops, result=type_name(fn.result), return_slot=fn.output)


def local_path(fn, path, reader, program):
    parts = path.split(".")
    route = []
    for part in parts[:-1]:
        calls = [(i,ins.op) for i,ins in enumerate(fn.code,len(fn.params)) if ins.op in program]
        bound = reader.bindings[fn.name].get(part)
        hits = [(i,name) for i,name in calls if i==bound] if bound is not None else [
            (i,name) for i,name in calls if name.removesuffix(".forward")==part]
        if len(hits)!=1:
            raise Fault("E-LOCAL","Choose a unique call or its locally bound result.",actual=part,definition=fn.name)
        slot,callee = hits[0]
        route.append(slot)
        fn = program[callee]
    names = reader.bindings[fn.name]
    if parts[-1] not in names:
        raise Fault("E-LOCAL","Unknown local.",actual=parts[-1],expected=list(names),definition=fn.name)
    slot = names[parts[-1]]
    types = [*fn.params.values(),*(ins.result for ins in fn.code)]
    if isinstance(types[slot],Record):
        raise Fault("E-LOCAL","Select a numeric local.",actual=path)
    return tuple([*route,slot])


def inspect(opt, reader, program):
    head = getattr(opt,"head",None)
    local = getattr(opt,"local",None)
    if local is not None and (not opt.entry or not opt.inputs):
        raise Fault("E-USAGE","--local requires --entry and --inputs.","cli")
    if head is not None and (not opt.inputs or not opt.entry):
        raise Fault("E-USAGE","--head requires --entry and --inputs.","cli")
    if opt.entry and opt.entry not in program:
        raise Fault("E-ENTRY", "Unknown inspection entry.", expected=list(program))
    if (opt.model and not opt.inputs) or (opt.inputs and not opt.entry):
        raise Fault("E-USAGE", "Runtime inspection requires --entry and --inputs.", "cli")
    entries = [opt.entry] if opt.entry else program
    report = {"source": reader.filename, "training": {n: asdict(r) for n, r in reader.recipes.items()},
              "tests": {n: case.entry.name for n, case in reader.tests.items()},
        "generation": {n:g.policy(reader) for n,g in reader.generations.items()},
                "text_specs": {n:s.contract() for n,s in reader.text_specs.items()},
                "evaluations": {n:asdict(e) for n,e in reader.evaluations.items()},
                "comparisons": {n:asdict(c) for n,c in reader.comparisons.items()},
                "weight_imports": {n:asdict(p) for n,p in reader.weight_imports.items()},
              "definitions": {n: definition(program[n], reader) for n in entries}}
    graph = Graph(reader)
    from .modules import dependencies
    report["imports"] = dependencies(reader)
    report["adapters"] = {n:p.describe() for n,p in reader.adapters.items()}
    report["merges"] = {n:asdict(m) for n,m in reader.merges.items()}
    report["suites"] = {n:asdict(s) for n,s in reader.suites.items()}
    report["behaviors"] = {n:asdict(b) for n,b in reader.behaviors.items()}
    report["workflows"] = {n:[asdict(s) for s in stages] for n,stages in reader.workflows.items()}
    report["corpora"] = {n:[asdict(c) for c in parts] for n,parts in reader.corpora.items()}
    report.update(dimensions=reader.constants,dimension_rules=reader.dimension_rules)
    for name,recipe in reader.recipes.items():
        if recipe.use_native:
            from .authoring import resolved_initializers
            report["training"][name]["initializers"] = resolved_initializers(reader,program[recipe.loss])
        fn = program[recipe.loss]
        report["training"][name]["selection"] = (dict(trainable=list(recipe.trainable),frozen=list(parameter_types(fn)))
            if recipe.adapter else selection(fn,recipe.trainable,recipe.exclude))
    if getattr(opt,"trainable",None) or getattr(opt,"exclude",None):
        if not opt.entry or not opt.trainable:
            raise Fault("E-USAGE","Parameter inspection requires --entry and --trainable.","cli")
        report["selection"] = selection(program[opt.entry],opt.trainable,opt.exclude,allow_inputs=True)
    report["editable"] = {n: dict(value=reader.source[a:b], line=reader.location(a)["line"])
                          for n,(a,b) in reader.targets.items()}
    report["editable"]["tests:+"] = {"value": "append one named test", "line": reader.source.count("\n")+1}
    report["model_definitions"] = {n: graph.entries[n + ".forward"] for n in reader.models}
    report["model_ids"] = {n: graph.model({"self": n}) for n in reader.models}
    if opt.canonical:
        report["canonical"] = graph.export()
    if opt.inputs is None:
        return report
    fn = program[opt.entry]
    torch = load_torch()
    torch.set_num_threads(1)
    from .cli import environment
    _,env = environment()
    if opt.model:
        args, leaves, report["model_step"] = bind_saved(opt, reader, fn, torch, env,evidence=report)
    else:
        from .authoring import initialized_inputs
        args, leaves = bind(fn, initialized_inputs(reader,fn,read_json(opt.inputs)), torch)
    view = report["definitions"][opt.entry]
    def observe(slot, value):
        view["operations"][slot - len(fn.params)]["observed"] = sample(value)
    with torch.no_grad():
        captured = []
        capture = (local_path(fn,local,reader,program),captured.append) if local is not None else None
        result = execute(program, fn, args, torch, reader, observe=observe,capture=capture)
        view["bound_inputs"] = {name: sample(value) for name, value in leaves.items()}
        view["observed_result"] = sample(result)
        if capture:
            result, = captured
            view["selected_local"] = dict(path=local,shape=list(result.shape))
            if head is None:
                view["selected_local"]["values"] = result.tolist()
        if head is not None:
            if result.ndim!=4 or not 0<=head<result.shape[1]:
                raise Fault("E-HEADS","Choose a valid head of a [B,H,T,S] result.","inspect",
                            actual=dict(head=head,shape=list(result.shape)))
            view["selected_head"] = dict(index=head,shape=list(result[:,head].shape),values=result[:,head].tolist())
    return report


def render(report):
    lines = [report["source"]]
    for name,stages in report["workflows"].items():
        lines.append(f"workflow {name}")
        for s in stages:
            source = " using "+s["use"] if s["use"] else ""
            gate = " after "+s["gate"] if s.get("gate") else ""
            if s.get("loss_at_most") is not None:
                gate += f" loss_at_most {s['loss_at_most']}"
            lines.append(f"  {s['name']} = {s['action']} {s['declaration']}{source}{gate}")
    for name,s in report["suites"].items():
        lines.append(f"suite {name} | logits {list(s['logits'])} | fresh generation {list(s['prompts'])}")
    for name,b in report["behaviors"].items():
        lines.append(f"behavior {name} | "+", ".join(f"{c['rule']} {label}" for label,c in b["cases"].items()))
    for name,m in report["merges"].items():
        lines.append(f"merge {name} | {m['base']} + {m['adapter'] or 'run output'} ({m['adapter_name']})")
        if m["verify_suite"]:
            lines.append(f"  verify suite {m['verify_suite']}")
        if m["verify_inputs"]:
            lines.append(f"  verify inputs {m['verify_inputs']}")
    for name,plan in report["adapters"].items():
        lines.append(f"adapter {name} for {plan['entry']} | rank {plan['rank']} | scale {plan['scale']} | "
                     f"{plan['trainable_count']} trainable values")
        for path,shape in plan["factors"].items():
            lines.append(f"  {path} {shape}")
    for path, checksum in report["imports"].items():
        lines.append(f"import {path} | sha256 {checksum}")
    for name, parts in report["corpora"].items():
        lines.append(f"corpus {name} | interleave " + ", ".join(
            f"{c['name']} {c['path']} take {c['take']}" for c in parts))
    if "revision" in report:
        lines.append("Revision " + report["revision"])
    for rule in report["dimension_rules"]:
        lines.append(f"  {rule['name']} = {' * '.join(rule['factors'])} = {rule['size']}")
    def show_selection(chosen):
        lines.append("  trainable " + ", ".join(chosen["trainable"]))
        lines.append("  frozen parameters " + (", ".join(chosen["frozen"]) or "(none)"))
    if "selection" in report:
        show_selection(report["selection"])
    for name, ident in report.get("model_ids", {}).items():
        lines.append(f"Model {name} {ident}")
    for handle, field in report.get("editable", {}).items():
        lines.append(f"  {handle} at line {field['line']}: {field['value']}")
    for name, entry in report["tests"].items():
        lines.append(f"test {name} for {entry}")
    for name, policy in report.get("generation",{}).items():
        lines.append(f"generation {name} | {policy['entry']} | {policy['model'] or 'caller supplies model'} | {policy['strategy']} | "
                     f"up to {policy['max_new_tokens']} new tokens | {policy['text'] or policy['recipe']}")
    for name,case in report["evaluations"].items():
        lines.append(f"evaluation {name} | {case['generation']} | {case['recipe']}.{case['split']} | delimiter {case['delimiter']!r}")
    for name,case in report["comparisons"].items():
        lines.append(f"comparison {name} | parent {case['parent']} | children {', '.join(case['children'])}")
        for label,(source,evaluation) in case["tasks"].items():
            lines.append(f"  {label} | {source} | evaluation {evaluation}")
    for name,plan in report["weight_imports"].items():
        lines.append(f"weights {name} | {plan['source']} | {plan['entry']}")
        for b in plan["bindings"]:
            lines.append(f"  {b['target']} <- {b['source']} ({b['transform']})")
    for name,spec in report["text_specs"].items():
        lines.append(f"text {name} | {spec['tokenizer']} | {spec['documents']} | context {spec['context']} | "
                     f"padding {spec['padding']} | BOS {spec['bos']} EOS {spec['eos']} PAD {spec['pad']}")
    for name, recipe in report["training"].items():
        if recipe.get("from_model"):
            lines.append(f"starting model {recipe['from_model']}")
        if "initializers" in recipe:
            import json
            lines.append("initializers "+json.dumps(recipe["initializers"],sort_keys=True))
        source = (f"corpus {recipe['corpus']} | validation {recipe['validation']} | "
                  f"{recipe['tokenizer']} | {recipe['documents']} | context {recipe['context']} | padding {recipe['padding']}"
                  if recipe.get("corpus") is not None else f"dataset {recipe['dataset']}")
        optimizer = (f"adamw betas {recipe['beta1']}, {recipe['beta2']} | epsilon {recipe['epsilon']} | decay {recipe['weight_decay']}"
                     if recipe["optimizer"]=="adamw" else f"sgd momentum {recipe['momentum']}")
        lines.append(f"training {name} | loss {recipe['loss']} | {source} | "
                     f"{recipe['epochs']} epochs | batch {recipe['batch_size']} | lr {recipe['lr']} | "
                     f"{optimizer} | shuffle {recipe['shuffle']} | seed {recipe['seed']} | "
                     f"trainable {', '.join(recipe['trainable'])}")
        if recipe.get("metric"):
            lines.append(f"  epoch metric {recipe['metric']} on training and validation rows")
        if recipe.get("select"):
            direction,metric = recipe["select"]
            lines.append(f"  select {direction} validation {metric} | patience {recipe['patience']} | minimum improvement {recipe['min_delta']}")
        if (recipe.get("accumulate",1)!=1 or recipe.get("clip_norm") or recipe.get("warmup")
                or recipe.get("decay_to") is not None or recipe.get("eval_every",1)!=1):
            lines.append(f"  accumulate {recipe['accumulate']} | clip norm {recipe['clip_norm']} | warmup {recipe['warmup']} | "
                         f"decay to {recipe['decay_to']} | evaluate every {recipe['eval_every']} epochs")
        for label,paths,scale in recipe.get("groups",()):
            lines.append(f"  group {label} | {', '.join(paths)} | lr scale {scale}")
        show_selection(recipe["selection"])
    if "model_step" in report:
        lines.append(f"Saved model at step {report['model_step']}")
        if "lineage" in report:
            origin = report["lineage"]
            detail = (f"merged {origin['adapter_name']} at step {origin['adapter_step']} | adapter {origin['adapter_digest']}"
                      if origin.get("operation")=="lora_merge" else
                      f"{origin['recipe']} | trainable {', '.join(origin['trainable'])}")
            lines.append(f"Parent {origin['parent_digest']} at step {origin['parent_step']} | {detail}")
    for name, view in report["definitions"].items():
        arguments = ", ".join(f"{n}: {t}" for n, t in view["arguments"].items())
        origin = f" | {view['source']}" if view["source"] != report["source"] else ""
        lines.append(f"{name}({arguments}) -> {view['result']}{origin}")
        for param, typ in view["parameters"].items():
            lines.append(f"  parameter {param}: {typ}")
        for n, value in view.get("bound_inputs", {}).items():
            lines.append(f"  input {n} shape={value['shape']} first={value['first']}")
        for op in view["operations"]:
            names = ", ".join(op["names"])
            label = f" ({names})" if names else ""
            inputs = ", ".join(f"%{slot}" for slot in op["operands"])
            if "layout" in op:
                inputs += ", " + str(list(op["layout"]))
            if "position" in op:
                inputs += ", " + str(op["position"])
            if "axis" in op:
                inputs += f", {op['axis']['name']} -> axis {op['axis']['index']}"
            if "epsilon" in op:
                inputs += f", eps={op['epsilon']}"
            if "heads" in op:
                inputs += f", heads={op['heads']['count']}, head_width={op['heads']['width']}"
            value = op.get("observed", {})
            observed = f"  shape={value['shape']} first={value['first']}" if "shape" in value else ""
            lines.append(f"  L{op['line']} %{op['slot']}{label} = {op['op']}({inputs}) -> {op['type']}{observed}")
            if "assertion" in op:
                lines.append(f"    {op['assertion']['expression']}")
        lines.append(f"  return %{view['return_slot']}")
        if "selected_local" in view:
            lines.append(f"  local {view['selected_local']}")
        if "selected_head" in view:
            selected = view["selected_head"]
            lines.append(f"  head {selected['index']} shape={selected['shape']} values={selected['values']}")
    return "\n".join(lines)
