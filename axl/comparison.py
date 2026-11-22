"""Paired exact-through-EOS evaluations of verified direct descendants."""
from dataclasses import dataclass

from .cli import digest
from .compiler import Reader
from .corpus import read_documents
from .dataset import load
from .generation import prepare, score_documents
from .ir import Fault
from .testing import string


@dataclass(frozen=True)
class Comparison:
    parent: str
    children: dict
    tasks: dict
    adapters: tuple


def parse_comparison(reader):
    name = reader.name()
    reader.active = name
    if name in reader.comparisons:
        raise Fault("E-COMPARISON", f"Duplicate comparison {name}.")
    reader.take("{")
    reader.take("parent")
    parent = string(reader)
    children, tasks = {}, {}
    adapters = []
    while not reader.accept("}"):
        kind = reader.name()
        if kind not in ("child", "adapter", "task"):
            raise Fault("E-COMPARISON", "Expected child, adapter or task.")
        label = reader.name()
        target = tasks if kind == "task" else children
        path = string(reader)
        if not path.strip() or label in target:
            raise Fault("E-COMPARISON", "Each declaration needs a unique label and nonempty path.", actual=label)
        target[label] = (path, reader.name()) if kind == "task" else path
        if kind == "adapter":
            adapters.append(label)
    if not parent.strip() or not children or not tasks:
        raise Fault("E-COMPARISON", "Declare a parent, at least one child and at least one evaluation task.")
    reader.comparisons[name] = Comparison(parent, children, tasks, tuple(adapters))
    reader.active = None


def run_comparison(opt, reader, program, torch, env):
    plan = reader.comparisons.get(opt.case)
    if plan is None:
        raise Fault("E-COMPARISON", "Select a declared comparison.", expected=list(reader.comparisons))
    folder = opt.source.parent
    parent = load(folder / plan.parent, "axl-model-2")
    parent_digest = digest(parent)
    children = {}
    receipts = {}
    for name, path in plan.children.items():
        is_adapter = name in plan.adapters
        child = load(folder / path, "axl-adapter-1" if is_adapter else "axl-model-2")
        lineage = child.get("lineage")
        actual = lineage.get("parent_digest") if isinstance(lineage, dict) else None
        if is_adapter:
            actual = child.get("base_digest")
        if actual != parent_digest:
            raise Fault("E-LINEAGE", "Child does not identify the supplied parent.", child=name,
                        expected=parent_digest, actual=actual)
        children[name] = child
        receipts[name] = dict(path=path, digest=digest(child), parent_digest=actual)
        if is_adapter:
            receipts[name]["kind"] = "adapter"

    modules = {opt.source.resolve(): (reader, program)}
    report = dict(format="axl-comparison-1", case=opt.case, parent=dict(path=plan.parent, digest=parent_digest),
                  children=receipts, tasks={})
    for label, (source, evaluation) in plan.tasks.items():
        path = (folder / source).resolve()
        if path not in modules:
            module = Reader(path.read_text(encoding="utf-8-sig"), path)
            modules[path] = (module, module.compile())
        module, entries = modules[path]
        case = module.evaluations.get(evaluation)
        if case is None:
            raise Fault("E-EVALUATION", "Unknown evaluation in comparison task.", task=label,
                        source=source, actual=evaluation, expected=list(module.evaluations))
        config = module.generations[case.generation]
        train, valid, _ = read_documents(path, module.recipes[case.recipe])
        documents = train if case.split == "train" else valid

        def correct_rows(model_path, payload, adapter=None):
            generate, _ = prepare(case.generation, config, model_path, module, entries, torch, env, payload=payload,adapter=adapter)
            return {r["line"] for r in score_documents(documents,case.delimiter,generate,spec=config.spec(module)) if r["exact"]}

        baseline = correct_rows(folder / plan.parent, parent)
        result = dict(source=source, evaluation=evaluation, split=case.split, split_digest=digest(documents),
                      source_digest=module.source_digest(), total=len(documents), parent_correct=len(baseline), children={})
        for name, child in children.items():
            current = (correct_rows(folder / plan.parent,parent,child) if name in plan.adapters
                       else correct_rows(folder / plan.children[name],child))
            result["children"][name] = dict(correct=len(current), gained=sorted(current - baseline),
                                            lost=sorted(baseline - current))
        report["tasks"][label] = result
    return report


def render(report):
    lines = [f"{report['case']} | parent {report['parent']['path']} | exact continuations through EOS"]
    for task, scores in report["tasks"].items():
        total = scores["total"]
        for child, result in scores["children"].items():
            lines.append(f"{task} / {child}   {scores['parent_correct']}/{total} -> {result['correct']}/{total}"
                         f"   gained {result['gained']}   lost {result['lost']}")
    return "\n".join(lines)
