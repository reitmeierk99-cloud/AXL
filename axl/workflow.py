"""Typed, run-local outputs and persisted experiment receipts."""
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

from .behavior import assess
from .cli import digest
from .dataset import load, save
from .ir import Fault


@dataclass(frozen=True)
class Stage:
    name: str
    action: str
    declaration: str
    kind: str
    use: str | None
    gate: str | None = None
    loss_at_most: float | None = None


FORMATS = {"model":"axl-model-2","adapter":"axl-adapter-1"}


@dataclass(frozen=True)
class Artifact:
    kind: str
    path: str
    digest: str

    def read(self):
        payload = load(Path(self.path),FORMATS[self.kind])
        if digest(payload)!=self.digest:
            raise Fault("E-RUN-ARTIFACT","Producer output changed before consumption.",path=self.path)
        return payload


def parse_workflow(reader):
    name = reader.name()
    if name in reader.workflows:
        raise Fault("E-WORKFLOW","Duplicate workflow.",actual=name)
    reader.take("{")
    stages = {}
    while not reader.accept("}"):
        label = reader.name()
        reader.take("=")
        action,declaration = reader.name(),reader.name()
        if action=="release" and reader.accept("."):
            reader.take("forward")
            declaration += ".forward"
        use = None
        gate = None
        limit = None
        if label in stages:
            raise Fault("E-WORKFLOW","Duplicate stage.",actual=label)
        if action=="build" and declaration in reader.recipes:
            kind = "adapter" if reader.recipes[declaration].adapter else "model"
        elif ((action=="merge" and declaration in reader.merges) or
              (action=="assess" and declaration in reader.behaviors) or
              (action=="evaluate" and declaration in reader.evaluations) or
              (action in ("validate","holdout") and declaration in reader.recipes) or
              (action=="release" and (declaration in reader.generations or
                                      declaration.endswith(".forward") and declaration in reader.functions))):
            reader.take("using")
            producer = reader.name()
            reader.take(".")
            # model is a reserved word in the general identifier grammar.
            field = reader.token
            if field not in FORMATS or producer not in stages or stages[producer].kind!=field:
                raise Fault("E-WORKFLOW-TYPE","Choose a typed output of a preceding stage.",actual=f"{producer}.{field}")
            reader.take(field)
            use = producer+"."+field
            if action=="merge":
                if field!="adapter" or reader.recipes[stages[producer].declaration].adapter!=reader.merges[declaration].adapter_name:
                    raise Fault("E-WORKFLOW-TYPE","Merge requires its declared adapter type.",actual=use)
                kind = "model"
            elif action=="assess":
                kind = "assessment"
            elif action in ("validate","holdout"):
                from .testing import number
                built = stages[producer]
                if field!="model" or built.action!="build" or built.declaration!=declaration:
                    raise Fault("E-WORKFLOW-TYPE","Validate the model produced by this training recipe.",actual=use)
                if action=="validate":
                    reader.take("loss_at_most")
                    limit = number(reader)
                elif not reader.recipes[declaration].dataset:
                    raise Fault("E-WORKFLOW-TYPE","Holdout requires a numeric dataset with a separate test split.")
                kind = "evaluation"
            else:
                from .dataset import model_roots
                if field!="model":
                    raise Fault("E-WORKFLOW-TYPE","Evaluation and release require standalone model weights.",actual=use)
                evaluation = reader.evaluations[declaration] if action=="evaluate" else None
                policy = reader.generations.get(evaluation.generation if evaluation else declaration)
                entry = policy.entry if policy else declaration
                built = stages[producer]
                if built.action=="build":
                    loss = reader.recipes[built.declaration].loss
                    if model_roots(reader.functions[loss])!=model_roots(reader.functions[entry]):
                        raise Fault("E-WORKFLOW-TYPE","Model parameter roots differ from the inference entry.",actual=use)
                if evaluation:
                    kind = "evaluation"
                else:
                    reader.take("after")
                    gate = reader.name()
                    check = stages.get(gate)
                    required = "evaluate" if policy else "validate"
                    if check is None or check.action!=required or check.use!=use:
                        raise Fault("E-WORKFLOW-GATE","Release requires a preceding evaluation of the same model.",actual=gate)
                    if policy:
                        case = reader.evaluations[check.declaration]
                        if (case.generation!=declaration or case.split!="validation" or
                                (built.action=="build" and case.recipe!=built.declaration)):
                            raise Fault("E-WORKFLOW-GATE","Use the same generation policy and the training recipe's validation split.")
                    kind = "bundle"
        else:
            raise Fault("E-WORKFLOW","Unknown action or undeclared stage target.",action=action,target=declaration)
        stages[label] = Stage(label,action,declaration,kind,use,gate,limit)
    if not stages:
        raise Fault("E-WORKFLOW","A workflow needs at least one stage.")
    reader.workflows[name] = tuple(stages.values())


def run_workflow(opt,reader,torch,env):
    from .merge import run_merge
    from .recipe import build
    case_name = opt.case or (next(iter(reader.workflows)) if len(reader.workflows)==1 else None)
    stages = reader.workflows.get(case_name)
    if not stages:
        raise Fault("E-WORKFLOW","Select a declared workflow.",expected=list(reader.workflows))
    opt.runs_dir.mkdir(parents=True,exist_ok=True)
    folder = Path(mkdtemp(prefix="run-",dir=opt.runs_dir)).resolve()
    receipt = folder/"receipt.json"
    report = dict(workflow=case_name,source=str(opt.source.resolve()),source_digest=reader.source_digest(),
                  environment=env,run_id=folder.name,receipt=str(receipt),stages={},passed=True,status="running")
    outputs = {}
    save(receipt,"axl-run-1",report)
    for i,stage in enumerate(stages,1):
        record = report["stages"][stage.name] = dict(action=stage.action,declaration=stage.declaration)
        try:
            path = folder/f"{i}.{stage.kind}.json"
            if stage.use:
                artifact = outputs[stage.use]
                record["input"] = dict(ref=stage.use,**asdict(artifact))
            if stage.action=="assess":
                record["result"] = assess(stage.declaration,artifact,reader,torch,env)
                report["passed"] &= record["result"]["passed"]
            elif stage.action=="evaluate":
                from .generation import prepare, score_evaluation
                case = reader.evaluations[stage.declaration]
                config = reader.generations[case.generation]
                complete,meta = prepare(case.generation,config,artifact.path,reader,reader.functions,torch,env,
                                        payload=artifact.read())
                producer = report["stages"][stage.use.split(".")[0]]
                expected = (producer.get("validation_digest") if producer["action"]=="build" and
                            producer["declaration"]==case.recipe and case.split=="validation" else None)
                record["result"] = score_evaluation(opt.source,stage.declaration,case,reader,complete,meta,
                                                    expected_validation=expected)
                report["passed"] &= record["result"]["passed"]
            elif stage.action=="release":
                from .bundle import publish
                check = report["stages"][stage.gate]["result"]
                record["gate"] = stage.gate
                if check["passed"]:
                    record["output"] = dict(ref=stage.name+".bundle",**publish(path,reader,stage.declaration,artifact,check))
                else:
                    record["status"] = "withheld"
            elif stage.action=="validate":
                artifact.read()
                producer = report["stages"][stage.use.split(".")[0]]
                measured = producer["selection"]["best"] if "selection" in producer else producer["last_epoch"]
                loss = measured["validation_loss"]
                record["result"] = dict(recipe=stage.declaration,model_digest=artifact.digest,split="validation",
                                        validation_digest=producer["validation_digest"],loss=loss,limit=stage.loss_at_most,
                                        passed=loss<=stage.loss_at_most)
                report["passed"] &= record["result"]["passed"]
            elif stage.action=="holdout":
                from .dataset import final_score
                record["result"] = final_score(reader.recipes[stage.declaration],opt.source,artifact.read(),reader,torch,env)
            else:
                if stage.action=="build":
                    args = SimpleNamespace(source=opt.source,recipe=stage.declaration,max_steps=None,
                                           adapter_out=path if stage.kind=="adapter" else None,
                                           model_out=path if stage.kind=="model" else None,checkpoint=None,resume=None)
                    result = build(args,reader,reader.functions,torch,env)
                    record["steps"] = result["step"]
                    if "selection" in result:
                        record["selection"] = result["selection"]
                    record["validation_digest"] = result["validation_digest"]
                    if result["metrics"]:
                        record["first_epoch"] = result["metrics"][0]
                        record["last_epoch"] = result["metrics"][-1]
                else:
                    args = SimpleNamespace(source=opt.source,case=stage.declaration,model=None,adapter=Path(artifact.path),
                                           verify_inputs=None,out=path)
                    result = run_merge(args,reader,torch,env,expected_adapter_digest=artifact.digest)
                    record.update(verification=result["verification"],lineage=result["lineage"])
                payload = load(path,FORMATS[stage.kind])
                ref = stage.name+"."+stage.kind
                output = outputs[ref] = Artifact(stage.kind,str(path),digest(payload))
                record["output"] = dict(ref=ref,**asdict(output))
        except (Fault,OSError,ValueError,RuntimeError,OverflowError) as exc:
            record["error"] = exc.data if isinstance(exc,Fault) else {"message":str(exc)}
            report.update(passed=False,status="error")
            save(receipt,"axl-run-1",report)
            if isinstance(exc,Fault):
                exc.data.update(stage=stage.name,receipt=str(receipt))
                raise
            raise Fault("E-WORKFLOW",str(exc),stage=stage.name,receipt=str(receipt)) from exc
        save(receipt,"axl-run-1",report)
    report["status"] = "completed"
    save(receipt,"axl-run-1",report)
    return report


def render_run(report):
    lines = [f"{report['workflow']} | {report['status']} | {report['receipt']}"]
    if report.get("source_matches_run") is False:
        lines.append("Current source differs from the saved run.")
    if report["status"]=="completed":
        lines.append("Assertions passed" if report["passed"] else "Assertions failed")
    for name,record in report["stages"].items():
        lines.append(f"{name} = {record['action']} {record['declaration']}")
        for key in ("input","output"):
            if key in record:
                a = record[key]
                lines.append(f"  {key} {a['ref']} | {a['path']} | {a['digest']}")
        if "error" in record:
            lines.append(f"  {record['error']['message']}")
        if "selection" in record:
            picked = record["selection"]["best"]
            lines.append(f"  selected epoch {picked['epoch']} at update {picked['step']} | validation {record['selection']['metric']} {picked['value']}")
        if record["action"]=="evaluate" and "result" in record:
            result = record["result"]
            lines.append(f"  {result['correct']}/{result['total']} exact continuations through EOS")
        if record["action"]=="validate" and "result" in record:
            result = record["result"]
            lines.append(f"  held-out loss {result['loss']} | maximum {result['limit']}")
        if record["action"]=="holdout" and "result" in record:
            lines.append(f"  final test loss {record['result']['loss']} | {record['result']['rows']} rows")
        if "gate" in record:
            lines.append(f"  {record['gate']} | {record.get('status','released')}")
        for label,c in record.get("result",{}).get("cases",{}).items():
            lines.append(f"  {'PASS' if c['passed'] else 'FAIL'} {c['rule']} {label}")
            if not c["passed"]:
                diff = c["first_difference"]
                lines.append(f"    {c['side']} token {diff['offset']} | expected {diff['expected_id']}, actual {diff['actual_id']}")
        if record.get("verification"):
            v = record["verification"]
            lines.append(f"  verified {v['elements']} logits and {v.get('token_decisions',0)} generated token decisions")
    return "\n".join(lines)
