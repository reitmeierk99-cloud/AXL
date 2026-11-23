"""Select the first qualifying saved model using development cases only."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

from .cli import checkpoint_write
from .dataset import model_roots
from .ir import Fault
from .tool_tables import ToolTable, assess, expand, items


def prompts(case, reader):
    fields = reader.tool_contracts[reader.tool_fixtures[case.fixture].tool]["arguments"]
    return {expand(group["prompt"], {"arg."+name:v for name,v in zip(fields,args)})
            for group in case.groups for args in group["keys"]}


def parse_study(reader):
    from .model_spec import count_literal
    from .testing import number
    name = reader.name()
    if name in reader.studies:
        raise Fault("E-STUDY","Duplicate checkpoint study.",actual=name)
    reader.take("for")
    recipe_name = reader.name()
    recipe = reader.recipes.get(recipe_name)
    if not recipe or not recipe.text or recipe.adapter or recipe.select:
        raise Fault("E-STUDY","Choose a full-weight text recipe without another checkpoint selector.")
    reader.take("{")
    reader.take("updates")
    updates = items(reader,lambda: count_literal(reader))
    if updates[0] < 1 or updates != sorted(updates):
        raise Fault("E-STUDY","Update numbers must be positive and strictly increasing.")
    reader.take("development")
    development = reader.name()
    thresholds = {}
    while reader.accept("require"):
        metric = reader.name()
        reader.take(">=")
        cutoff = number(reader)
        if metric not in ("arguments","answer","end_to_end") or metric in thresholds or not 0 <= cutoff <= 1:
            raise Fault("E-STUDY","Use a distinct supported rate and a threshold from zero to one.")
        thresholds[metric] = cutoff
    if not thresholds:
        raise Fault("E-STUDY","Declare at least one development threshold.")
    reader.take("final")
    final = reader.name()
    reader.take("}")
    for case_name in (development,final):
        case = reader.tests.get(case_name)
        if (not isinstance(case,ToolTable) or model_roots(case.entry) != model_roots(reader.functions[recipe.loss])
                or reader.generations[case.generation].spec(reader).contract() != reader.text_specs[recipe.text].contract()):
            raise Fault("E-STUDY","Choose a generation table for this model and text contract.",actual=case_name)
    dev = reader.tests[development]
    if "arguments" in thresholds and not any(g["outcomes"] != [None] for g in dev.groups):
        raise Fault("E-STUDY","The arguments threshold requires development rows with expected calls.")
    if prompts(dev,reader) & prompts(reader.tests[final],reader):
        raise Fault("E-STUDY","Development and final tables must use separate prompts.")
    reader.studies[name] = dict(recipe=recipe_name,updates=updates,development=development,
                                thresholds=thresholds,final=final)


class Study:
    def __init__(self, plan, folder, reader, program, torch, env):
        self.plan = plan
        self.updates = plan["updates"]
        self.folder = folder
        self.reader = reader
        self.program = program
        self.torch = torch
        self.env = env
        self.final_prompts = prompts(reader.tests[plan["final"]],reader)
        self.development_prompts = prompts(reader.tests[plan["development"]],reader)
        self.checks = []
        self.selected = None

    def checkpoint_path(self, step):
        return self.folder / f"step-{step}.model.json"

    def evaluate(self, case_name, path, filename):
        report = assess(self.reader.tests[case_name],self.reader,self.program,path,self.torch,self.env)
        checkpoint_write(self.folder/filename,report)
        return dict(step=report["model_step"], model_digest=report["model_digest"],
                    metrics=report["metrics"], passed=report["passed"], report=filename)

    def evaluate_step(self, step, path):
        check = self.evaluate(self.plan["development"],path,f"development-{step}.json")
        metrics = check["metrics"]
        check["qualifies"] = all(metrics[k]["total"] and metrics[k]["correct"] / metrics[k]["total"] >= threshold
                                 for k,threshold in self.plan["thresholds"].items())
        self.checks.append(check)
        if self.selected is None and check["qualifies"]:
            self.selected = step
            path.rename(self.folder/"selected.model.json")
            return True
        path.unlink()
        return False


def run_study(opt, reader, program, torch, env):
    from .recipe import build
    plan = reader.studies.get(opt.case)
    if not plan:
        raise Fault("E-STUDY","Select a declared study.",expected=list(reader.studies))
    target = Path(opt.out).resolve()
    if target.exists():
        raise Fault("E-ARTIFACT","Use a new output directory for the study.",actual=str(target))
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp)/"run"
        folder.mkdir()
        study = Study(plan,folder,reader,program,torch,env)
        opts = SimpleNamespace(source=opt.source,recipe=plan["recipe"],checkpoint_study=study,
                               model_out=None,adapter_out=None,checkpoint=None,resume=None,max_steps=study.updates[-1])
        training = build(opts,reader,program,torch,env)
        final = None
        if study.selected is not None:
            final = study.evaluate(plan["final"],folder/"selected.model.json","final.json")
        report = dict(format="axl-checkpoint-study-1",study=opt.case,source_digest=reader.source_digest(),
                      plan=plan,trained_updates=training["step"],development=study.checks,
                      selected_step=study.selected,selected_model="selected.model.json" if final else None,
                      resume_checkpoint="selected.axlc" if final else None,final=final,
                      passed=bool(final and final["passed"]),environment=env)
        checkpoint_write(folder/"study.json",report)
        folder.rename(target)
    return report
