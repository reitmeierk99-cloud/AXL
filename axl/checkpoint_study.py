"""Select the first qualifying saved model using development cases only."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

from .cli import checkpoint_write, digest
from .dataset import model_roots
from .phase_profile import phase
from .ir import Fault
from .tool_tables import ToolTable, assess, expand, items


def prompts(case, reader):
    fields = reader.tool_contracts[reader.tool_fixtures[case.fixture].tool]["arguments"]
    return {expand(group["prompt"], {"arg."+name:v for name,v in zip(fields,args)})
            for group in case.groups for args in group["keys"]}


def parse_study(reader):
    name = reader.name()
    if name in reader.studies:
        raise Fault("E-STUDY","Duplicate checkpoint study.",actual=name)
    reader.take("for")
    recipe_name = reader.name()
    recipe = reader.recipes.get(recipe_name)
    if not recipe or not recipe.text or recipe.adapter or recipe.select:
        raise Fault("E-STUDY","Choose a full-weight text recipe without another checkpoint selector.")
    if reader.accept("uses"):
        parent = reader.name()
        if parent not in reader.studies:
            raise Fault("E-STUDY", "Reuse a preceding study.", actual=parent)
        template = reader.studies[parent]
        updates, development, final = template["updates"], template["development"], template["final"]
        thresholds, gates = template["thresholds"], template.get("groups", [])
        rules = template.get("reservations", [])
        if rules and (set(recipe.turn_tables or {}) != {"corpus", "validation"}
                      or recipe.objective != reader.recipes[template["recipe"]].objective):
            raise Fault("E-SPLIT", "Reuse reservations with generated tables for the same tool.")
    else:
        updates, development, final, thresholds, gates, rules = study_body(reader, recipe)
    from .conversation_tables import validate_splits, examples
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
    for case in (dev,reader.tests[final]):
        if gates:
            tool = reader.tool_fixtures[case.fixture].tool
            seen = set()
            for g,row in examples(case.groups,tool,reader.tool_contracts[tool]):
                # Equal prompt and outcome are the same intervention, even if the author changes the expected reply.
                key = digest({k:v for k,v in row.items() if k!="answer"})
                if key in seen:
                    raise Fault("E-STUDY","Repeated intervention in a capability table.",actual=row)
                seen.add(key)
            labels = {tag for g in case.groups for tag in g["tags"]}
            for gate in gates:
                if gate["tag"] not in labels:
                    raise Fault("E-STUDY","Each required group must appear in both evaluation tables.",actual=gate["tag"])
    if rules:
        validate_splits(reader,recipe,dev,reader.tests[final],rules)
    reader.studies[name] = dict(recipe=recipe_name,updates=updates,development=development,
                                thresholds=thresholds,final=final)
    if gates:
        reader.studies[name]["groups"] = gates
    if rules:
        reader.studies[name]["reservations"] = rules


def study_body(reader, recipe):
    from .model_spec import count_literal
    from .testing import number
    reader.take("{")
    reader.take("updates")
    updates = items(reader,lambda: count_literal(reader))
    if updates[0] < 1 or updates != sorted(updates):
        raise Fault("E-STUDY","Update numbers must be positive and strictly increasing.")
    reader.take("development")
    development = reader.name()
    thresholds = {}
    gates = []
    while reader.accept("require"):
        tag = reader.name() if reader.accept("group") else None
        metric = reader.name()
        reader.take(">=")
        cutoff = number(reader)
        if metric not in ("arguments","answer","end_to_end") or not 0 <= cutoff <= 1:
            raise Fault("E-STUDY","Use a distinct supported rate and a threshold from zero to one.")
        if tag is None:
            if metric in thresholds:
                raise Fault("E-STUDY","Duplicate metric threshold.",actual=metric)
            thresholds[metric] = cutoff
        else:
            reader.take("cases")
            minimum = count_literal(reader)
            if minimum<1 or any((g["tag"],g["metric"])==(tag,metric) for g in gates):
                raise Fault("E-STUDY","Use a positive case minimum and unique group metric.")
            gates.append(dict(tag=tag,metric=metric,rate=cutoff,cases=minimum))
    if not thresholds and not gates:
        raise Fault("E-STUDY","Declare at least one development threshold.")
    reader.take("final")
    final = reader.name()
    from .conversation_tables import parse_reservation
    rules = []
    while reader.accept("reserve"):
        rules.append(parse_reservation(reader,recipe))
    reader.take("}")
    return updates, development, final, thresholds, gates, rules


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
        self.keep_last = False
        from .exposure import Exposure
        self.exposure = Exposure()

    def checkpoint_path(self, step):
        return self.folder / f"step-{step}.model.json"

    def evaluate(self, case_name, path, filename):
        with phase("evaluation"):
            report = assess(self.reader.tests[case_name],self.reader,self.program,path,self.torch,self.env)
        gates = self.plan.get("groups",[])
        verdicts = []
        for gate in gates:
            score = report["capabilities"][gate["tag"]][gate["metric"]]
            enough = score["total"] >= gate["cases"]
            meets_rate = bool(score["total"] and score["correct"]/score["total"] >= gate["rate"])
            verdicts.append(dict(**gate,**score,passed=enough and meets_rate,
                                 minimum_met=enough,rate_met=meets_rate))
        global_pass = all(report["metrics"][k]["total"] and
                          report["metrics"][k]["correct"]/report["metrics"][k]["total"] >= cutoff
                          for k,cutoff in self.plan["thresholds"].items())
        qualifies = global_pass and all(g["passed"] for g in verdicts)
        if gates:
            report.update(requirements=verdicts,qualifies=qualifies)
        checkpoint_write(self.folder/filename,report)
        return dict(step=report["model_step"], model_digest=report["model_digest"],
                    metrics=report["metrics"], passed=report["passed"], report=filename, qualifies=qualifies,
                    **({"requirements":verdicts} if gates else {}))

    def evaluate_step(self, step, path):
        check = self.evaluate(self.plan["development"],path,f"development-{step}.json")
        if self.exposure.active:
            check["exposure"] = self.exposure.snapshot()
        self.checks.append(check)
        if self.selected is None and check["qualifies"]:
            self.selected = step
            path.rename(self.folder/"selected.model.json")
            return True
        if self.keep_last and step==self.updates[-1]:
            path.rename(self.folder/"last.model.json")
        else:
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
        study.keep_last = getattr(opt,"keep_last",False)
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
        if final and "groups" in plan:
            # Apply the same declared acceptance criteria to the selected artifact.
            report["passed"] = final["qualifies"]
        if study.keep_last:
            report["last_model"] = "selected.model.json" if study.selected==study.updates[-1] else "last.model.json"
        checkpoint_write(folder/"study.json",report)
        folder.rename(target)
    return report
