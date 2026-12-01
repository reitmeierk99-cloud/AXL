"""Fixed-budget paired study, saved-weight evaluation and receipt comparison."""
from copy import copy
from dataclasses import asdict, replace
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import re
from .cli import checkpoint_write, digest
from .ir import Fault
from .model_spec import count_literal
from .tool_tables import assess


def parse_experiment(reader):
    name = reader.name()
    if name in reader.experiments:
        raise Fault("E-EXPERIMENT","Duplicate experiment name.",actual=name)
    reader.take("{")
    plan = {}
    for key in ("baseline","candidate","test"):
        reader.take(key)
        plan[key] = reader.name()
    reader.take("updates")
    plan["updates"] = count_literal(reader)
    if reader.accept("seeds"):
        reader.take("[")
        seeds = [count_literal(reader)]
        while reader.accept(","):
            seeds.append(count_literal(reader))
        reader.take("]")
        plan["seeds"] = validated_seeds(seeds)
    reader.take("}")
    if plan["baseline"] == plan["candidate"]:
        raise Fault("E-EXPERIMENT","Select two distinct studies.")
    for key in ("baseline","candidate"):
        study = reader.studies.get(plan[key])
        if not study or study["final"] != plan["test"] or study["updates"][-1] != plan["updates"]:
            raise Fault("E-EXPERIMENT","Both studies need the shared final table and update budget.",actual=plan[key])
    reader.experiments[name] = plan


def validated_seeds(seeds):
    if not seeds or len(seeds) != len(set(seeds)) or any(not 0 <= s < 2**64 for s in seeds):
        raise Fault("E-EXPERIMENT", "Use distinct unsigned 64-bit sampler seeds.")
    return list(seeds)


def host_details(torch, env):
    from . import __version__
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                cpu = value.strip()
                break
    return dict(env, axl=__version__, cpu=cpu, os=platform.platform(), threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads())


def settings(reader,study):
    recipe = asdict(reader.recipes[study["recipe"]])
    for name,table in (recipe.pop("turn_tables") or {}).items():
        recipe[name+"_content"] = digest(table["groups"])
    return dict(recipe=recipe,study={k:v for k,v in study.items() if k!="recipe"})


def summary(row):
    transcript = row.get("transcript") or {}
    reply = transcript.get("reply") or transcript.get("first") or {}
    return dict(passed=row["passed"],stage=row.get("failed_stage"),call=transcript.get("call"),
                outcome=transcript.get("outcome"),reply=reply.get("continuation"))


def pair(reports,case,case_id,budget):
    # Require every row in the declared table exactly once, independent of file order.
    expected = {f"{g['name']}/{i}/{j}" for g in case.groups for i in range(1,len(g["keys"])+1)
                for j in range(1,len(g["outcomes"])+1)}
    rows = []
    for report in reports:
        if (not isinstance(report,dict) or report.get("case_id")!=case_id or report.get("model_step")!=budget
                or not re.fullmatch(r"[0-9a-f]{64}",str(report.get("model_digest","")))):
            raise Fault("E-EXPERIMENT","Table identity, endpoint step or model digest differs.")
        values = report.get("rows")
        if not isinstance(values,list) or any(not isinstance(r,dict) or not isinstance(r.get("row"),str)
                or type(r.get("passed")) is not bool for r in values):
            raise Fault("E-EXPERIMENT","Invalid endpoint rows.")
        indexed = {r["row"]:r for r in values}
        if set(indexed)!=expected or len(indexed)!=len(values):
            raise Fault("E-EXPERIMENT","Pairing requires a complete table with unique row identifiers.")
        rows.append(indexed)
    outcomes = {(False,True):"gained",(True,False):"lost",(True,True):"unchanged_pass",(False,False):"unchanged_fail"}
    counts = dict.fromkeys(outcomes.values(),0)
    result = []
    for key,a in rows[0].items():
        b = rows[1][key]
        fields = ("expected_call","expected_args","expected_outcome","expected_answer","tags")
        if any(a.get(k)!=b.get(k) for k in fields):
            raise Fault("E-EXPERIMENT","Expected behavior differs between reports.",actual=key)
        status = outcomes[a["passed"],b["passed"]]
        counts[status] += 1
        result.append(dict(row=key,status=status,expected={k:a.get(k) for k in fields},
                           baseline=summary(a),candidate=summary(b)))
    return dict(counts=counts,rows=result)


def experiment(opt,reader,program):
    plan = reader.experiments.get(opt.case)
    if not plan:
        raise Fault("E-EXPERIMENT","Choose a declared experiment.",expected=list(reader.experiments))
    cli_seeds = getattr(opt, "seeds", None)
    seeds = validated_seeds(cli_seeds) if cli_seeds is not None else plan.get("seeds")
    if not seeds or (opt.out is None and cli_seeds is None):
        return single_pair(opt, reader, program, plan)
    if not opt.out:
        raise Fault("E-EXPERIMENT", "A seed sweep trains fresh pairs and requires --out.")
    out = Path(opt.out).resolve()
    if out.exists():
        raise Fault("E-ARTIFACT", "Use a new experiment output directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)/"sweep"
        folder.mkdir()
        runs, cases = [], {}
        for seed in seeds:
            seeded = copy(reader)
            seeded.recipes = reader.recipes.copy()
            for side in ("baseline", "candidate"):
                name = reader.studies[plan[side]]["recipe"]
                seeded.recipes[name] = replace(reader.recipes[name], seed=seed)
            label = f"seed-{seed}"
            args = copy(opt)
            args.out = folder/label
            pair_result = single_pair(args, seeded, program, plan, seed=seed)
            counts = pair_result["counts"]
            runs.append(dict(seed=seed, comparison=f"{label}/comparison.json", counts=counts,
                             net_gain=counts["gained"]-counts["lost"], environment=pair_result["environment"]))
            for row in pair_result["rows"]:
                by_status = cases.setdefault(row["row"], {k:[] for k in counts})
                by_status[row["status"]].append(seed)
        result = dict(format="axl-seed-sweep-1", experiment=opt.case, seeds=seeds, updates=plan["updates"],
                      source_digest=reader.source_digest(), table_id=pair_result["table_id"], runs=runs,
                      mean_net_gain=sum(run["net_gain"] for run in runs)/len(runs),
                      cases=cases, consistent_gains=[k for k,v in cases.items() if v["gained"]==seeds],
                      consistent_losses=[k for k,v in cases.items() if v["lost"]==seeds])
        checkpoint_write(folder/"comparison.json", result)
        folder.rename(out)
    return result


def single_pair(opt, reader, program, plan, *, seed=None):
    from .checkpoint_study import run_study
    from .cli import environment
    from .dataset import read_json
    from .identity import Graph
    case = reader.tests[plan["test"]]
    cid = Graph(reader).cases[case.name]
    sides = ("baseline","candidate")
    configs = [settings(reader,reader.studies[plan[k]]) for k in sides]
    differences = {f"{section}.{k}":dict(baseline=configs[0][section].get(k),candidate=configs[1][section].get(k))
                   for section in ("recipe","study") for k in sorted(configs[0][section].keys()|configs[1][section].keys())
                   if configs[0][section].get(k)!=configs[1][section].get(k)}
    header = dict(format="axl-experiment-1",experiment=opt.case,source_digest=reader.source_digest(),
                  table_id=cid,updates=plan["updates"],declared_differences=differences)
    def compare(reports,mode):
        return dict(header,mode=mode,model_digests=[r.get("model_digest") for r in reports],
                    **pair(reports,case,cid,plan["updates"]))
    if opt.reports:
        return compare([read_json(p) for p in opt.reports],"saved_reports")
    torch,env = environment()
    if seed is not None:
        header.update(seed=seed, environment=host_details(torch, env))
    def endpoint(path):
        return dict(assess(case,reader,program,path,torch,env),case_id=cid)
    if opt.models:
        return compare([endpoint(p) for p in opt.models],"saved_models")
    out = opt.out.resolve()
    if out.exists():
        raise Fault("E-ARTIFACT","Use a new experiment output directory.")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"experiment"
        folder.mkdir()
        reports = []
        for side in sides:
            dest = folder/side
            args = SimpleNamespace(source=opt.source,case=plan[side],out=dest,keep_last=True)
            study = run_study(args,reader,program,torch,env)
            result = endpoint(dest/study["last_model"])
            if result["model_digest"] != study["development"][-1]["model_digest"]:
                raise Fault("E-EXPERIMENT","Endpoint differs from the last measured checkpoint.")
            checkpoint_write(dest/"endpoint.json",result)
            reports.append(result)
        result = compare(reports,"trained")
        checkpoint_write(folder/"comparison.json",result)
        folder.rename(out)
    return result
