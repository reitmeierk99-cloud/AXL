"""Verify a complete portable numeric recipe and its resumed continuation through public commands."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .backend_verify import compare, fresh
from .cli import command, options
from .dataset import model_roots, read_json, split_inputs
from .ir import Fault
from .portable_recipe import check_recipe
from .rows import split_file
from .training_controls import choose_recipe


def compare_updates(reference,candidate,opt,phase):
    for a,b in zip(reference,candidate):
        site=dict(phase_name=phase,epoch=a["epoch"],batch=a["batch"],step=a["step"])
        for key in ("epoch","batch","step","ids"):
            if a[key]!=b[key]:
                if key=="ids":
                    left,right=a[key],b[key]
                    index=next((i for i,(x,y) in enumerate(zip(left,right)) if x!=y),min(len(left),len(right)))
                    site.update(row_in_batch=index+1,expected_id=left[index] if index<len(left) else None,
                                actual_id=right[index] if index<len(right) else None)
                raise Fault("E-VERIFY","Sampler position or row order differs.","verify",**site,
                            field=key,expected=a[key],actual=b[key])
        keys = ["loss","gradients"]
        if "moments" in a or "moments" in b:
            if "moments" not in a or "moments" not in b:
                raise Fault("E-VERIFY","Missing optimizer state.","verify",**site,field="moments")
            keys.append("moments")
        for key in (*keys,"weights","after"):
            try:
                compare(a[key],b[key],opt,phase,(key,))
            except Fault as exc:
                exc.data.update(site,ids=a["ids"])
                path = exc.data.get("path",[])
                if key=="moments" and len(path)>=3:
                    exc.data.update(field=path[1],parameter=path[2])
                raise
    if len(reference)!=len(candidate):
        unpaired=(reference if len(reference)>len(candidate) else candidate)[min(len(reference),len(candidate))]
        raise Fault("E-VERIFY","Update counts differ.","verify",check=phase,
                    expected=len(reference),actual=len(candidate),epoch=unpaired["epoch"],
                    batch=unpaired["batch"],step=unpaired["step"],ids=unpaired["ids"])


def verify_recipe(opt,reader,program):
    if (set(opt.backends or ())!={"torch-cpu","stdlib-cpu"} or opt.model or opt.inputs or opt.trainable or opt.direction
            or any(not math.isfinite(t) or t<0 for t in (opt.atol,opt.rtol))):
        raise Fault("E-USAGE","Recipe verification uses both CPU backends, recipe-defined inputs and parameters, and finite nonnegative tolerances.")
    name,recipe=choose_recipe(opt.recipe,reader)
    check_recipe(reader,recipe)
    loss=program[recipe.loss]
    path=opt.source.parent/recipe.dataset
    manifest=read_json(path)
    if not isinstance(manifest,dict) or manifest.get("format")!="axl-dataset-1" or not isinstance(manifest.get("validation"),str):
        raise Fault("E-DATASET","Choose an unsharded numeric validation split.")
    heldout=split_file(path.parent/manifest["validation"],recipe.fields)
    cols=split_inputs(heldout,loss)
    roots=model_roots(loss)
    choices=[n for n,fn in program.items() if n.endswith(".forward") and model_roots(fn)==roots
             and (fn.params.keys()-roots.keys())<=cols.keys()]
    entry=opt.prediction_entry or (choices[0] if len(choices)==1 else None)
    if entry not in program or model_roots(program[entry])!=roots or not (program[entry].params.keys()-roots.keys())<=cols.keys():
        raise Fault("E-ENTRY","Select a compatible --prediction-entry for validation inputs.",expected=choices)
    def invoke(argv):
        return command(options(argv))
    source=str(opt.source.resolve())
    runs={}
    with TemporaryDirectory() as tmp:
        directory=Path(tmp)
        inputs=directory/"heldout.json"
        inputs.write_text(json.dumps({k:cols[k] for k in program[entry].params if k not in roots}),encoding="utf-8")
        for backend in opt.backends:
            full=directory/(backend+".model")
            argv=["build",source,"--recipe",name,"--target",backend,"--audit-updates"]
            result=invoke([*argv,"--model-out",str(full)])
            pred=["predict",source,"--entry",entry,"--target",backend,"--inputs",str(inputs),"--model"]
            prediction=invoke([*pred,str(full)])["result"]
            runs[backend]=(result,prediction,argv,pred)
        left,right=opt.backends
        a,b=runs[left][0],runs[right][0]
        if a["sampler"]!=b["sampler"]:
            raise Fault("E-VERIFY","Sampler identities differ.","verify",expected=a["sampler"],actual=b["sampler"])
        try:
            compare_updates(a["updates"],b["updates"],opt,"backend")
        except Fault as exc:
            if exc.data.get("path",[None])[0] in ("loss","after"):
                owner=reader.owners.get(loss.name,reader)
                offset=owner.targets["return:"+loss.name][0]
                exc.data["location"]=dict(reader.location(offset,function=loss.name),definition=loss.name)
            raise
        compare(runs[left][1],runs[right][1],opt,"held-out predictions")
        if a["step"]<2:
            raise Fault("E-VERIFY","Choose a recipe with at least two updates for the restart comparison.")
        for backend,(result,prediction,argv,pred) in runs.items():
            checkpoint=str(directory/(backend+".json"))
            resumed_model=str(directory/(backend+".resumed"))
            first=invoke([*argv,"--model-out",resumed_model,"--max-steps","1","--checkpoint",checkpoint])
            resumed=fresh([*argv,"--model-out",resumed_model,"--resume",checkpoint])
            compare_updates(result["updates"],first["updates"]+resumed["updates"],opt,backend+" restart")
            compare(prediction,fresh([*pred,resumed_model])["result"],opt,backend+" reloaded prediction")
        steps=a["updates"]
        return dict(passed=True,recipe=name,optimizer=recipe.optimizer,prediction_entry=entry,backends=opt.backends,sampler=a["sampler"],
            updates_checked=len(steps),epochs=recipe.epochs,validation_ids=heldout["ids"],predictions=runs[left][1],
            checkpoint_after=1,next_ids=steps[1]["ids"],fresh_process_resume=True,
            first_update=steps[0],final_update=steps[-1],atol=opt.atol,rtol=opt.rtol)

