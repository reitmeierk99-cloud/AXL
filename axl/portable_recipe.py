"""Numeric minibatch recipes using the standard-library f64 interpreter."""
import math
from pathlib import Path
from types import SimpleNamespace

from .authoring import resolved_initializers
from .dataset import load, model_roots, read_dataset, read_json, save, validate_saved
from .identity import Graph
from .ir import Fault, Record
from .portable import NAME, flatten, run_inputs
from .portable_adamw import PortableAdamW
from .recipe import group_rates, parameter_types, selection
from .rows import PORTABLE_SAMPLER, SEQUENTIAL, portable_order
from .runtime import bind, input_shape
from .training_controls import Schedule, Selection, choose_recipe

ENV = dict(backend=NAME,device="cpu",dtype="f64")
CHECKPOINT = "axl-stdlib-recipe-sgd-1"


def check_recipe(reader, recipe):
    from .targets import target_plan
    name = next(name for name, value in reader.recipes.items() if value is recipe)
    plan = target_plan(SimpleNamespace(recipe=name,target=NAME),reader)
    if not plan["passed"]:
        raise Fault("E-CAPABILITY","Recipe exceeds stdlib-cpu capabilities.", blockers=plan["blockers"])


def column_rows(value, indices):
    if isinstance(value,list):
        return [value[i] for i in indices]
    stride = math.prod(value["shape"][1:])
    return dict(shape=[len(indices),*value["shape"][1:]],data=[
        x for i in indices for x in value["data"][i*stride:(i+1)*stride]])


def parameter_tree(fn, values):
    def subtree(path,typ):
        if isinstance(typ,Record):
            return {field:subtree(path+"."+field,t) for field,t in typ.fields}
        value=values[path]
        return value if isinstance(value, dict) else dict(shape=list(input_shape(value)),data=flatten(value))
    return {n:subtree(n,t) for n,t in fn.params.items() if isinstance(t,Record)}


def predict(opt,reader,program):
    if opt.adapter or opt.entry not in program:
        raise Fault("E-CAPABILITY","Choose a declared prediction entry without an adapter.")
    fn = program[opt.entry]
    inputs = read_json(opt.inputs)
    inputs, step = saved_inputs(opt.model, reader, fn, inputs)
    result = run_inputs(SimpleNamespace(action="run",entry=fn.name),reader,program,inputs)
    return dict(entry=fn.name,model_step=step,result=result["result"],environment=ENV)


def saved_inputs(path, reader, fn, inputs):
    model = load(path,"axl-model-2")
    validate_saved(model,reader,fn,ENV)
    if not isinstance(inputs,dict) or inputs.keys() & model["parameters"].keys():
        raise Fault("E-INPUT","Expected data columns without model weights.")
    return inputs | model["parameters"], model["step"]


def build(opt,reader,program):
    name,recipe = choose_recipe(opt.recipe,reader)
    check_recipe(reader,recipe)
    fn = program[recipe.loss]
    roots = model_roots(fn)
    chosen = selection(fn,recipe.trainable,recipe.exclude)["trainable"]
    probe = opt.action=="probe"
    out = None if probe else (opt.model_out or Path(name+".model.json"))
    checkpoint = getattr(opt,"checkpoint",None)
    if getattr(opt,"adapter_out",None):
        raise Fault("E-USAGE","Use --model-out for numeric training.")
    data_path = opt.source.parent/recipe.dataset
    manifest = read_json(data_path)
    if not isinstance(manifest,dict) or manifest.get("format")!="axl-dataset-1":
        raise Fault("E-CAPABILITY","The portable backend requires axl-dataset-1.")
    cfg = SimpleNamespace(source=opt.source,dataset=data_path,controls=recipe,
                          initializers=resolved_initializers(reader,fn) if recipe.use_native else None)
    train,valid,dataset_id,paths = read_dataset(cfg,fn,roots,None)
    protected = {opt.source.resolve(),data_path.resolve(),*reader.assets,*reader.dependencies,*paths}
    for path in (out,checkpoint):
        if path:
            if path.resolve() in protected or (path==out and opt.resume and path.resolve()==opt.resume.resolve()):
                raise Fault("E-ARTIFACT","Output overlaps a source, dataset or another artifact.")
            protected.add(path.resolve())
    schedule=Schedule.resolve(len(train.ids),recipe,recipe)
    sampler=PORTABLE_SAMPLER if recipe.shuffle else SEQUENTIAL
    signature=dict(source=reader.source_digest(),dataset=dataset_id,recipe=name,sampler=sampler)
    params={n:train.args[n] for n in roots}
    choice = Selection(recipe) if recipe.select else None
    scales = group_rates(recipe, chosen)
    adamw = None
    kind = CHECKPOINT
    if recipe.optimizer=="adamw":
        types = parameter_types(fn)
        shapes = {n: (types[n] if isinstance(train.leaves[n],dict) and "init" in train.leaves[n]
                      else input_shape(train.leaves[n])) for n in chosen}
        adamw = PortableAdamW(recipe,shapes)
        kind = "axl-stdlib-recipe-adamw-1"
    step=0
    if opt.resume:
        state=load(opt.resume,kind)
        step=state.get("step")
        if (state.get("signature")!=signature or type(step) is not int or not 0<=step<=schedule.total
                or state.get("cursor")!=list(divmod(step,schedule.batches)) or
                not isinstance(state.get("parameters"),dict) or state["parameters"].keys()!=params.keys()):
            raise Fault("E-CHECKPOINT","Portable recipe checkpoint differs from this run.")
        params=state["parameters"]
        bind(fn,train.args|params)
        if choice:
            choice.restore(state.get("selection"), schedule, step, recipe.eval_every)
            if choice.weights is not None:
                if choice.weights.keys() != parameter_types(fn).keys():
                    raise Fault("E-CHECKPOINT", "Invalid selected parameter names.")
                try:
                    for value in choice.weights.values():
                        input_shape(value)
                    bind(fn, train.args | parameter_tree(fn, choice.weights))
                except Fault as exc:
                    raise Fault("E-CHECKPOINT","Invalid selected parameter payload.",detail=exc.data) from exc
        if adamw:
            adamw.restore(state.get("moments"))
    limits=[1] if probe else [v for v in (opt.max_steps,opt.max_batches) if v is not None]
    if any(v<1 for v in limits):
        raise Fault("E-USAGE","Update limits must be positive.")
    stop=min(schedule.total,step+min(limits)) if limits else schedule.total
    kernel=SimpleNamespace(action="train",entry=fn.name,steps=1,lr=recipe.lr,trainable=chosen,exclude=[],
                           observe_grad=[],model_out=None,checkpoint=None,resume=None)
    kernel.gradient_mode = getattr(opt, "gradient_mode", "reverse")
    updates, metrics = [], []
    epoch_cached=None
    while step<stop and not (choice and choice.stopped):
        epoch,batch=divmod(step,schedule.batches)
        if epoch!=epoch_cached:
            order=portable_order(len(train.ids),recipe.seed,epoch) if recipe.shuffle else range(len(train.ids))
            epoch_cached=epoch
        indices=order[batch*recipe.batch_size:(batch+1)*recipe.batch_size]
        columns={n:column_rows(v,indices) for n,v in train.args.items() if n not in roots}
        kernel.audit_initial = getattr(opt, 'audit_updates',False) and not updates
        result=run_inputs(kernel,reader,program,params|columns,adamw=adamw,completed_steps=step,scales=scales)
        weights={n:result["values"][n] for n in parameter_types(fn)}
        info=result["steps"][0]
        step+=1
        if probe:
            return probe_report(fn,params,columns,weights,info,step,len(indices))
        params=parameter_tree(fn,weights)
        if opt.audit_updates:
            updates.append(dict(epoch=epoch+1,batch=batch+1,ids=[train.ids[i] for i in indices],step=step,
                **({"initial_weights":result["initial_weights"]} if kernel.audit_initial else {}),
                learning_rates={n:recipe.lr*scales.get(n,1.) for n in chosen},
                loss=info["loss"],after=info["after"],gradients=info["gradients"],weights=weights,
                **({"moments":adamw.snapshot()} if adamw else {})))
        elif opt.trace_updates:
            updates.append(dict(step=step,lr=recipe.lr,rows=len(indices)))
        if step%schedule.batches==0 and ((epoch+1)%recipe.eval_every==0 or step==schedule.total):
            metric=dict(epoch=epoch+1)
            for label,split in (("training",train),("validation",valid)):
                for suffix,entry in (("loss",fn.name),(recipe.metric,recipe.metric)):
                    if entry:
                        runner=SimpleNamespace(action="run",entry=entry)
                        metric[label+"_"+suffix]=run_inputs(runner,reader,program,split.args|params)["result"]
            metrics.append(metric)
            if choice:
                choice.observe(metric, step, weights, encode=lambda value: value)
        if checkpoint:
            save(checkpoint,kind,dict(step=step,cursor=list(divmod(step,schedule.batches)),
                                     signature=signature,parameters=params,
                                     **({"selection":dict(choice.report(),weights=choice.weights)} if choice else {}),
                                     **({"moments":adamw.snapshot()} if adamw else {})))
    if probe:
        raise Fault("E-PROBE","No optimizer update remains at this checkpoint.")
    model_step = step if not choice else (choice.best["step"] if choice.best else None)
    if model_step is not None:
        exported = parameter_tree(fn, choice.weights) if choice else params
        save(out,"axl-model-2",dict(source=reader.source_digest(),identity=Graph(reader).contract(roots),
            roots=roots,environment=ENV,parameters=exported,step=model_step))
    result=dict(recipe=name,model=str(out.resolve()) if model_step is not None else None,
                step=step, model_step=model_step, complete=step==schedule.total or bool(choice and choice.stopped))
    if choice:
        if opt.brief:
            result.update(selected=choice.best,early_stopped=choice.stopped)
        else:
            result["selection"] = choice.report()
    if not opt.brief:
        result.update(sampler=sampler,environment=ENV,metrics=metrics,training_rows=len(train.ids),
                      validation_rows=len(valid.ids))
        if updates:
            result["updates"]=updates
    return result


def probe_report(fn,before,columns,weights,info,step,rows):
    parameters={}
    for name,value in weights.items():
        original=before
        for field in name.split("."):
            original=original[field]
        after=flatten(value)
        if isinstance(original,dict) and "init" in original:
            from .portable_init import initial_values
            old = initial_values(parameter_types(fn)[name], original)
        else:
            old=flatten(original["data"] if isinstance(original,dict) else original)
        gradient=info["gradients"].get(name)
        parameters[name]=dict(trainable=gradient is not None,changed=old!=after,device="cpu",
            gradient_norm=math.hypot(*flatten(gradient)) if gradient is not None else None,
            update_norm=math.dist(old,after))
    sample={}
    for n,v in columns.items():
        sample[n]=dict(shape=list(input_shape(v)),device="cpu",
                       first_row_prefix=flatten(v[0] if isinstance(v,list) else column_rows(v,[0])["data"])[:16])
    changed=[n for n,p in parameters.items() if p["trainable"] and p["changed"]]
    frozen=all(not p["changed"] for p in parameters.values() if not p["trainable"])
    return dict(status="executed",passed=frozen,step=step,microbatches=1,rows=rows,environment=ENV,backend=NAME,
        loss_before=info["loss"],loss_after=info["after"],sample=sample,parameters=parameters,
        frozen_unchanged=frozen,changed_trainable=changed,warnings=[] if changed else ["No selected parameter changed."])

