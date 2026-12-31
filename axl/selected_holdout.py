"""Read-only final test scoring of a packed-base, validation-selected LoRA."""
from types import SimpleNamespace

from .bounded_loss import BoundedLossPlan
from .cli import digest
from .dataset import bind_model_payload, bind_split, load, read_json, split_inputs, validate_saved
from .ir import Fault
from .rows import split_file
from .runtime import execute, tensor
from .training_controls import Schedule, Selection, choose_recipe
from .weight_store import bound_base_key, read_store


def identity(condition, message):
    if not condition:
        raise Fault("E-HOLDOUT-IDENTITY", message, "bind")


def verify_selection(opt, reader, program, torch, env, *, require_test=True):
    """The caller supplies the trusted completed training checkpoint separately.

    Checksum validation and agreement with selection state are not a signature
    or evidence that an adversarial caller cannot rewrite both artifacts.
    """
    mixed_policy = getattr(opt,"mixed_storage",None)
    if mixed_policy is not None and (reader.precision!="f32" or opt.bounded_loss_rows is not None
                                      or opt.bounded_eval_examples is not None):
        raise Fault("E-HOLDOUT-GATE","Mixed holdout requires its exact CPU f32 storage policy, without separate evaluation flags.")
    if opt.bounded_eval_examples is not None and (
            opt.bounded_eval_examples <= 0 or opt.bounded_loss_rows is None):
        raise Fault("E-EVAL-GATE","Positive evaluation examples require --bounded-loss-rows.")
    if opt.bounded_loss_rows is not None and opt.bounded_loss_rows <= 0:
        raise Fault("E-LOSS-GATE","Bounded loss requires positive tile rows.")
    name, recipe = choose_recipe(opt.recipe,reader)
    if (not recipe.adapter or not recipe.dataset or recipe.corpus or recipe.metric
            or recipe.select != ("min","loss") or not recipe.from_model):
        raise Fault("E-HOLDOUT-GATE","Choose a packed-base adapter recipe with validation loss selection.")
    if opt.model.suffix.lower() != ".axlw":
        raise Fault("E-HOLDOUT-GATE","Supply the packed .axlw base used for training.")
    adapter = reader.adapters[recipe.adapter]
    fn = program[recipe.loss]
    # Restrict even dense scoring to exactly the comparable tied-head loss
    # pattern. The proof does not execute or alter the dense path.
    plan = (None if mixed_policy is not None else
            BoundedLossPlan(program,fn,adapter,opt.bounded_loss_rows or 1,
                            eval_examples=opt.bounded_eval_examples))
    base = read_store(opt.model)
    saved = load(opt.adapter,"axl-adapter-1")
    state = load(opt.checkpoint,"axl-fit-1")
    sig = state.get("signature")
    identity(isinstance(sig,dict),"Missing training checkpoint signature.")
    mixed_checkpoint = (isinstance(sig.get("loss_execution"),dict)
                        and sig["loss_execution"].get("mode")=="mixed-loss-v1")
    if (mixed_checkpoint or "mixed_base_content_sha256" in sig) and mixed_policy is None:
        raise Fault("E-HOLDOUT-GATE","Supply the exact --mixed-storage policy used for this checkpoint.")
    if mixed_policy is not None:
        from .factorized_lora import MODE
        from .mixed_storage import MixedRecipeLoss
        if recipe.from_weights or not recipe.from_model.lower().endswith(".axlw"):
            raise Fault("E-HOLDOUT-GATE","Mixed holdout requires the ordinary packed from_model recipe.")
        plan=MixedRecipeLoss(mixed_policy,program,fn,adapter)
        identity(mixed_checkpoint and sig["loss_execution"]==plan.signature
                 and sig.get("lora_execution")==MODE,
                 "Mixed storage policy or execution mode differs from training.")
        validate_saved(base,reader,fn,env,match_entry=False)
        validate_saved(base,reader,program[adapter.entry],env)
    base_digest = digest(base)
    lineage = dict(parent_digest=base_digest,parent_step=base["step"],recipe=name,
                   trainable=sorted(recipe.trainable))
    identity(all(sig.get(key)==value for key,value in {
        "source":reader.source_digest(),"entry":fn.name,"environment":env,
        "base_storage":"axlw-1","lineage":lineage,"adapter":adapter.contract(),
        "trainable":sorted(recipe.trainable)}.items()),
        "Checkpoint source, environment, base or adapter contract differs.")
    identity(all(saved.get(key)==value for key,value in {
        "name":recipe.adapter,"contract":adapter.contract(),"environment":env,
        "base_digest":base_digest}.items()),"Saved adapter is incompatible with the checkpoint base.")

    path = opt.source.parent/recipe.dataset
    manifest = read_json(path)
    required={"format","train","validation"}
    if require_test:
        required.add("test")
    if (not isinstance(manifest,dict) or not required<=set(manifest)<=required|{"test"}
            or manifest["format"]!="axl-dataset-1"
            or any(not isinstance(manifest[k],str) or not manifest[k].strip()
                   for k in manifest.keys()-{"format"})):
        raise Fault("E-SPLIT","Declare separate ordinary training and validation files"
                    + (" and a test file." if require_test else "."))
    paths = [(path.parent/manifest[key]).resolve() for key in ("train","validation","test") if key in manifest]
    if len(set(paths))!=len(paths):
        raise Fault("E-SPLIT","Reserve separate split files.")
    train,valid = (split_file(p,recipe.fields) for p in paths[:2])
    for raw in (train,valid):
        split_inputs(raw,fn)
    if set(train["ids"]) & set(valid["ids"]):
        raise Fault("E-SPLIT","Training, validation and final test IDs must be disjoint.")
    td,vd = digest(train),digest(valid)
    identity(sig.get("dataset")==digest([dict(manifest,parameters=base["parameters"]),td,vd]),
             "Training or validation data differs from the checkpoint.")
    schedule = Schedule.resolve(len(train["ids"]),recipe,recipe)
    seen,step = state.get("microbatches"),state.get("step")
    identity(type(seen) is int and type(step) is int and 0<seen<=schedule.epochs*schedule.batches
             and step==schedule.progress(seen)[0]
             and state.get("next")==dict(epoch=seen//schedule.batches,row=(seen%schedule.batches)*recipe.batch_size),
             "Checkpoint training cursor differs from the recipe.")
    choice = Selection(recipe)
    try:
        choice.restore(state.get("selection"),schedule,seen,recipe.eval_every)
    except Fault:
        raise Fault("E-HOLDOUT-IDENTITY","Checkpoint validation selection state is inconsistent.") from None
    identity(state["selection"]==dict(choice.report(),weights=choice.weights),
             "Checkpoint selection report differs from its reconstructed history.")
    identity(step==schedule.total or choice.stopped,"Complete training or its declared early stop before final scoring.")
    identity(choice.best is not None and type(saved.get("step")) is int and saved["step"]==choice.best["step"]
             and isinstance(saved.get("factors"),dict)
             and digest(saved["factors"])==digest(choice.weights),
             "Adapter is not the validation-selected checkpoint artifact.")
    shapes = adapter.factor_shapes()
    identity(saved["factors"].keys()==shapes.keys(),"Selected factor paths differ from the declaration.")
    factors = {k:tensor(v,torch) for k,v in saved["factors"].items()}
    identity(all(tuple(v.shape)==shapes[k] and torch.isfinite(v).all().item()
                 for k,v in factors.items()),"Selected factor shape or finite values differ.")
    # Verify the completed validation selection and the actual mixed base
    # before reading reserved test values. Retained leaves are loaded only once.
    if mixed_policy is not None:
        roots,dtypes=plan.load(base,torch)
        plan.check_frozen(roots,torch)
        actual_base=bound_base_key(base,roots,torch,logical_dtype=torch.float32)
        identity(saved.get("base_content_sha256")==actual_base
                 and sig.get("mixed_base_content_sha256")==actual_base,
                 "Actual mixed packed-base content differs.")
        plan.evidence["base_content_sha256"]=actual_base
    else:
        roots=dtypes=actual_base=None
    return SimpleNamespace(name=name,recipe=recipe,fn=fn,adapter=adapter,plan=plan,
        base=base,saved=saved,state=state,choice=choice,train=train,valid=valid,
        paths=paths,td=td,vd=vd,base_digest=base_digest,step=step,factors=factors,
        roots=roots,dtypes=dtypes,actual_base=actual_base)


def score(opt, reader, program, torch, env):
    selected=verify_selection(opt,reader,program,torch,env)
    name,recipe,fn,adapter,plan=(selected.name,selected.recipe,selected.fn,selected.adapter,selected.plan)
    base,saved,state,choice=(selected.base,selected.saved,selected.state,selected.choice)
    train,valid,paths,td,vd=(selected.train,selected.valid,selected.paths,selected.td,selected.vd)
    base_digest,step,factors=(selected.base_digest,selected.step,selected.factors)
    roots,dtypes,actual_base=(selected.roots,selected.dtypes,selected.actual_base)
    mixed_policy=getattr(opt,"mixed_storage",None)
    held=split_file(paths[2],recipe.fields)
    if set(held["ids"]) & (set(train["ids"]) | set(valid["ids"])):
        raise Fault("E-SPLIT","Training, validation and final test IDs must be disjoint.")
    if mixed_policy is not None:
        bound=bind_split(held,fn,roots,torch,parameter_dtypes=dtypes)
        plan.check_frozen(bound.args,torch)
        args=[bound.args[k] for k in fn.params]
    else:
        args,_,_ = bind_model_payload(base,split_inputs(held,fn),reader,fn,torch,env)
        actual_base = bound_base_key(base,dict(zip(fn.params,args,strict=True)),torch)
        identity(saved.get("base_content_sha256")==actual_base,"Actual bound packed-base content differs.")
    with torch.no_grad():
        if mixed_policy is not None:
            loss=plan.measure(program,fn,args,factors,torch,reader,stage="holdout")
        elif opt.bounded_loss_rows is None:
            loss = execute(program,fn,adapter.apply(fn,args,factors),torch,reader).item()
        else:
            loss = plan.measure(program,fn,args,factors,torch,reader,stage="holdout")
    if mixed_policy is not None:
        plan.check_frozen(bound.args,torch)
        identity(bound_base_key(base,bound.args,torch,logical_dtype=torch.float32)==actual_base,
                 "Frozen base content changed during holdout.")
        plan.evidence["frozen_unchanged"]=True
    return dict(recipe=name,split="test",rows=len(held["ids"]),active_tokens=int(args[3].sum().item()),
                loss=loss,artifact_scope="checkpoint-selected",selected_step=choice.best["step"],training_step=step,
                source_digest=reader.source_digest(),base_digest=base_digest,base_content_sha256=actual_base,
                adapter_digest=digest(saved),checkpoint_digest=digest(state),
                selected_factors_digest=digest(choice.weights),training_digest=td,validation_digest=vd,
                data_digest=digest(held),environment=env,
                **(plan.report() if opt.bounded_loss_rows is not None or mixed_policy is not None else {}))
