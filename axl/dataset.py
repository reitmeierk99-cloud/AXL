"""Local, in-memory dataset training and portable CPU inference artifacts."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .cli import checkpoint_write, digest
from .ir import Fault, Record, IndexTensor
from .identity import Graph
from .weight_store import PackedTensor
from .phase_profile import finite, phase
from .runtime import WeightChecks, bind, execute, select, tensor, train, input_shape, float_dtype, execution_device, gather_rows


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encode_tensor(value):
    return {"shape": list(value.shape), "data": value.detach().reshape(-1).tolist()}


def encode_tree(value):
    if isinstance(value, dict):
        return {name: encode_tree(child) for name, child in value.items()}
    return encode_tensor(value)


def save(path, kind, payload):
    if kind=="axl-fit-1" and path.suffix.lower()==".axlc":
        from .binary_checkpoint import write
        return write(path,payload)
    checkpoint_write(path, {"format": kind, "payload": payload, "sha256": digest(payload)})


def load(path, kind):
    if kind=="axl-fit-1" and path.suffix.lower()==".axlc":
        from .binary_checkpoint import read
        return read(path)
    kinds = (kind,) if isinstance(kind,str) else kind
    if "axl-model-2" in kinds and path.suffix.lower()==".axlw":
        from .weight_store import read_store
        from .weight_store import MAGIC
        with path.open("rb") as probe:
            packed = probe.read(len(MAGIC))==MAGIC
        if packed:
            return read_store(path)
    item = read_json(path)
    kinds = (kind,) if isinstance(kind, str) else kind
    if (not isinstance(item, dict) or item.get("format") not in kinds
            or not isinstance(item.get("payload"), dict) or item.get("sha256") != digest(item["payload"])):
        raise Fault("E-ARTIFACT", f"Incompatible or damaged {kind} file.", "load")
    if item["format"] == "axl-model-2" and not isinstance(item["payload"].get("identity"), dict):
        raise Fault("E-ARTIFACT", "Missing model compatibility information.", "load")
    return item["payload"]


def model_roots(fn):
    return {name: typ.name for name, typ in fn.params.items() if isinstance(typ, Record)}


def export_model(path, reader, fn, arguments, env, step, *, text_spec=None,lineage=None,inherited_text=None,origin=None):
    with phase("checkpoint_io"):
        roots = model_roots(fn)
        if text_spec is None and inherited_text is None and origin is None:
            contracts = {reader.text_specs[r.text] for r in reader.recipes.values() if r.text and r.loss==fn.name}
            if len(contracts)>1:
                raise Fault("E-TEXT-CONTRACT","Select the intended text recipe with build before exporting.")
            text_spec = next(iter(contracts),None)
        save(path, "axl-model-2", dict(source=reader.source_digest(), identity=Graph(reader).contract(roots),
             environment=env, roots=roots, parameters={n: encode_tree(arguments[n]) for n in roots}, step=step,
             **({"text_contract":text_spec.contract()} if text_spec is not None else
                {"text_contract":inherited_text} if inherited_text is not None else {}),
             **({"lineage":lineage} if lineage is not None else {}),**({"origin":origin} if origin is not None else {})))


def validate_batch_types(fn, roots):
    batch_dims = set()
    def uses_dim(typ, dim):
        if isinstance(typ, Record):
            return any(uses_dim(t, dim) for _, t in typ.fields)
        return typ is not None and dim in typ
    for name, typ in fn.params.items():
        if name in roots:
            continue
        if not typ or not isinstance(typ[0], str) or typ[0] in typ[1:]:
            raise Fault("E-DATASET", f"{name} needs an independent leading batch dimension.", "bind")
        batch_dims.add(typ[0])
    if len(batch_dims) != 1 or not roots:
        raise Fault("E-DATASET", "Use model records and data tensors sharing one leading batch dimension.", "bind")
    dim = batch_dims.pop()
    if any(uses_dim(fn.params[name], dim) for name in roots):
        raise Fault("E-DATASET", "Parameter shapes must be independent of batch size.", "bind")


@dataclass
class Split:
    ids: list
    args: dict
    leaves: dict
    fingerprint: str


def split_inputs(raw,fn):
    if not isinstance(raw,dict) or set(raw) not in ({"ids","inputs"},{"ids","inputs","pair_ids"}):
        raise Fault("E-DATASET","A split requires ids, inputs, and optionally a pair_ids map.","bind")
    ids, inputs = raw["ids"], raw["inputs"]
    if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != len(ids)):
        raise Fault("E-DATASET", "Supply a unique nonempty string ID for each row.", "bind")
    if not isinstance(inputs,dict):
        raise Fault("E-DATASET","Expected a map of input columns.","bind")
    if "pair_ids" in raw:
        pairs = raw["pair_ids"]
        if (not isinstance(pairs,dict) or pairs.keys()!=set(ids) or "pair_ids" in inputs
                or any(type(v) is not int or not -(2**63)<=v<2**63 for v in pairs.values())):
            raise Fault("E-PAIR","Map every row ID to one i64 pair ID in split metadata.","bind")
        from collections import Counter
        if any(n!=2 for n in Counter(pairs.values()).values()):
            raise Fault("E-PAIR","Each pair ID must name exactly two distinct rows.","bind")
        if "pair_ids" in fn.params:
            if not isinstance(fn.params["pair_ids"],IndexTensor) or len(fn.params["pair_ids"])!=1:
                raise Fault("E-PAIR","The derived pair_ids argument must be a rank-one i64 tensor.","bind")
            inputs = inputs | {"pair_ids":[pairs[row] for row in ids]}
    if inputs.keys()!=fn.params.keys()-model_roots(fn).keys():
        raise Fault("E-DATASET", "Split inputs must supply exactly the non-parameter arguments.", "bind")
    for value in inputs.values():
        if input_shape(value)[:1]!=(len(ids),):
            raise Fault("E-DATASET","Every input column needs one row per ID.","bind")
    return inputs


def read_split(path, fn, params, torch, fields=None, *, parameter_dtypes=None):
    from .rows import split_file
    raw = split_file(path,fields)
    return bind_split(raw,fn,params,torch,parameter_dtypes=parameter_dtypes)


def bind_split(raw,fn,params,torch,*,parameter_dtypes=None):
    inputs = split_inputs(raw,fn)
    args, leaves = bind(fn, params | inputs, torch,parameter_dtypes=parameter_dtypes)
    bound = dict(zip(fn.params, args, strict=True))
    return Split(raw["ids"], bound, leaves, digest(raw))


def read_dataset(opt, fn, roots, torch, starting=None, *, bound_parameters=None,parameter_dtypes=None):
    supplied = starting if starting is not None else getattr(opt,"initializers",None)
    if getattr(opt,"text_recipe",None) is not None:
        from .corpus import read_corpora
        study = getattr(opt,"checkpoint_study",None)
        raw_train,raw_valid,paths = read_corpora(opt.source,opt.text_recipe,
            exposure=study.exposure if study else None, reserved_prompts=study.final_prompts if study else (),
            development_prompts=study.development_prompts if study else ())
        params = read_json(opt.dataset) if opt.dataset is not None else supplied
        if not isinstance(params,dict) or params.keys()!=roots.keys():
            raise Fault("E-DATASET","Supply exactly the model parameter records in the initialization file.","bind")
        train_set = bind_split(raw_train,fn,params,torch)
        valid = bind_split(raw_valid,fn,{n:train_set.args[n] for n in roots},torch)
        valid.args.update({name:train_set.args[name] for name in roots})
        return train_set,valid,digest([params,train_set.fingerprint,valid.fingerprint]),paths
    manifest = read_json(opt.dataset)
    if isinstance(manifest,dict) and manifest.get("format")=="axl-shards-1":
        if bound_parameters is not None:
            raise Fault("E-MIXED-STORAGE-GATE","Mixed storage requires ordinary unsharded splits.")
        from .shards import open_dataset
        return open_dataset(opt,manifest,fn,supplied,torch)
    if supplied is not None and isinstance(manifest,dict):
        if "parameters" in manifest:
            raise Fault("E-DATASET","The AXL recipe supplies starting weights. Omit parameters from its manifest.","bind")
        manifest = dict(manifest,parameters=supplied)
    if (not isinstance(manifest, dict) or set(manifest)-{"test"} != {"format", "train", "validation", "parameters"}
            or manifest["format"] != "axl-dataset-1" or not isinstance(manifest["parameters"], dict)
            or manifest["parameters"].keys() != roots.keys()):
        raise Fault("E-DATASET", "Invalid axl-dataset-1 manifest or parameter roots.", "bind")
    paths = []
    for name in ("train", "validation"):
        file = manifest[name]
        if not isinstance(file, str) or not file:
            raise Fault("E-DATASET", f"Supply a local {name} split path.", "bind")
        paths.append((opt.dataset.parent / file).resolve())
    fields = getattr(getattr(opt,"controls",None),"fields",None)
    train_set = read_split(paths[0],fn,manifest["parameters"] if bound_parameters is None else bound_parameters,
                           torch,fields,parameter_dtypes=parameter_dtypes)
    validation = read_split(paths[1],fn,{n:train_set.args[n] for n in roots},torch,fields,parameter_dtypes=parameter_dtypes)
    if "test" in manifest:
        if not isinstance(manifest["test"],str) or not manifest["test"].strip():
            raise Fault("E-SPLIT","Use a local path for the final test split.")
        final = (opt.dataset.parent/manifest["test"]).resolve()
        if final in paths:
            raise Fault("E-SPLIT","Reserve a separate final test file.")
        paths.append(final)
    if set(train_set.ids).intersection(validation.ids):
        raise Fault("E-SPLIT", "Training and validation IDs overlap.", "bind")
    # Evaluation always sees the live training parameters, including frozen leaves.
    validation.args.update({name: train_set.args[name] for name in roots})
    key = digest([manifest, train_set.fingerprint, validation.fingerprint])
    return train_set, validation, key, paths


def restore_tensors(raw, live, torch):
    if not isinstance(raw, dict) or raw.keys() != live.keys():
        raise Fault("E-CHECKPOINT", "Checkpoint tensor paths differ.", "resume")
    # Validate all destinations before copying any saved state. A CPU resume
    # must never implicitly cast or move a prebound parameter or optimizer leaf.
    expected = float_dtype(torch)
    for name, current in live.items():
        if str(current.device) != execution_device() or current.dtype != expected:
            raise Fault("E-CHECKPOINT", "Incompatible restore destination.", "resume",
                        parameter=name, expected_device=execution_device(), actual_device=str(current.device),
                        expected_dtype=str(expected), actual_dtype=str(current.dtype))
    # Prevalidate serialized shapes and numeric values without materializing a
    # second full set of weights. Copy failures (e.g. I/O) are not transactional.
    for name, current in live.items():
        if input_shape(raw[name]) != tuple(current.shape):
            raise Fault("E-CHECKPOINT", f"Wrong saved shape for {name}.", "resume")
    for name, current in live.items():
        current.copy_(tensor(raw[name], torch, shape=tuple(current.shape)))


class AdamW:
    def __init__(self,settings,params,names,torch):
        self.torch = torch
        self.beta1,self.beta2,self.epsilon,self.decay = settings
        self.moments = {key:{n:torch.zeros_like(params[n]) for n in names} for key in ("first","second")}

    def update(self,name,param,grad,step,lr):
        mean = self.moments["first"][name]
        square = self.moments["second"][name]
        mean.lerp_(grad,1-self.beta1)
        square.mul_(self.beta2).addcmul_(grad,grad,value=1-self.beta2)
        if not finite(mean, self.torch) or not finite(square, self.torch):
            raise Fault("E-NUMERIC",f"Nonfinite AdamW state for {name}.","train")
        denom = square.sqrt().div_(math.sqrt(1-self.beta2**step)).add_(self.epsilon)
        param.mul_(1-lr*self.decay).addcdiv_(mean,denom,value=-lr/(1-self.beta1**step))

    def snapshot(self):
        return {key:{n:encode_tensor(t) for n,t in values.items()} for key,values in self.moments.items()}

    def restore(self,saved,torch):
        if not isinstance(saved,dict) or saved.keys()!=self.moments.keys():
            raise Fault("E-CHECKPOINT","Missing AdamW moments.","resume")
        for key,values in self.moments.items():
            restore_tensors(saved[key],values,torch)
        if any((t<0).any().item() for t in self.moments["second"].values()):
            raise Fault("E-CHECKPOINT","Negative AdamW second moment.","resume")


def fit(opt, reader, program, torch, env):
    if getattr(opt,"stream_text",False):
        from .text_stream import reduction, window_store
        if not opt.text_recipe or opt.trace_updates or opt.audit_updates:
            raise Fault("E-TEXT-STREAM","Choose a text recipe without unbounded per-update traces.")
        for entry in (opt.entry,opt.metric):
            if entry:
                reduction(program[entry])
        with window_store(opt.source,opt.text_recipe) as store:
            return _fit(opt,reader,program,torch,env,store)
    return _fit(opt,reader,program,torch,env,None)


def _fit(opt, reader, program, torch, env, store):
    from .training_controls import Accumulator, Schedule, Selection
    fn = program[opt.entry]
    if fn.result not in (None, ()):
        raise Fault("E-LOSS", "Dataset loss must return a scalar or rank-zero tensor.", "bind")
    parent_path = getattr(opt,"from_model",None)
    if (min(opt.epochs, opt.batch_size) < 1 or (opt.max_steps is not None and opt.max_steps < (0 if parent_path else 1))
            or not math.isfinite(opt.lr) or opt.lr <= 0 or not 0 <= opt.momentum < 1
            or not 0 <= opt.seed < 2**64):
        raise Fault("E-USAGE", "Check positive epoch, batch, step and LR values, momentum in [0,1), and u64 seed.", "cli")
    roots = model_roots(fn)
    validate_batch_types(fn, roots)
    recipe = getattr(opt,"text_recipe",None)
    spec = reader.text_specs[recipe.text] if recipe and recipe.text else None
    parent = lineage = None
    adapter = getattr(opt,"adapter",None)
    projection_plans = getattr(opt,"projection_plans",None)
    loss_plan = getattr(opt,"loss_plan",None)
    mixed_policy = getattr(opt,"mixed_policy",None)
    mixed_key = None
    if loss_plan and (not adapter or not projection_plans or store):
        raise Fault("E-LOSS-GATE","Bounded loss requires ordinary factorized adapter training.")
    if projection_plans:
        from .factorized_lora import MODE
        if not adapter or store:
            raise Fault("E-FACTOR-GATE","Factorized LoRA requires an ordinary adapter recipe.")
    if parent_path:
        from .authoring import TextSpec
        parent = load(parent_path,"axl-model-2")
        validate_saved(parent,reader,fn,env,text_spec=spec or (TextSpec(recipe.context) if recipe else None),
                       require_text=spec is not None,match_entry=False)
        if adapter:
            validate_saved(parent,reader,program[adapter.entry],env)
        lineage = dict(parent_digest=digest(parent),parent_step=parent["step"],recipe=opt.recipe_name,
                       trainable=sorted(opt.trainable))
    if store:
        from .text_stream import bind_store
        initial = parent["parameters"] if parent else (read_json(opt.dataset) if opt.dataset else opt.initializers)
        data,valid,dataset_id,paths = bind_store(store,fn,initial,torch)
    else:
        if mixed_policy is not None:
            manifest=read_json(opt.dataset)
            if not isinstance(manifest,dict) or manifest.get("format")!="axl-dataset-1":
                raise Fault("E-MIXED-STORAGE-GATE","Mixed storage requires ordinary unsharded splits.")
        bound,dtypes=loss_plan.load(parent,torch) if mixed_policy is not None else (None,None)
        data, valid, dataset_id, paths = read_dataset(opt, fn, roots, torch,parent["parameters"] if parent else None,
                                                       bound_parameters=bound,parameter_dtypes=dtypes)
        if mixed_policy is not None:
            from .weight_store import bound_base_key
            loss_plan.check_frozen(data.args,torch)
            mixed_key=bound_base_key(parent,data.args,torch,logical_dtype=torch.float32)
            loss_plan.evidence["base_content_sha256"]=mixed_key
    protected = {opt.source.resolve(), *paths, *reader.dependencies,*reader.assets}
    if parent_path:
        protected.add(parent_path.resolve())
    if mixed_policy is not None:
        protected.add(mixed_policy.resolve())
    if opt.dataset is not None:
        protected.add(opt.dataset.resolve())
    for path in (opt.checkpoint, opt.model_out):
        if path:
            if path.resolve() in protected:
                raise Fault("E-ARTIFACT", "Output files must be distinct from inputs and each other.", "cli")
            protected.add(path.resolve())
    if opt.resume and opt.model_out and opt.resume.resolve() == opt.model_out.resolve():
        raise Fault("E-ARTIFACT", "Model output would overwrite the resume checkpoint.", "cli")
    params = {name: leaf for name, leaf in data.leaves.items() if name.split(".")[0] in roots}
    if adapter:
        params = adapter.initialize(opt.seed,torch)
    def effective_args(entry,args):
        return adapter.apply(entry,args,params) if adapter and not projection_plans else args
    select(opt.trainable, params)
    velocity = {n: torch.zeros_like(params[n]) for n in opt.trainable} if opt.momentum else {}
    settings = getattr(opt,"adamw",None)
    adamw = AdamW(settings,params,opt.trainable,torch) if settings else None
    from .rows import PORTABLE_SAMPLER, TORCH_SAMPLER, SEQUENTIAL, portable_order
    numeric_recipe = getattr(getattr(opt,"controls",None),"dataset",None)
    sampler = SEQUENTIAL if opt.no_shuffle else (PORTABLE_SAMPLER if numeric_recipe else TORCH_SAMPLER)
    requested_sampler = getattr(opt, "sampler", None)
    from .shards import ShardedSplit
    if requested_sampler:
        if opt.no_shuffle or store or isinstance(data, ShardedSplit):
            raise Fault("E-USAGE", "--sampler requires a shuffled, unsharded numeric fit.")
        sampler = requested_sampler
    if store and not opt.no_shuffle:
        from .text_stream import SAMPLER
        sampler = SAMPLER
    state = load(opt.resume,"axl-fit-1") if opt.resume else None
    if state and not requested_sampler and sampler in (PORTABLE_SAMPLER, TORCH_SAMPLER):
        signature = state.get("signature")
        if isinstance(signature, dict) and signature.get("sampler") in (PORTABLE_SAMPLER, TORCH_SAMPLER):
            sampler = signature["sampler"]
    signature = dict(source=reader.source_digest(), dataset=dataset_id, entry=opt.entry,
                     environment=env, optimizer="sgd", lr=opt.lr, momentum=opt.momentum,
                     trainable=sorted(opt.trainable), batch_size=opt.batch_size, seed=opt.seed,
                     sampler=sampler)
    if adamw:
        signature.update(optimizer="adamw",beta1=adamw.beta1,beta2=adamw.beta2,
                         epsilon=adamw.epsilon,weight_decay=adamw.decay)
    if lineage:
        signature["lineage"] = lineage
        if parent_path.suffix.lower()==".axlw":
            signature["base_storage"] = "axlw-1"
    if adapter:
        signature["adapter"] = adapter.contract()
    sharded = isinstance(data,ShardedSplit)
    if loss_plan:
        if sharded:
            raise Fault("E-LOSS-GATE","Bounded loss does not support sharded splits.")
        signature["loss_execution"] = loss_plan.signature
    if mixed_key is not None:
        signature["mixed_base_content_sha256"]=mixed_key
    if projection_plans:
        if sharded:
            raise Fault("E-FACTOR-GATE","Factorized LoRA does not support sharded splits.")
        signature["lora_execution"] = MODE
    count = data.rows if sharded or store else len(data.ids)
    controls = getattr(opt,"controls",None)
    from .recipe import group_rates
    rates = group_rates(controls,opt.trainable) if controls else {}
    schedule = Schedule.resolve(count,opt,controls)
    study = getattr(opt,"checkpoint_study",None)
    if study and study.updates[-1] > schedule.total:
        raise Fault("E-STUDY","Requested checkpoint exceeds the recipe update budget.",actual=study.updates[-1],expected=schedule.total)
    batches = schedule.batches
    clip = getattr(controls,"clip_norm",None)
    every = getattr(controls,"eval_every",1)
    choice = Selection(controls) if getattr(controls,"select",None) else None
    pending = Accumulator(params,opt.trainable,torch) if schedule.accumulate>1 or clip is not None else None
    max_batches = getattr(opt,"max_batches",None)
    if max_batches is not None and max_batches<1:
        raise Fault("E-USAGE","max-batches must be positive.")
    def cursor(step):
        epoch, batch = divmod(step, batches)
        return {"epoch": epoch, "row": batch * opt.batch_size}
    step = 0
    seen = 0
    if opt.resume:
        step = state.get("step")
        seen = state.get("microbatches",step)
        if (state.get("signature") != signature or type(step) is not int or type(seen) is not int
                or not 0<=seen<=opt.epochs*batches or step!=schedule.progress(seen)[0]
                or state.get("next") != cursor(seen)):
            raise Fault("E-CHECKPOINT", "Dataset run signature, target epoch or cursor differs.", "resume")
        restore_tensors(state.get("parameters"), params, torch)
        restore_tensors(state.get("velocity"), velocity, torch)
        if adamw:
            adamw.restore(state.get("moments"),torch)
        if choice:
            choice.restore(state.get("selection"),schedule,seen,every)
        if pending:
            pending.rows = schedule.progress(seen)[1]
            restore_tensors(state.get("gradient_sums"),pending.sums,torch)
    stop = schedule.total if opt.max_steps is None else min(schedule.total,step+opt.max_steps)
    batch_stop = opt.epochs*batches if max_batches is None else min(seen+max_batches,opt.epochs*batches)
    def checkpoint(path=None):
        if mixed_policy is not None:
            loss_plan.check_frozen(data.args,torch)
        save(path or opt.checkpoint,"axl-fit-1",dict(signature=signature,step=step,next=cursor(seen),microbatches=seen,
             parameters={n:encode_tensor(v) for n,v in params.items()},
             velocity={n:encode_tensor(v) for n,v in velocity.items()},
             **({"moments":adamw.snapshot()} if adamw else {}),
             **({"gradient_sums":{n:encode_tensor(v) for n,v in pending.sums.items()}} if pending else {}),
             **({"selection":dict(choice.report(),weights=choice.weights)} if choice else {})))
    history, metrics = [], []
    current_epoch = None
    trace = []
    audit = getattr(opt,"audit_updates",False)
    if audit and (sharded or schedule.accumulate!=1 or clip is not None):
        raise Fault("E-CAPABILITY","Update auditing requires unsharded batches without accumulation or clipping.")
    initial_seen = seen
    weight_checks = WeightChecks(params.values())
    observer = getattr(opt,"probe_observer",None)
    if observer:
        observed = {n:v for n,v in data.leaves.items() if n.split(".")[0] in roots} | params
        if mixed_key is not None:
            from .probe import MixedUpdateProbe
            if (not isinstance(observer,MixedUpdateProbe) or set(loss_plan.leaves)&set(params)
                    or set(observed)-set(params)!=set(loss_plan.leaves)
                    or any(observed[k] is not v for k,v in loss_plan.leaves.items())
                    or not set(opt.trainable)<=set(params)):
                raise Fault("E-PROBE","Mixed probe requires exact frozen-base and selected-factor coverage.")
        observer.begin(observed,opt.trainable)
    while step < stop and seen < batch_stop and not (choice and choice.stopped):
        position = cursor(seen)
        epoch, offset = position["epoch"], position["row"]
        if not sharded and not store and epoch != current_epoch:
            current_epoch = epoch
            if opt.no_shuffle:
                order = torch.arange(count, device="cpu")
            elif sampler==PORTABLE_SAMPLER:
                order = torch.tensor(portable_order(count,opt.seed,epoch),dtype=torch.int64,device="cpu")
            else:
                from .rows import shuffled_order
                order = shuffled_order(count,(opt.seed + epoch) % 2**64,torch)
        rows = min(count-offset,opt.batch_size)
        if store:
            args = data.batch(data.indices(offset,rows,recipe,epoch))
        elif sharded:
            args = data.batch(offset,rows)
        else:
            indices = order[offset:offset + rows]
            args = [value if name in roots else gather_rows(value, indices, torch) for name, value in data.args.items()]
        seen += 1
        end_epoch = seen%batches==0
        flush = end_epoch or (seen%batches)%schedule.accumulate==0
        rate = schedule.rate(step+1)
        group_rows = rows+(pending.rows if pending else 0)
        def collect(grads):
            update = pending.collect(grads,rows,flush,clip,torch) if pending else grads
            if observer and flush:
                observer.gradients(update)
            return update
        if observer:
            observer.batch(fn,args,roots,rows)
        initial_weights = {n:params[n].tolist() for n in opt.trainable} if audit and not trace else None
        result, = train(program, fn, args, params, opt.trainable, [], 1, rate, step, torch,
                        reader, momentum=opt.momentum, velocity=velocity,adamw=adamw,report_gradients=audit,
                        effective_args=effective_args if adapter else None,prepare_update=collect if pending or observer else None,
                        lr_scales=rates,weight_checks=weight_checks,
                        observe_loss=observer.loss_tensors if observer else None,
                        projection_plan=projection_plans[fn.name] if projection_plans else None,loss_plan=loss_plan)
        if study and study.exposure.active:
            study.exposure.observe(indices.tolist())
        if flush:
            step += 1
            if study and step in study.updates:
                path = study.checkpoint_path(step)
                export_model(path,reader,fn,data.args,env,step,text_spec=spec,lineage=lineage,
                             inherited_text=parent.get("text_contract") if parent else None)
                if study.evaluate_step(step,path):
                    checkpoint(study.folder/"selected.axlc")
            if observer:
                if mixed_key is not None:
                    loss_plan.check_frozen(data.args,torch)
                    if bound_base_key(parent,data.args,torch,logical_dtype=torch.float32)!=mixed_key:
                        raise Fault("E-MIXED-STORAGE-GATE","Frozen base content changed during mixed probe.")
                    loss_plan.evidence["frozen_unchanged"]=True
                return dict(observer.finish(observed,step,result,velocity=velocity,adamw=adamw,pending=pending),
                            **({"lora_execution":MODE} if projection_plans else {}),
                            **(loss_plan.report() if loss_plan else {}))
            if audit:
                trace.append(dict(**({'initial_weights':initial_weights} if initial_weights is not None else {}),
                                  learning_rates={n:rate*rates.get(n,1.) for n in opt.trainable},
                                  epoch=epoch+1,batch=offset//opt.batch_size+1,ids=[data.ids[i] for i in indices.tolist()],
                                  step=step,loss=result["loss"],after=result["after"],gradients=result["gradients"],
                                  weights={n:p.detach().tolist() for n,p in params.items()},
                                  **({"moments":adamw.snapshot()} if adamw else {})))
            elif getattr(opt,"trace_updates",False):
                trace.append(dict(step=step,lr=rate,rows=group_rows))
        if getattr(opt,"capture_history",True):
            history.append(dict(step=step, epoch=epoch + 1, ids=[data.ids[i] for i in indices.tolist()],
                                loss=result["loss"], after=result["after"]))
        if end_epoch and ((epoch+1)%every==0 or epoch+1==opt.epochs):
            with torch.no_grad(), phase("evaluation"):
                def measure(entry,split,counts=None,stage=None):
                    if store:
                        return split.measure(entry,program,reader,torch,opt.batch_size,effective_args,counts)
                    if sharded:
                        return split.measure(entry,program,reader,torch,opt.batch_size,effective_args)
                    args = effective_args(entry,list(split.args.values()))
                    if loss_plan:
                        return loss_plan.measure(program,entry,args,params,torch,reader,weight_checks=weight_checks,stage=stage)
                    factorized = projection_plans[entry.name].bind(args,params,torch) if projection_plans else None
                    return execute(program,entry,args,torch,reader,scores=counts,factorized=factorized).item()
                losses = {key: measure(fn,split,stage=key.replace("_loss","_eval"))
                          for key, split in (("training_loss", data), ("validation_loss", valid))}
                if getattr(opt,"metric",None):
                    for key, split in (("training",data),("validation",valid)):
                        counts = []
                        metric = program[opt.metric]
                        losses[key+"_"+opt.metric] = measure(metric,split,counts)
                        if counts:
                            losses[key+"_"+opt.metric+"_counts"] = counts
            metrics.append(dict(epoch=epoch + 1, **losses))
            if choice:
                choice.observe(metrics[-1],step,params)
        if opt.checkpoint:
            checkpoint()
    if opt.checkpoint and seen==initial_seen:
        checkpoint()
    if mixed_key is not None:
        loss_plan.check_frozen(data.args,torch)
        if bound_base_key(parent,data.args,torch,logical_dtype=torch.float32)!=mixed_key:
            raise Fault("E-MIXED-STORAGE-GATE","Frozen base content changed during mixed training.")
        loss_plan.evidence["frozen_unchanged"]=True
    model_step = step if not choice else (choice.best["step"] if choice.best else None)
    if choice and choice.best and opt.model_out:
        with torch.no_grad():
            restore_tensors(choice.weights,params,torch)
    if opt.model_out and model_step is not None and adapter:
        from .weight_store import bound_base_key
        extra = {}
        if parent_path.suffix.lower()==".axlw":
            extra["base_content_sha256"] = mixed_key if mixed_key is not None else bound_base_key(parent,data.args,torch)
        save(opt.model_out,"axl-adapter-1",dict(**extra,base_digest=lineage["parent_digest"],name=opt.adapter_name,
             contract=adapter.contract(),environment=env,step=model_step,
             factors={n:encode_tensor(v) for n,v in params.items()}))
    elif opt.model_out and model_step is not None:
        export_model(opt.model_out, reader, fn, data.args, env, model_step,text_spec=spec,lineage=lineage,
                     inherited_text=parent.get("text_contract") if parent else None)
    return dict(step=step,model_step=model_step,sampler=sampler,
                **({"lora_execution":MODE} if projection_plans else {}),
                **(loss_plan.report() if loss_plan else {}), complete=step==schedule.total or bool(choice and choice.stopped), next=cursor(seen),
                **({"selection":choice.report()} if choice else {}),**({"updates":trace} if trace else {}),
                **({"shards":dict(input_bytes=data.bytes+valid.bytes,max_shard_bytes=data.limit,
                                  largest_shard_bytes=max(data.peak_bytes,valid.peak_bytes))} if sharded else {}),
                **({"text_stream":dict(next_id=(data.raw(data.indices(cursor(seen)["row"],1,recipe,cursor(seen)["epoch"]))["ids"][0]
                     if seen<opt.epochs*batches else None),storage="sqlite",sampler=sampler)} if store else {}),
                training_rows=count, validation_rows=valid.rows if sharded or store else len(valid.ids), validation_digest=valid.fingerprint, steps=history,
                metrics=metrics, environment=env,**({"lineage":lineage} if lineage else {}))


def final_score(recipe,source,model,reader,torch,env):
    path = source.parent/recipe.dataset
    manifest = read_json(path)
    if not isinstance(manifest,dict) or not isinstance(manifest.get("test"),str):
        raise Fault("E-SPLIT","Declare a separate test split for holdout.")
    from .rows import split_file
    raw = split_file(path.parent/manifest["test"],recipe.fields)
    fn = reader.functions[recipe.loss]
    inputs = split_inputs(raw,fn)
    held = set(raw["ids"])
    for split in ("train","validation"):
        if manifest["format"]=="axl-shards-1":
            from .shards import parts,read_part
            files,limit = parts(manifest,path,split)
            others = (read_part(f,limit)[0] for f in files)
        else:
            others = (split_file(path.parent/manifest[split],recipe.fields),)
        if any(not held.isdisjoint(other["ids"]) for other in others):
            raise Fault("E-SPLIT","Final test IDs overlap training or validation.")
    args,_,step = bind_model_payload(model,inputs,reader,fn,torch,env)
    with torch.inference_mode():
        loss = execute(reader.functions,fn,args,torch,reader).item()
    return dict(split="test",rows=len(held),loss=loss,step=step,model_digest=digest(model),data_digest=digest(raw))


def bind_saved(opt, reader, fn, torch, env, *, evidence=None):
    path = getattr(opt,"adapter",None)
    return bind_model_inputs(opt.model, read_json(opt.inputs), reader, fn, torch, env,evidence=evidence,
                             adapter=load(path,"axl-adapter-1") if path else None)


def upgrade_model(opt, reader):
    if opt.out.resolve() in (opt.source.resolve(), opt.model.resolve()) or opt.out.exists():
        raise Fault("E-ARTIFACT", "Choose a new output file for the upgraded model.", "upgrade")
    model = load(opt.model, "axl-model-1")
    if model.get("source") != reader.source_digest():
        raise Fault("E-MODEL", "Provide the exact original AXL source to upgrade legacy weights.", "upgrade")
    roots = model.get("roots")
    if not isinstance(roots, dict) or not roots or not all(n in reader.models for n in roots.values()):
        raise Fault("E-MODEL", "Legacy model has invalid parameter roots.", "upgrade")
    identity = Graph(reader).contract(roots)
    if not identity["entries"]:
        raise Fault("E-MODEL", "No compatible entries in the original source.", "upgrade")
    save(opt.out, "axl-model-2", dict(model, identity=identity))
    return dict(model=str(opt.out), model_id=identity["model_id"], step=model["step"])


def validate_saved(model,reader,fn,env,*,text_spec=None,require_text=False,match_entry=True):
    if text_spec is not None and ("text_contract" in model or require_text):
        if model.get("text_contract")!=text_spec.contract():
            raise Fault("E-TEXT-CONTRACT","Saved model and generation text contracts differ or the model has no contract.","bind")
    roots = model_roots(fn)
    identity = model.get("identity")
    compatible = model.get("source") == reader.source_digest()
    if identity is not None:
        current = Graph(reader).contract(roots)
        compatible = (isinstance(identity, dict) and identity.get("profile") == current["profile"]
                      and identity.get("model_id") == current["model_id"] and isinstance(identity.get("entries"), dict)
                      and (not match_entry or identity["entries"].get(fn.name) == current["entries"][fn.name]))
    mismatches = []
    saved_env = model.get("environment")
    if not compatible:
        mismatches.append("source_or_identity")
    if model.get("roots") != roots:
        mismatches.append("roots")
    if saved_env != env:
        mismatches.append("environment")
    if not isinstance(model.get("parameters"), dict) or model["parameters"].keys() != roots.keys():
        mismatches.append("parameters")
    if mismatches:
        environment_mismatches = []
        if isinstance(saved_env, dict) and saved_env != env:
            for key in sorted(saved_env.keys() | env.keys()):
                if key in saved_env and key in env and saved_env[key] == env[key]:
                    continue
                entry = dict(field=key,saved_present=key in saved_env,current_present=key in env)
                # Report values only for fields expected by this runtime, never arbitrary
                # extra fields from the artifact or the parameter payload.
                if key in env:
                    entry["current"] = env[key]
                    if key in saved_env and isinstance(saved_env[key],(str,int,float,bool,type(None))):
                        entry["saved"] = saved_env[key]
                environment_mismatches.append(entry)
        raise Fault("E-MODEL", "Source, runtime or parameter roots differ from the saved model.", "bind",
                    mismatch_fields=mismatches,saved_environment_valid=isinstance(saved_env,dict),
                    environment_mismatches=environment_mismatches)
    if type(model.get("step")) is not int or model["step"]<0:
        raise Fault("E-MODEL","Invalid model step.","bind")
    def check_leaf(typ,value):
        if isinstance(typ,Record):
            if not isinstance(value,dict) or value.keys()!=dict(typ.fields).keys():
                raise Fault("E-MODEL","Missing or unexpected model parameter fields.","bind")
            for key,child in typ.fields:
                check_leaf(child,value[key])
        elif not isinstance(value,PackedTensor) and (not isinstance(value,dict) or value.keys()!= {'shape','data'}):
            raise Fault("E-MODEL","Expected stored tensor values at each model leaf.","bind")
    if not match_entry:
        for name in roots:
            check_leaf(fn.params[name],model["parameters"][name])


def bind_model_inputs(path, inputs, reader, fn, torch, env, *, evidence=None,text_spec=None,require_text=False,adapter=None):
    model = load(path, ("axl-model-1", "axl-model-2"))
    return bind_model_payload(model, inputs, reader, fn, torch, env, evidence=evidence,
                              text_spec=text_spec, require_text=require_text,adapter=adapter)


def bind_model_payload(model, inputs, reader, fn, torch, env, *, evidence=None,text_spec=None,require_text=False,adapter=None):
    validate_saved(model,reader,fn,env,text_spec=text_spec,require_text=require_text)
    roots = model_roots(fn)
    if not isinstance(inputs, dict) or inputs.keys() != fn.params.keys() - roots.keys():
        raise Fault("E-INPUT", "Supply only the new input fields required by the entry.", "bind")
    args, leaves = bind(fn, inputs | model["parameters"], torch)
    if adapter is not None:
        from .adapter import attach
        args = attach(adapter,model,reader,fn,args,torch,env)
        if evidence is not None:
            evidence.update(adapter_digest=digest(adapter),adapter_step=adapter["step"])
    if evidence is not None:
        evidence["model_digest"] = digest(model)
        if "lineage" in model:
            evidence["lineage"] = model["lineage"]
        if "origin" in model:
            origin = model["origin"]
            evidence["import_sha256"] = origin["file_sha256"]
    return args, leaves, model["step"]


def predict(opt, reader, program, torch, env):
    fn = program[opt.entry]
    evidence = {}
    args, _, step = bind_saved(opt, reader, fn, torch, env,evidence=evidence)
    scores = []
    with torch.no_grad():
        values = execute(program, fn, args, torch, reader,scores=scores).tolist()
    result = dict(entry=opt.entry, model_step=step, result=values, environment=env)
    if "adapter_digest" in evidence:
        result.update(evidence)
    if scores:
        result["scores"] = scores
    return result
