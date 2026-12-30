"""Checked model training declarations for the local CPU authoring profile."""
from dataclasses import dataclass, fields as dataclass_fields
import math
from pathlib import Path
from types import SimpleNamespace

from .ir import Fault, IndexTensor, Record, compatible_shape
from .corpus import Component


@dataclass(frozen=True)
class Training:
    dataset: str | None
    loss: str
    trainable: tuple[str, ...]
    epochs: int
    batch_size: int
    lr: float
    momentum: float = 0.0
    seed: int = 0
    shuffle: bool = True
    metric: str | None = None
    exclude: tuple[str,...] = ()
    corpus: str | None = None
    validation: str | None = None
    parameters: str | None = None
    tokenizer: str | None = None
    documents: str | None = None
    padding: str | None = None
    context: int | None = None
    text: str | None = None
    use_native: bool = False
    from_model: str | None = None
    from_weights: str | None = None
    mix: tuple[Component, ...] = ()
    adapter: str | None = None
    optimizer: str = "sgd"
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.01
    select: tuple[str,str] | None = None
    patience: int | None = None
    min_delta: float = 0.0
    accumulate: int = 1
    clip_norm: float | None = None
    warmup: int = 0
    decay_to: float | None = None
    eval_every: int = 1
    groups: tuple = ()
    portable_text: object = None
    fields: dict | None = None
    objective: tuple | None = None
    turn_tables: dict | None = None


def inherit_fields(base, overrides):
    inherited = base.copy()
    if "dataset" in overrides and "corpus" in base:
        for key in ("corpus", "mix", "validation", "turn_tables", "objective", "text",
                    "context", "tokenizer", "documents", "padding", "fields"):
            inherited.pop(key, None)
    if "corpus" in overrides and "dataset" in base:
        inherited.pop("dataset")
        inherited.pop("fields", None)
    tables = dict(inherited.get("turn_tables", {}))
    for key in ("corpus", "validation"):
        if key in overrides:
            tables.pop(key, None)
    if "corpus" in overrides:
        inherited.pop("mix", None)
    tables.update(overrides.get("turn_tables", {}))
    initialization = {"parameters", "use_native", "from_weights", "from_model"}
    if initialization & overrides.keys():
        for key in initialization:
            inherited.pop(key, None)
    text_options = {"text", "context", "tokenizer", "documents", "padding"}
    if "text" in overrides or ("text" in inherited and text_options & overrides.keys()):
        for key in text_options:
            inherited.pop(key, None)
    if "optimizer" in overrides and overrides["optimizer"] != base.get("optimizer", "sgd"):
        for key in ("momentum", "beta1", "beta2", "epsilon", "weight_decay"):
            inherited.pop(key, None)
    fields = inherited | overrides
    fields.pop("turn_tables", None)
    if tables:
        fields["turn_tables"] = tables
    return fields


def public_fields(recipe):
    derived = {"mix", "turn_tables", "use_native", "portable_text"}
    visible = {f.name: getattr(recipe, f.name) for f in dataclass_fields(recipe) if f.name not in derived}
    if recipe.use_native:
        visible["parameters"] = "native"
    if recipe.objective:
        visible["objective"] = recipe.objective[0]
    return visible


def inheritance_report(reader, name):
    if name not in reader.recipe_parents:
        return {}
    parent = reader.recipe_parents[name]
    base = public_fields(reader.recipes[parent])
    resolved = public_fields(reader.recipes[name])
    differences = {k: {"before": base[k], "after": resolved[k]}
                   for k in sorted(resolved) if base[k] != resolved[k]}
    return dict(extends=parent, differences=differences)


def parameter_types(fn):
    def flatten(path, typ):
        if isinstance(typ, Record):
            for field, child in typ.fields:
                yield from flatten(f"{path}.{field}", child)
        else:
            yield path, typ
    return dict(pair for name, typ in fn.params.items() if isinstance(typ, Record)
                for pair in flatten(name, typ))


def selection(fn, include, exclude=(), *, allow_inputs=False):
    parameters = parameter_types(fn)
    leaves = dict(parameters)
    if allow_inputs:
        leaves.update((n,t) for n,t in fn.params.items() if not isinstance(t,Record))
    def expand(patterns):
        paths = []
        seen = set()
        for pattern in patterns:
            if pattern.endswith(".*"):
                matches = [p for p in parameters if p.startswith(pattern[:-1])]
            else:
                matches = [pattern] if pattern in leaves else []
            if not matches or not seen.isdisjoint(matches):
                raise Fault("E-PARAM","Unknown or overlapping parameter selector.",actual=pattern,expected=list(leaves))
            paths.extend(matches)
            seen.update(matches)
        return paths
    included = expand(include)
    excluded = set(expand(exclude))
    chosen = [p for p in included if p not in excluded]
    if excluded.difference(included) or not chosen:
        raise Fault("E-PARAM","Exclusions must be selected and leave at least one trainable leaf.")
    for path in chosen:
        if isinstance(leaves[path],IndexTensor):
            raise Fault("E-GRAD-DTYPE",f"Integer leaf {path} has no gradient.")
    active = set(chosen)
    return dict(trainable=chosen,frozen=[p for p in parameters if p not in active])


def group_rates(recipe,trainable):
    rates = {}
    for label,patterns,scale in recipe.groups:
        for pattern in patterns:
            paths = [p for p in trainable if p.startswith(pattern[:-1])] if pattern.endswith(".*") else [pattern]
            if not paths or any(p not in trainable or p in rates for p in paths):
                raise Fault("E-GROUP","Optimizer groups require disjoint trainable parameters.",group=label,actual=pattern)
            rates.update(dict.fromkeys(paths,scale))
    return rates


def validate(recipe, functions):
    from .dataset import model_roots, validate_batch_types
    fn = functions.get(recipe.loss)
    if fn is None or fn.result not in (None, ()):
        raise Fault("E-RECIPE", "loss must name a preceding scalar or rank-zero function.")
    validate_batch_types(fn, model_roots(fn))
    if recipe.turn_tables and (not recipe.objective or any(t["tool"]!=recipe.objective[0] for t in recipe.turn_tables.values())):
        raise Fault("E-OBJECTIVE","Use the declared corpus tool in the conversation objective.")
    if recipe.objective and (not recipe.corpus or recipe.tokenizer!="utf8_bytes" or recipe.fields):
        raise Fault("E-OBJECTIVE","Tool conversations require a UTF-8 byte corpus with structured JSONL rows.")
    if recipe.fields is not None:
        expected = {"document"} if recipe.corpus else {"id"} | (fn.params.keys()-model_roots(fn).keys())
        if set(recipe.fields)!=expected:
            raise Fault("E-FIELD","Map every required input field.",expected=sorted(expected),actual=sorted(recipe.fields))
    if recipe.metric:
        metric = functions.get(recipe.metric)
        if metric is None or list(metric.params.items())!=list(fn.params.items()) or metric.result not in (None,()):
            raise Fault("E-RECIPE","metric requires a scalar entry with the same parameter signature as loss.")
    selected = recipe.trainable if recipe.adapter else selection(fn,recipe.trainable,recipe.exclude)["trainable"]
    group_rates(recipe,selected)
    if recipe.corpus is not None:
        if (not all(path.strip() for path in (recipe.corpus,recipe.validation))
                or (recipe.parameters is not None and not recipe.parameters.strip())
                or (recipe.tokenizer,recipe.documents,recipe.padding)!=(("byte_bpe" if recipe.portable_text else "utf8_bytes"),"lines","right")):
            raise Fault("E-RECIPE","Text recipes require local paths, utf8_bytes, lines and right padding.")
        columns = {k:v for k,v in fn.params.items() if not isinstance(v,Record)}
        if (set(columns)!={"tokens","targets","mask"}
                or any(not isinstance(t,IndexTensor) or len(t)!=2 or not compatible_shape(t,columns["tokens"])
                       for t in columns.values())):
            raise Fault("E-RECIPE","Text losses take i64 tokens, targets and mask of the same [B,T] shape.")
        time = columns["tokens"][1]
        if isinstance(time,int) and time!=recipe.context:
            raise Fault("E-RECIPE","Token sequence length differs from the recipe context.",expected=int(time),actual=recipe.context)
    if ((recipe.dataset is not None and not recipe.dataset.strip()) or min(recipe.epochs, recipe.batch_size) < 1
            or not 0 <= recipe.seed < 2**64 or not 0 <= recipe.momentum < 1
            or not math.isfinite(recipe.lr) or recipe.lr <= 0):
        raise Fault("E-RECIPE", "Invalid dataset path, epoch count, batch size, seed, LR or momentum.")


def build(opt, reader, program, torch, env):
    from .dataset import fit
    name = opt.recipe
    if name is None and len(reader.recipes) == 1:
        name = next(iter(reader.recipes))
    if name not in reader.recipes:
        raise Fault("E-RECIPE", "Select a declared training recipe with --recipe.", expected=list(reader.recipes))
    recipe = reader.recipes[name]
    factorized = getattr(opt,"factorized_lora",False)
    plans = None
    loss_plan = None
    mixed_policy = getattr(opt,"mixed_storage",None)
    if mixed_policy is not None:
        from .mixed_storage import MixedRecipeLoss
        if (not recipe.adapter or not recipe.dataset or not recipe.from_model
                or Path(recipe.from_model).suffix.lower()!=".axlw" or recipe.from_weights
                or recipe.corpus or recipe.metric or getattr(opt,"checkpoint_study",None)
                or getattr(opt,"probe_observer",None) or getattr(opt,"stream_text",False)
                or factorized or getattr(opt,"bounded_loss_rows",None) is not None
                or getattr(opt,"bounded_eval_examples",None) is not None
                or reader.precision!="f32"):
            raise Fault("E-MIXED-STORAGE-GATE","Choose an ordinary packed from_model CPU f32 adapter recipe without metric, study or probe.")
        loss_plan=MixedRecipeLoss(mixed_policy,program,program[recipe.loss],reader.adapters[recipe.adapter])
        factorized=True
    tile_rows = getattr(opt,"bounded_loss_rows",None)
    if tile_rows is not None:
        from .bounded_loss import BoundedLossPlan
        if not factorized or not recipe.adapter or recipe.corpus or recipe.metric or getattr(opt,"checkpoint_study",None) or getattr(opt,"stream_text",False):
            raise Fault("E-LOSS-GATE","Bounded loss requires ordinary factorized adapter training without a separate metric.")
        loss_plan = BoundedLossPlan(program,program[recipe.loss],reader.adapters[recipe.adapter],tile_rows,eval_examples=getattr(opt,"bounded_eval_examples",None))
    if factorized:
        from .factorized_lora import FactorizedPlan
        if not recipe.adapter or recipe.corpus or getattr(opt,"checkpoint_study",None):
            raise Fault("E-FACTOR-GATE","Choose an unsharded, non-streaming adapter recipe.")
        adapter = reader.adapters[recipe.adapter]
        # Prove both inference declaration and training/metric entry before any import.
        plans = {entry:FactorizedPlan(program,program[entry],adapter)
                 for entry in dict.fromkeys(e for e in (adapter.entry,recipe.loss,recipe.metric) if e)}
    if (recipe.adapter and opt.model_out) or (not recipe.adapter and opt.adapter_out):
        raise Fault("E-USAGE","Use --adapter-out for an adapter recipe and --model-out for full weights.")
    model = (opt.adapter_out or Path(f"{name}.adapter.json")) if recipe.adapter else (opt.model_out or Path(f"{name}.model.json"))
    observer = getattr(opt,"probe_observer",None)
    study = getattr(opt,"checkpoint_study",None)
    if observer or study:
        model = None
    from .authoring import resolved_initializers
    path = recipe.dataset or recipe.parameters
    config = SimpleNamespace(source=opt.source, entry=recipe.loss, dataset=opt.source.parent/path if path else None,
                             from_model=opt.source.parent/recipe.from_model if recipe.from_model else None,recipe_name=name,
                             initializers=resolved_initializers(reader,program[recipe.loss]) if recipe.use_native else None,
                             text_recipe=recipe if recipe.corpus is not None else None,
                             adapter=reader.adapters.get(recipe.adapter),adapter_name=recipe.adapter,
                             trainable=list(recipe.trainable) if recipe.adapter else selection(program[recipe.loss],recipe.trainable,recipe.exclude)["trainable"],
                             epochs=recipe.epochs, batch_size=recipe.batch_size,
                             lr=recipe.lr, momentum=recipe.momentum, seed=recipe.seed, no_shuffle=not recipe.shuffle,
                             adamw=(recipe.beta1,recipe.beta2,recipe.epsilon,recipe.weight_decay)
                                   if recipe.optimizer=="adamw" else None,
                             max_steps=opt.max_steps, checkpoint=opt.checkpoint, resume=opt.resume, model_out=model,
                             metric=recipe.metric,controls=recipe,max_batches=getattr(opt,"max_batches",None),
                             stream_text=getattr(opt,"stream_text",False),projection_plans=plans,loss_plan=loss_plan,mixed_policy=mixed_policy,
                             capture_history=False,trace_updates=getattr(opt,"trace_updates",False),
                             audit_updates=getattr(opt,"audit_updates",False),probe_observer=observer,checkpoint_study=study)
    if recipe.from_weights:
        from tempfile import TemporaryDirectory
        from .weight_import import import_weights
        plan = reader.weight_imports[recipe.from_weights]
        source = (opt.source.parent/plan.source).resolve()
        protected = {source,*reader.assets}
        if any(p and p.resolve() in protected for p in (model,opt.checkpoint)):
            raise Fault("E-ARTIFACT","Training output would overwrite an import asset.")
        with TemporaryDirectory() as folder:
            packed = plan.format!="pytorch_state_dict"
            if packed and opt.resume:
                from .dataset import load
                # 0.27 checkpoints bind the exact JSON base and dataset fingerprint.
                packed = load(opt.resume,"axl-fit-1").get("signature",{}).get("base_storage")=="axlw-1"
            config.from_model = Path(folder)/("initial.axlw" if packed else "initial.json")
            import_weights(SimpleNamespace(source=opt.source,case=recipe.from_weights,out=config.from_model,protected_outputs=(model,opt.checkpoint)),reader,program,torch,env)
            result = fit(config,reader,program,torch,env)
    else:
        result = fit(config, reader, program, torch, env)
    if observer or study:
        return result
    result.pop("steps")
    key = "adapter" if recipe.adapter else "model"
    if getattr(opt,"brief",False):
        choice = result.get("selection",{})
        result = dict(step=result["step"],model_step=result["model_step"],complete=result["complete"],
                      selected=choice.get("best"),early_stopped=choice.get("early_stopped",False),
                      **({"lora_execution":result["lora_execution"]} if "lora_execution" in result else {}),
                      **({"loss_execution":result["loss_execution"],"loss_tiles":result["loss_tiles"]} if "loss_execution" in result else {}),
                      **({"eval_batches":result["eval_batches"]} if "eval_batches" in result else {}),
                      **({"mixed_storage":result["mixed_storage"]} if "mixed_storage" in result else {}))
    return dict(recipe=name, **{key:str(model.resolve()) if result["model_step"] is not None else None}, **result)
