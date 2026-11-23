"""Training policy shared by the planner, execution loop and checkpoint loader."""
from dataclasses import dataclass
import math

from .ir import Fault


@dataclass(frozen=True)
class Schedule:
    rows: int
    batch: int
    epochs: int
    lr: float
    accumulate: int
    warmup: int
    decay_to: float | None

    @classmethod
    def resolve(cls,rows,opt,controls):
        plan = cls(rows,opt.batch_size,opt.epochs,opt.lr,getattr(controls,"accumulate",1),
                   getattr(controls,"warmup",0),getattr(controls,"decay_to",None))
        if (rows<1 or plan.warmup>plan.total or
                plan.decay_to is not None and max(1,plan.warmup)>=plan.total):
            raise Fault("E-SCHEDULE","The schedule needs training rows and enough updates for its warmup and decay.")
        return plan

    @property
    def batches(self):
        return (self.rows+self.batch-1)//self.batch

    @property
    def per_epoch(self):
        return (self.batches+self.accumulate-1)//self.accumulate

    @property
    def total(self):
        return self.per_epoch*self.epochs

    def rate(self,step):
        if step<=self.warmup:
            return self.lr*(step/self.warmup)
        peak = max(1,self.warmup)
        if self.decay_to is None:
            return self.lr
        return self.decay_to+(self.lr-self.decay_to)*((self.total-step)/(self.total-peak))

    def progress(self,batches_seen):
        epoch,offset = divmod(batches_seen,self.batches)
        return epoch*self.per_epoch+offset//self.accumulate, (offset%self.accumulate)*self.batch


def choose_recipe(name,reader):
    key = name or (next(iter(reader.recipes)) if len(reader.recipes)==1 else None)
    if key not in reader.recipes:
        raise Fault("E-RECIPE","Select a declared training recipe.",expected=list(reader.recipes))
    return key,reader.recipes[key]


def plan_recipe(opt,reader):
    from .dataset import read_json, split_inputs
    key,recipe = choose_recipe(opt.recipe,reader)
    if getattr(opt,"stream_text",False):
        from .text_stream import window_store
        with window_store(opt.source,recipe) as (train,_,_):
            rows = train.rows
    elif recipe.objective:
        from .corpus import read_corpora
        train, _, _ = read_corpora(opt.source, recipe)
        rows = len(train["ids"])
    elif recipe.corpus is not None:
        from .corpus import read_documents, encode
        train,_,_ = read_documents(opt.source,recipe)
        tokenize = recipe.portable_text.encode if recipe.portable_text else encode
        rows = sum((len(tokenize(line))+recipe.context)//recipe.context for line in train)
    else:
        path = opt.source.parent/recipe.dataset
        manifest = read_json(path)
        if isinstance(manifest,dict) and manifest.get("format")=="axl-shards-1":
            from .shards import parts,read_part
            if recipe.shuffle:
                raise Fault("E-SHARD","Sequential shard training requires shuffle false.")
            files,limit = parts(manifest,path,"train")
            rows = sum(len(read_part(p,limit)[0]["ids"]) for p in files)
        elif not isinstance(manifest,dict) or not isinstance(manifest.get("train"),str):
            raise Fault("E-DATASET","Missing training split.")
        else:
            from .rows import split_file
            train = split_file(path.parent/manifest["train"],recipe.fields)
            split_inputs(train,reader.functions[recipe.loss])
            rows = len(train["ids"])
    plan = Schedule.resolve(rows,recipe,recipe)
    points = sorted({1,max(1,plan.warmup),plan.total})
    group = recipe.batch_size*recipe.accumulate
    inheritance = {}
    if key in reader.recipe_parents:
        from .recipe import public_fields
        parent = reader.recipe_parents[key]
        base = public_fields(reader.recipes[parent])
        resolved = public_fields(recipe)
        differences = {k: {"before": base.get(k), "after": resolved.get(k)}
                       for k in sorted(base.keys() | resolved.keys()) if base.get(k) != resolved.get(k)}
        inheritance = dict(extends=parent, differences=differences)
    return dict(**inheritance,recipe=key,rows=rows,microbatches_per_epoch=plan.batches,updates_per_epoch=plan.per_epoch,
                max_updates=plan.total,effective_batch=min(group,rows),last_batch_rows=(rows-1)%group+1,
                warmup=plan.warmup,decay_to=plan.decay_to,lr_points=[[i,plan.rate(i)] for i in points],
                clip_norm=recipe.clip_norm,eval_every_epochs=recipe.eval_every,select=recipe.select,
                patience=recipe.patience,min_delta=recipe.min_delta,groups=recipe.groups)


class Selection:
    def __init__(self,recipe):
        self.direction,self.metric = recipe.select
        self.delta,self.patience = recipe.min_delta,recipe.patience
        self.candidates = []
        self.best = None
        self.weights = None
        self.misses = 0

    @property
    def stopped(self):
        return self.patience is not None and self.misses>=self.patience

    def observe(self,metrics,step,params,encode=None):
        from .dataset import encode_tensor
        value = metrics["validation_"+self.metric]
        if not math.isfinite(value):
            raise Fault("E-NUMERIC","Selection metric must be finite.")
        reason = self.reason(value)
        item = dict(epoch=metrics["epoch"],step=step,value=value,validation_loss=metrics["validation_loss"],reason=reason)
        self.candidates.append(item)
        if reason!="insufficient_improvement":
            self.best = item
            self.weights = {n:(encode or encode_tensor)(v) for n,v in params.items()}
            self.misses = 0
        else:
            self.misses += 1

    def report(self):
        return dict(metric=self.metric,direction=self.direction,best=self.best,candidates=self.candidates,
                    misses=self.misses,early_stopped=self.stopped)

    def reason(self,value):
        if self.best is None:
            return "first"
        difference = value-self.best["value"] if self.direction=="max" else self.best["value"]-value
        return "improved" if difference>self.delta else "insufficient_improvement"

    def restore(self,state,schedule,seen,every):
        if not isinstance(state,dict) or not isinstance(state.get("candidates"),list):
            raise Fault("E-CHECKPOINT","Missing selection history.")
        candidates = state["candidates"]
        epochs_seen = seen//schedule.batches
        epochs = list(range(every,epochs_seen+1,every))
        if epochs_seen==schedule.epochs and epochs_seen%every:
            epochs.append(epochs_seen)
        if len(epochs)!=len(candidates):
            raise Fault("E-CHECKPOINT","Selection history differs from the sampler cursor.")
        for epoch,item in zip(epochs,candidates):
            if (self.stopped or not isinstance(item,dict) or item.get("epoch")!=epoch or
                    item.get("step")!=epoch*schedule.per_epoch or
                    any(type(item.get(k)) not in (int,float) or not math.isfinite(item[k]) for k in ("value","validation_loss")) or
                    item.get("reason")!=self.reason(item["value"])):
                raise Fault("E-CHECKPOINT","Invalid selection candidate.")
            if item["reason"]=="insufficient_improvement":
                self.misses += 1
            else:
                self.best,self.misses = item,0
        self.candidates,self.weights = candidates,state.get("weights")
        if (self.best!=state.get("best") or self.misses!=state.get("misses") or
                (self.best is not None and not isinstance(self.weights,dict)) or
                (self.best is None and self.weights is not None)):
            raise Fault("E-CHECKPOINT","Inconsistent selected weights or validation history.")


class Accumulator:
    def __init__(self,params,names,torch):
        self.sums = {name:torch.zeros_like(params[name]) for name in names}
        self.rows = 0

    def collect(self,grads,rows,flush,clip,torch):
        for name,value in grads.items():
            self.sums[name].add_(value,alpha=rows)
        self.rows += rows
        if not flush:
            return {}
        averaged = {n:t/self.rows for n,t in self.sums.items()}
        if clip is not None:
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(t) for t in averaged.values()])).item()
            if not math.isfinite(norm):
                raise Fault("E-NUMERIC","Nonfinite global gradient norm.")
            if norm>clip:
                for value in averaged.values():
                    value.mul_(clip/norm)
        self.rows = 0
        for value in self.sums.values():
            value.zero_()
        return averaged
