"""Project JSONL fields into the same split representation as existing AXL datasets."""
import json

from .ir import Fault


def records(path, fields):
    with path.open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream,1):
            try:
                row = json.loads(text)
            except ValueError as exc:
                raise Fault("E-ROW","Invalid JSONL record.",path=str(path),line=line) from exc
            for key in fields.values():
                if not isinstance(row,dict) or key not in row:
                    raise Fault("E-FIELD","Missing mapped field.",path=str(path),line=line,field=key)
            yield {name:row[key] for name,key in fields.items()}


def split_file(path, fields):
    from .dataset import read_json
    if not fields:
        return read_json(path)
    ids = []
    columns = {name:[] for name in fields if name!="id"}
    for row in records(path,fields):
        ids.append(row["id"])
        for name in columns:
            columns[name].append(row[name])
    return dict(ids=ids,inputs=columns)


def shuffled_order(count,seed,torch):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(count,generator=generator,device="cpu")


PORTABLE_SAMPLER = "splitmix64-fisher-yates-v1"
TORCH_SAMPLER = "cpu-randperm-epoch-v1"
SEQUENTIAL = "sequential-v1"


def portable_order(count, seed, epoch):
    """Descend through Fisher-Yates using unbiased SplitMix64 draws."""
    modulus = 1 << 64
    mask = modulus-1
    state = (seed+epoch) & mask
    order = list(range(count))
    for size in range(count,1,-1):
        limit = modulus - modulus % size
        while True:
            state = (state+0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z^(z>>30))*0xBF58476D1CE4E5B9) & mask
            z = ((z^(z>>27))*0x94D049BB133111EB) & mask
            draw = z^(z>>31)
            if draw < limit:
                break
        j = draw % size
        order[size-1],order[j] = order[j],order[size-1]
    return order


def preview(opt,reader):
    from .corpus import read_corpora
    from dataclasses import replace
    from .dataset import read_json, split_inputs, model_roots
    from .runtime import bind, load_torch
    from .training_controls import choose_recipe
    name, recipe = choose_recipe(opt.recipe, reader)
    if (opt.batch is not None and opt.batch<1) or opt.limit<1:
        raise Fault("E-USAGE","Choose a positive batch or row limit.")
    if recipe.corpus:
        train,valid,_ = read_corpora(opt.source,recipe)
        raw = train if opt.split=="train" else valid
    else:
        path = opt.source.parent/recipe.dataset
        manifest = read_json(path)
        if not isinstance(manifest,dict) or manifest.get("format")!="axl-dataset-1":
            raise Fault("E-PREVIEW","Numeric preview requires a local axl-dataset-1 manifest.")
        split = manifest.get(opt.split)
        if not isinstance(split,str):
            raise Fault("E-SPLIT","Missing dataset split.",actual=opt.split)
        raw = split_file(path.parent/split,recipe.fields)
    fn = reader.functions[recipe.loss]
    columns = split_inputs(raw,fn)
    data_params = {k:t for k,t in fn.params.items() if k not in model_roots(fn)}
    bind(replace(fn,params=data_params),columns)
    count = len(raw["ids"])
    if opt.batch is None:
        indexes = range(min(count,opt.limit))
    else:
        shuffle = recipe.shuffle and opt.split=="train"
        order = range(count)
        if shuffle:
            order = (portable_order(count,recipe.seed,0) if recipe.dataset else
                     shuffled_order(count,recipe.seed,load_torch()).tolist())
        start = (opt.batch-1)*recipe.batch_size
        indexes = order[start:start+recipe.batch_size]
        if not indexes:
            raise Fault("E-PREVIEW","Batch index is outside this split.",actual=opt.batch)
    def at(column,i):
        if isinstance(column,list):
            return column[i]
        from math import prod
        shape = column["shape"][1:]
        size = prod(shape)
        return dict(shape=shape,data=column["data"][i*size:(i+1)*size])
    return dict(recipe=name,split=opt.split,batch=opt.batch,epoch=1,fields=recipe.fields,
                rows=[dict(id=raw["ids"][i],inputs={k:at(v,i) for k,v in columns.items()}) for i in indexes])

