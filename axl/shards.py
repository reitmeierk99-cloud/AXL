"""Sequential numeric shards with bounded reads and disk-backed split ID checking."""
from bisect import bisect_right
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .cli import digest
from .dataset import bind_split, model_roots, read_json, split_inputs
from .ir import Fault
from .runtime import bind, input_shape


def read_part(path,limit,expected=None):
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    if len(raw)>limit:
        raise Fault("E-SHARD-BUDGET","Shard exceeds max_shard_bytes.",path=str(path))
    key = hashlib.sha256(raw).hexdigest()
    if expected is not None and expected!=key:
        raise Fault("E-SHARD-DRIFT","Shard changed since preflight.",path=str(path))
    item = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(item,dict) or "pair_ids" in item:
        raise Fault("E-SHARD","Use independent numeric observations with row-mean loss.")
    return item,key,len(raw)


def parts(manifest,path,split):
    names = manifest.get(split)
    limit = manifest.get("max_shard_bytes")
    if (manifest.get("reduction")!="row_mean" or type(limit) is not int or not 0<limit<=2**31-1 or
            not isinstance(names,list) or not names or any(not isinstance(p,str) or not p for p in names)):
        raise Fault("E-SHARD","Declare nonempty shard lists, row_mean reduction and a positive byte limit.")
    return [(path.parent/name).resolve() for name in names],limit


class ShardedSplit:
    def __init__(self,files,limit,fn,torch,ids,shape):
        self.fn,self.torch,self.limit = fn,torch,limit
        self.files,self.hashes,self.ends = files,[],[]
        self.peak_bytes = self.bytes = self.rows = 0
        self.cached = self.columns = None
        roots = model_roots(fn)
        self.data_fn = replace(fn,params={k:t for k,t in fn.params.items() if k not in roots})
        for path in files:
            item,key,size = read_part(path,limit)
            columns = split_inputs(item,fn)
            actual = {k:input_shape(v)[1:] for k,v in columns.items()}
            if not shape:
                shape.update(actual)
            if shape!=actual:
                raise Fault("E-SHAPE","Inconsistent column shapes across shards.",path=str(path))
            try:
                ids.executemany("insert into ids values (?)",((s,) for s in item["ids"]))
            except sqlite3.IntegrityError as exc:
                raise Fault("E-SPLIT","Repeated row ID across shards or splits.",path=str(path)) from exc
            self.rows += len(item["ids"])
            self.ends.append(self.rows)
            self.hashes.append(key)
            self.bytes += size
            self.peak_bytes = max(self.peak_bytes,size)
        self.fingerprint = digest(self.hashes)

    def batch(self,start,size):
        stop = min(self.rows,start+size)
        chunks = {n:[] for n in self.data_fn.params}
        while start<stop:
            i = bisect_right(self.ends,start)
            if self.cached!=i:
                item,_,_ = read_part(self.files[i],self.limit,self.hashes[i])
                values,_ = bind(self.data_fn,split_inputs(item,self.fn),self.torch)
                self.columns = dict(zip(self.data_fn.params,values,strict=True))
                self.cached = i
            offset = start-(self.ends[i-1] if i else 0)
            take = min(stop,self.ends[i])-start
            for n in chunks:
                chunks[n].append(self.columns[n].narrow(0,offset,take))
            start += take
        batch = {n:self.torch.cat(pieces,dim=0) for n,pieces in chunks.items()}
        return [self.args[n] if n in self.args else batch[n] for n in self.fn.params]

    def measure(self,fn,program,reader,torch,batch_size,effective):
        from .runtime import execute
        total = 0.
        for start in range(0,self.rows,batch_size):
            args = self.batch(start,batch_size)
            size = min(batch_size,self.rows-start)
            total += execute(program,fn,effective(fn,args),torch,reader).item()*size
        return total/self.rows


def open_dataset(opt,manifest,fn,supplied,torch):
    if not opt.no_shuffle or getattr(opt,"capture_history",True):
        raise Fault("E-SHARD","Use a training recipe with shuffle false for sequential sharded data.")
    if supplied is not None and "parameters" in manifest:
        raise Fault("E-DATASET","Starting parameters have two sources.")
    params = supplied if supplied is not None else manifest.get("parameters")
    roots = model_roots(fn)
    if not isinstance(params,dict) or params.keys()!=roots.keys():
        raise Fault("E-DATASET","Supply the model roots through native initializers or the manifest.")
    files,limit = parts(manifest,opt.dataset,"train")
    validation,_ = parts(manifest,opt.dataset,"validation")
    shape = {}
    with TemporaryDirectory() as directory:
        db = sqlite3.connect(str(Path(directory)/"ids.db"))
        try:
            db.execute("pragma cache_size=-256")
            db.execute("create table ids(id text primary key) without rowid")
            train = ShardedSplit(files,limit,fn,torch,db,shape)
            valid = ShardedSplit(validation,limit,fn,torch,db,shape)
        finally:
            db.close()
    raw,_,_ = read_part(files[0],limit,train.hashes[0])
    first = bind_split(raw,fn,params,torch)
    train.args = valid.args = {k:first.args[k] for k in roots}
    train.leaves = {k:v for k,v in first.leaves.items() if k.split(".")[0] in roots}
    paths = files+validation
    if "test" in manifest:
        if not isinstance(manifest["test"],str) or not manifest["test"].strip():
            raise Fault("E-SPLIT","Supply a separate final test path.")
        final = (opt.dataset.parent/manifest["test"]).resolve()
        if final in paths:
            raise Fault("E-SPLIT","Final test path is also a training or validation shard.")
        paths.append(final)
    return train,valid,digest([params,manifest,train.fingerprint,valid.fingerprint]),paths


def shard_dataset(opt,reader):
    from .training_controls import choose_recipe
    _,recipe = choose_recipe(opt.recipe,reader)
    if not recipe.dataset or opt.rows<1:
        raise Fault("E-SHARD","Choose a numeric dataset and a positive shard row count.")
    path = opt.source.parent/recipe.dataset
    manifest = read_json(path)
    if not isinstance(manifest,dict) or manifest.get("format")!="axl-dataset-1":
        raise Fault("E-SHARD","Packing requires an axl-dataset-1 manifest.")
    if opt.out.exists():
        raise Fault("E-ARTIFACT","Choose a new dataset directory.")
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=opt.out.parent) as directory:
        staging = Path(directory)/"data"
        staging.mkdir()
        result = dict(format="axl-shards-1",reduction="row_mean",max_shard_bytes=0)
        if "parameters" in manifest:
            result["parameters"] = manifest["parameters"]
        if "test" in manifest:
            import os
            result["test"] = os.path.relpath(path.parent/manifest["test"],opt.out)
        for split in ("train","validation"):
            from .rows import split_file
            raw = split_file(path.parent/manifest[split],recipe.fields)
            columns = split_inputs(raw,reader.functions[recipe.loss])
            if "pair_ids" in raw:
                raise Fault("E-SHARD","Packing requires independent rows.")
            result[split] = []
            for start in range(0,len(raw["ids"]),opt.rows):
                sl = slice(start,start+opt.rows)
                def take(column):
                    if isinstance(column,list):
                        return column[sl]
                    stride = math.prod(column["shape"][1:])
                    values = column["data"][start*stride:(start+opt.rows)*stride]
                    return dict(shape=[len(raw["ids"][sl]),*column["shape"][1:]],data=values)
                part = dict(ids=raw["ids"][sl],inputs={k:take(v) for k,v in columns.items()})
                name = f"{split}-{len(result[split]):05}.json"
                encoded = json.dumps(part,allow_nan=False,separators=(",",":")).encode()
                (staging/name).write_bytes(encoded)
                result[split].append(name)
                result["max_shard_bytes"] = max(result["max_shard_bytes"],len(encoded))
        (staging/"dataset.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        staging.rename(opt.out)
    return dict(dataset=str(opt.out/"dataset.json"),train_shards=len(result["train"]),
                validation_shards=len(result["validation"]),max_shard_bytes=result["max_shard_bytes"])
