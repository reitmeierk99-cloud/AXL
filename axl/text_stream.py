"""Bounded text window storage shared by training, evaluation and inspection."""
from contextlib import closing, contextmanager, ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .corpus import BOS, EOS, PAD, Component, encode
from .ir import Fault

MAX_RECORD_BYTES = 1024 * 1024
CACHE_KIB = 512
SAMPLER = "text-feistel-blake2s-v1"


def shuffled_index(position, count, seed, epoch):
    """Cycle-walk a four-round balanced Feistel permutation into [0, count)."""
    if count < 2:
        return position
    width = ((count-1).bit_length()+1)//2
    mask = (1 << width)-1
    key = ((seed+epoch) % (1<<64)).to_bytes(8, "little")
    while True:
        left, right = position >> width, position & mask
        for r in range(4):
            block = bytes([r]) + right.to_bytes(8, "little")
            bits = hashlib.blake2s(block, key=key, digest_size=8).digest()
            left, right = right, left ^ (int.from_bytes(bits, "little") & mask)
        position = (left << width) | right
        if position < count:
            return position


def documents(stream, path, fields):
    line = 0
    while raw := stream.readline(MAX_RECORD_BYTES+1):
        line += 1
        if len(raw)>MAX_RECORD_BYTES:
            raise Fault("E-TEXT-BUDGET","Input record exceeds the byte limit.",path=str(path),line=line,limit=MAX_RECORD_BYTES)
        try:
            text = raw.removesuffix(b"\r\n") if raw.endswith(b"\r\n") else raw.removesuffix(b"\n")
            text = text.decode("utf-8-sig" if fields and line==1 else "utf-8")
        except UnicodeDecodeError as exc:
            raise Fault("E-UTF8","Invalid UTF-8 record.",path=str(path),line=line) from exc
        if fields:
            try:
                row = json.loads(text)
            except ValueError as exc:
                raise Fault("E-ROW","Invalid JSONL record.",path=str(path),line=line) from exc
            if not isinstance(row,dict) or not isinstance(row.get(fields["document"]),str):
                raise Fault("E-FIELD","Expected the mapped text field.",path=str(path),line=line,field=fields["document"])
            text = row[fields["document"]]
        yield line,text
    if not line:
        raise Fault("E-CORPUS","Corpus contains no documents.",path=str(path))


class WindowSplit:
    def __init__(self, db, split, recipe, components, paths):
        self.db, self.split, self.context = db, split, recipe.context
        self.rows = 0
        spec = recipe.portable_text
        self.pad = spec.pad if spec else PAD
        bos,eos = (spec.bos,spec.eos) if spec else (BOS,EOS)
        fingerprint = hashlib.sha256()
        with ExitStack() as stack:
            active = [(c,documents(stack.enter_context(p.open("rb")),p,recipe.fields)) for c,p in zip(components,paths,strict=True)]
            number = 0
            while active:
                remaining = []
                for component, lines in active:
                    for _ in range(component.take):
                        record = next(lines,None)
                        if record is None:
                            break
                        source_line,text = record
                        number += 1
                        key = hashlib.sha256(text.encode("utf-8")).digest()
                        fingerprint.update(key)
                        if split==0:
                            db.execute("insert or ignore into docs values (?)",(key,))
                        elif db.execute("select 1 from docs where hash=?",(key,)).fetchone():
                            raise Fault("E-SPLIT","Identical documents appear in training and validation.","bind",line=number)
                        tokens = spec.encode(text) if spec else encode(text)
                        sequence = ([] if bos is None else [bos]) + tokens + [eos]
                        for offset in range(0,len(sequence)-1,self.context):
                            identifier = f"{number}:{offset}:{key.hex()}"
                            if recipe.mix and split==0:
                                identifier += f":{component.name}:{source_line}"
                            piece = sequence[offset:offset+self.context+1]
                            payload = json.dumps(piece,separators=(",",":"))
                            fingerprint.update(identifier.encode()+b"\0"+payload.encode()+b"\0")
                            db.execute("insert into windows values (?,?,?,?)",(split,self.rows,identifier,payload))
                            self.rows += 1
                    else:
                        remaining.append((component,lines))
                active = remaining
        if not self.rows:
            raise Fault("E-CORPUS","Split contains no next-token windows.",split=split)
        self.fingerprint = fingerprint.hexdigest()

    def raw(self, indices):
        ids = []
        inputs = dict(tokens=[],targets=[],mask=[])
        for idx in indices:
            key,payload = self.db.execute("select id,tokens from windows where split=? and pos=?",(self.split,idx)).fetchone()
            seq = json.loads(payload)
            n = len(seq)-1
            pad = [self.pad]*(self.context-n)
            inputs["tokens"].append(seq[:-1]+pad)
            inputs["targets"].append(seq[1:]+pad)
            inputs["mask"].append([1]*n+[0]*len(pad))
            ids.append(key)
        return dict(ids=ids,inputs=inputs)

    def indices(self,start,size,recipe,epoch):
        for i in range(start,min(start+size,self.rows)):
            yield shuffled_index(i,self.rows,recipe.seed,epoch) if recipe.shuffle and self.split==0 else i

    def batch(self,indices):
        from .runtime import bind
        columns = self.raw(indices)["inputs"]
        values,_ = bind(self.data_fn,columns,self.torch)
        data = dict(zip(self.data_fn.params,values,strict=True))
        return [self.args[n] if n in self.args else data[n] for n in self.fn.params]

    def measure(self,entry,program,reader,torch,size,effective,counts):
        from .runtime import execute
        total,correct,weight = 0.,0,0
        for start in range(0,self.rows,size):
            args = self.batch(range(start,min(start+size,self.rows)))
            n = int(args[list(self.fn.params).index("mask")].sum().item())
            batch_counts = []
            value = execute(program,entry,effective(entry,args),torch,reader,scores=batch_counts).item()
            total += value*n
            weight += n
            if batch_counts:
                correct += batch_counts[-1]["correct"]
        if counts is not None and reduction(entry)=="masked_accuracy":
            counts.append(dict(correct=correct,total=weight,unit="tokens"))
        return total/weight


def reduction(fn):
    slot = fn.output-len(fn.params)
    if slot>=0:
        ins = fn.code[slot]
        if ins.op in ("masked_cross_entropy","masked_accuracy") and ins.operands[-1]==list(fn.params).index("mask"):
            return ins.op
    raise Fault("E-TEXT-REDUCTION","Streaming evaluation requires a direct masked_cross_entropy or masked_accuracy result using the input mask.",entry=fn.name)


@contextmanager
def window_store(source,recipe):
    if getattr(recipe,"objective",None):
        raise Fault("E-CAPABILITY","Structured tool-turn masks currently require in-memory text windows.")
    try:
        with _window_store(source,recipe) as store:
            yield store
    except sqlite3.Error as exc:
        raise Fault("E-TEXT-STORE",str(exc),"host") from exc


@contextmanager
def _window_store(source,recipe):
    components = recipe.mix or (Component("train",recipe.corpus,1),)
    paths = [(source.parent/c.path).resolve() for c in components]
    if len(set(paths))!=len(paths):
        raise Fault("E-CORPUS","Repeated source file in corpus mix.")
    validation = (source.parent/recipe.validation).resolve()
    with TemporaryDirectory() as folder, closing(sqlite3.connect(str(Path(folder)/"windows.db"))) as db:
        db.execute(f"pragma cache_size=-{CACHE_KIB}")
        db.execute("pragma journal_mode=off")
        db.execute("create table docs(hash blob primary key) without rowid")
        db.execute("create table windows(split integer,pos integer,id text,tokens text,primary key(split,pos)) without rowid")
        train = WindowSplit(db,0,recipe,components,paths)
        valid = WindowSplit(db,1,recipe,[Component("validation",recipe.validation,1)],[validation])
        db.commit()
        yield train,valid,[*paths,validation]


def bind_store(store,fn,params,torch):
    from .cli import digest
    from .dataset import bind_split, model_roots
    train,valid,paths = store
    roots = model_roots(fn)
    if not isinstance(params,dict) or params.keys()!=roots.keys():
        raise Fault("E-DATASET","Supply exactly the model parameter records.","bind")
    first = bind_split(train.raw([0]),fn,params,torch)
    for split in (train,valid):
        split.fn,split.torch = fn,torch
        split.args = {n:first.args[n] for n in roots}
        split.data_fn = replace(fn,params={k:v for k,v in fn.params.items() if k not in roots})
    train.leaves = {k:v for k,v in first.leaves.items() if k.split(".")[0] in roots}
    return train,valid,digest(["text-window-store-v1",params,train.fingerprint,valid.fingerprint]),paths


def preview(opt,reader):
    from .training_controls import choose_recipe
    name,recipe = choose_recipe(opt.recipe,reader)
    if opt.limit<1 or (opt.batch is not None and opt.batch<1):
        raise Fault("E-USAGE","Choose a positive batch or row limit.")
    with window_store(opt.source,recipe) as (train,valid,_):
        split = train if opt.split=="train" else valid
        if opt.batch is None:
            indices = range(min(opt.limit,split.rows))
        else:
            start = (opt.batch-1)*recipe.batch_size
            if start>=split.rows:
                raise Fault("E-PREVIEW","Batch index is outside this split.",actual=opt.batch)
            indices = split.indices(start,recipe.batch_size,recipe,0)
        raw = split.raw(indices)
        rows = [dict(id=key,inputs={k:v[i] for k,v in raw["inputs"].items()}) for i,key in enumerate(raw["ids"])]
        return dict(recipe=name,split=opt.split,batch=opt.batch,epoch=1,fields=recipe.fields,rows=rows)
