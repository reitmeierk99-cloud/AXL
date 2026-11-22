"""Deterministic local UTF-8 line documents for causal language-model training."""
import hashlib
import json
from dataclasses import dataclass

from .ir import Fault

BOS,EOS,PAD = 256,257,258


def encode(text):
    return list(text.encode("utf-8"))


def decode(ids):
    """Decode payload bytes. Boundary and padding IDs are deliberately outside the byte alphabet."""
    ids = list(ids)
    if any(type(i) is not int or not 0<=i<256 for i in ids):
        raise Fault("E-TOKEN","Expected byte IDs from 0 through 255.","decode")
    try:
        return bytes(ids).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Fault("E-UTF8","Invalid UTF-8 byte sequence.","decode",byte=exc.start) from exc


def documents(path):
    raw = path.read_bytes()
    if not raw:
        raise Fault("E-CORPUS","Corpus contains no documents.","bind",path=str(path))
    try:
        text = raw.decode("utf-8").replace("\r\n","\n")
    except UnicodeDecodeError as exc:
        raise Fault("E-UTF8","Invalid UTF-8 corpus.","bind",path=str(path),byte=exc.start) from exc
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return lines


def windows(lines,context,spec=None):
    ids = []
    columns = dict(tokens=[],targets=[],mask=[])
    for number,line in enumerate(lines,1):
        payload = spec.encode(line) if spec else encode(line)
        key = hashlib.sha256(line.encode()).hexdigest()
        prefix = [] if spec and spec.bos is None else [spec.bos if spec else BOS]
        sequence = [*prefix,*payload,spec.eos if spec else EOS]
        for offset in range(0,len(sequence)-1,context):
            tokens = sequence[offset:offset+context+1]
            length = len(tokens)-1
            pad = [spec.pad if spec else PAD]*(context-length)
            columns["tokens"].append(tokens[:-1]+pad)
            columns["targets"].append(tokens[1:]+pad)
            columns["mask"].append([1]*length+[0]*len(pad))
            ids.append(f"{number}:{offset}:{key}")
    return dict(ids=ids,inputs=columns)


@dataclass(frozen=True)
class Component:
    name: str
    path: str
    take: int


def parse_mix(reader):
    from .testing import string
    name = reader.name()
    if name in reader.corpora:
        raise Fault("E-CORPUS", "Duplicate corpus name.", actual=name)
    reader.take("=")
    reader.take("interleave")
    reader.take("{")
    components = []
    names = set()
    while not reader.accept("}"):
        label = reader.name()
        path = string(reader)
        take = 1
        if reader.accept("take"):
            if not reader.token.isascii() or not reader.token.isdigit() or int(reader.token) < 1:
                raise Fault("E-CORPUS", "take requires a positive integer.")
            take = int(reader.token)
            reader.i += 1
        if label in names or not path.strip():
            raise Fault("E-CORPUS", "Each component needs a unique label and nonempty local path.", actual=label)
        names.add(label)
        components.append(Component(label, path, take))
    if not components:
        raise Fault("E-CORPUS", "An interleave needs at least one component.")
    reader.corpora[name] = tuple(components)


def read_documents(source,recipe,*,origins=None):
    def texts(path):
        mapping = getattr(recipe,"fields",None)
        if not mapping:
            return documents(path)
        from .rows import records
        lines = []
        for i,row in enumerate(records(path,mapping),1):
            if not isinstance(row["document"],str):
                raise Fault("E-FIELD","Mapped document must be text.",path=str(path),line=i)
            lines.append(row["document"])
        if not lines:
            raise Fault("E-CORPUS","Empty text dataset.",path=str(path))
        return lines
    components = recipe.mix or (Component("train",recipe.corpus,1),)
    paths = [(source.parent / c.path).resolve() for c in components]
    if len(set(paths)) != len(paths):
        raise Fault("E-CORPUS", "Repeated source file in corpus mix.", "bind")
    streams = [(c, texts(p)) for c,p in zip(components,paths)]
    paths.append((source.parent / recipe.validation).resolve())
    valid = texts(paths[-1])
    train = []
    active = [(c, rows, 0) for c,rows in streams]
    while active:
        remaining = []
        for component, rows, start in active:
            stop = min(start + component.take, len(rows)) if recipe.mix else len(rows)
            train.extend(rows[start:stop])
            if origins is not None and recipe.mix:
                origins.extend((component.name, i+1) for i in range(start,stop))
            if stop < len(rows):
                remaining.append((component,rows,stop))
        active = remaining
    if not set(train).isdisjoint(valid):
        raise Fault("E-SPLIT","Identical documents appear in training and validation.","bind")
    return train,valid,paths


def read_corpora(source,recipe):
    origins = []
    train,valid,paths = read_documents(source,recipe,origins=origins)
    spec = getattr(recipe,"portable_text",None)
    split = windows(train,recipe.context,spec)
    if recipe.mix:
        for i,key in enumerate(split["ids"]):
            line = int(key.split(":",1)[0])
            label,source_line = origins[line-1]
            split["ids"][i] = f"{key}:{label}:{source_line}"
    return split,windows(valid,recipe.context,spec),paths


def preview(opt,reader):
    recipes = {k:r for k,r in reader.recipes.items() if r.corpus is not None}
    name = next(iter(recipes)) if opt.recipe is None and len(recipes)==1 else opt.recipe
    if name not in recipes or opt.limit<=0:
        raise Fault("E-USAGE","Choose a text recipe and a positive preview limit.","cli",expected=list(recipes))
    recipe = recipes[name]
    train,valid,_ = read_corpora(opt.source,recipe)
    split = train if opt.split=="train" else valid
    rows = []
    for i,key in enumerate(split["ids"][:opt.limit]):
        line,offset,_,*origin = key.split(":")
        rows.append(dict(line=int(line),**{("token_offset" if recipe.portable_text else "byte_offset"):int(offset)},
                         **{k:values[i] for k,values in split["inputs"].items()}))
        if origin:
            rows[-1].update(component=origin[0],source_line=int(origin[1]))
    return dict(recipe=name,split=opt.split,context=recipe.context,tokenizer=recipe.tokenizer,
                specials=(dict(BOS=recipe.portable_text.bos,EOS=recipe.portable_text.eos,PAD=recipe.portable_text.pad)
                          if recipe.portable_text else dict(BOS=BOS,EOS=EOS,PAD=PAD)),windows=len(split["ids"]),rows=rows)


def render(report):
    names = {value:key for key,value in report["specials"].items()}
    def show(token):
        if token in names:
            return names[token]
        if report["tokenizer"]!="utf8_bytes":
            return str(token)
        return json.dumps(chr(token)) if 32<=token<127 else f"0x{token:02X}"
    lines = [f"{report['recipe']} | {report['split']} | context {report['context']} | {report['windows']} windows"]
    for row in report["rows"]:
        pairs = [f"{show(a)} -> {show(b)}" for a,b,m in zip(row["tokens"],row["targets"],row["mask"]) if m]
        origin = f" ({row['component']} line {row['source_line']})" if "component" in row else ""
        unit = "byte_offset" if "byte_offset" in row else "token_offset"
        lines.append(f"Line {row['line']}{origin}, {unit.replace('_',' ')} {row[unit]} | " + ", ".join(pairs))
        if 0 in row["mask"]:
            lines.append(f"  {row['mask'].count(0)} padded positions excluded")
    return "\n".join(lines)
