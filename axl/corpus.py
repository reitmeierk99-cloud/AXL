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
            mask = line.target_mask[offset:offset+length] if hasattr(line,"target_mask") else [1]*length
            columns["mask"].append(mask+[0]*len(pad))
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
    if name in reader.corpora or name in reader.conversations:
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
        if getattr(recipe,"objective",None):
            from .tool_objective import read_turns
            return read_turns(path,recipe)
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
    from .conversation_tables import training_turns
    tables = getattr(recipe,"turn_tables",None) or {}
    paths = [] if "corpus" in tables else [(source.parent / c.path).resolve() for c in components]
    if len(set(paths)) != len(paths):
        raise Fault("E-CORPUS", "Repeated source file in corpus mix.", "bind")
    streams = [(c, texts(p)) for c,p in zip(components,paths)]
    if "corpus" in tables:
        streams = [(components[0], training_turns(tables["corpus"],recipe))]
    if "validation" in tables:
        valid = training_turns(tables["validation"],recipe)
    else:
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


def read_corpora(source,recipe,*,preview_rows=None,preview_roles=None,exposure=None,reserved_prompts=(),development_prompts=()):
    origins = []
    train,valid,paths = read_documents(source,recipe,origins=origins)
    for label,lines in (("train",train),("validation",valid)):
        reserved = set(reserved_prompts)
        if label == "train":
            reserved.update(development_prompts)
        if reserved:
            prefixes = tuple(sorted(reserved))
            for i,line in enumerate(lines,1):
                if hasattr(line,"user"):
                    matched = line.user if line.user in reserved else None
                else:
                    # Raw documents encode the prompt as a prefix without a role boundary.
                    matched = next((p for p in prefixes if line.startswith(p)),None)
                if matched is not None:
                    raise Fault("E-SPLIT","A reserved evaluation prompt appears in this split.",
                                split=label,line=i,actual=matched)
        if preview_rows is not None and lines and hasattr(lines[0],"example"):
            preview_rows[label] = [line.example for line in lines]
        if getattr(recipe,"objective",None) and preview_roles is not None:
            preview_roles[label] = [list(line.roles)+[("eos",1)] for line in lines]
    spec = getattr(recipe,"portable_text",None)
    split = windows(train,recipe.context,spec)
    if exposure is not None and (recipe.turn_tables or {}).get("corpus"):
        exposure.bind(train,split)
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
    roles = {}
    examples = {}
    train,valid,_ = read_corpora(opt.source,recipe,preview_roles=roles,preview_rows=examples)
    split = train if opt.split=="train" else valid
    rows = []
    for i,key in enumerate(split["ids"][:opt.limit]):
        line,offset,_,*origin = key.split(":")
        rows.append(dict(line=int(line),**{("token_offset" if recipe.portable_text else "byte_offset"):int(offset)},
                         **{k:values[i] for k,values in split["inputs"].items()}))
        if opt.split in examples:
            rows[-1]["conversation"] = examples[opt.split][int(line)-1]
        if recipe.objective:
            rows[-1]["scored_targets"] = sum(rows[-1]["mask"])
            rows[-1]["roles"] = [dict(role=r,targets=n,scored=r in ("call","answer","eos"))
                                 for r,n in roles[opt.split][int(line)-1]]
        if origin:
            rows[-1].update(component=origin[0],source_line=int(origin[1]))
    table = (recipe.turn_tables or {}).get("corpus" if opt.split=="train" else "validation")
    counts = {} if not table else {g["name"]:len(g["keys"])*len(g["outcomes"]) for g in table["groups"]}
    return dict(recipe=name,split=opt.split,context=recipe.context,tokenizer=recipe.tokenizer,
                **({"group_counts":counts} if table else {}),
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
    if "group_counts" in report:
        lines.append("Groups: "+", ".join(f"{k}={v}" for k,v in report["group_counts"].items()))
    for row in report["rows"]:
        pairs = [f"{show(a)} -> {show(b)}" for a,b,m in zip(row["tokens"],row["targets"],row["mask"]) if m]
        origin = f" ({row['component']} line {row['source_line']})" if "component" in row else ""
        unit = "byte_offset" if "byte_offset" in row else "token_offset"
        lines.append(f"Line {row['line']}{origin}, {unit.replace('_',' ')} {row[unit]} | " + ", ".join(pairs))
        if "conversation" in row:
            lines.append("  " + json.dumps(row["conversation"],ensure_ascii=False))
        if "roles" in row:
            lines.append("  " + ", ".join(f"{part['role']} {part['targets']} ({'scored' if part['scored'] else 'context'})"
                                          for part in row["roles"]))
        if 0 in row["mask"]:
            excluded = "context or padded positions" if "scored_targets" in row else "padded positions"
            lines.append(f"  {row['mask'].count(0)} {excluded} excluded")
    return "\n".join(lines)
