"""Source declarations for text contracts, parameter initialization and evaluations."""
from dataclasses import asdict, dataclass

from .ir import Fault, Record


@dataclass(frozen=True)
class TextSpec:
    context: int
    tokenizer: str = "utf8_bytes"
    documents: str = "lines"
    padding: str = "right"
    bos: int | None = 256
    eos: int = 257
    pad: int = 258

    @property
    def vocabulary(self):
        return 259

    def encode(self,text,special=False):
        return list(text.encode("utf-8"))

    def decode_bytes(self,ids):
        return bytes(ids)

    def eligible(self):
        return [*range(256),self.eos]

    def contract(self):
        from .cli import digest
        fields = {"format":"axl-text-1","vocabulary":259,**asdict(self)}
        return dict(fields,sha256=digest(fields))


@dataclass(frozen=True)
class PortableText(TextSpec):
    asset_sha256: str = ""

    @property
    def vocabulary(self):
        return self.engine.size

    def encode(self,text,special=False):
        return self.engine.encode(text,special)

    def decode_bytes(self,ids):
        return b"".join(self.engine.raw[i] for i in ids)

    def eligible(self):
        excluded = set(self.engine.special.values())-{self.eos}
        return [i for i in range(self.vocabulary) if i not in excluded]

    def contract(self):
        from .cli import digest
        fields = dict(format="axl-text-2",vocabulary=self.vocabulary,**asdict(self))
        return dict(fields,sha256=digest(fields))


def declare(reader,table):
    name = reader.name()
    if name in table:
        raise Fault("E-NAME",f"Duplicate declaration {name}.")
    reader.active = name
    return name


def parse_text(reader):
    from .assets import asset,ByteBPE
    name = declare(reader,reader.text_specs)
    reader.take("{")
    fields = {}
    engine = None
    while not reader.accept("}"):
        key = reader.name()
        if key in fields or key not in TextSpec.__dataclass_fields__:
            raise Fault("E-RECIPE",f"Repeated or unsupported text field {key}.")
        if key=="tokenizer" and reader.token.startswith('"'):
            obj,pin = asset(reader)
            engine = ByteBPE(obj)
            fields[key] = "byte_bpe"
        elif key=="bos" and reader.accept("none"):
            fields[key] = None
        elif key in ("context","bos","eos","pad"):
            extent = reader.extent()
            if not isinstance(extent,int):
                raise Fault("E-RECIPE",f"{key} requires a concrete dimension.")
            fields[key] = int(extent)
        else:
            fields[key] = reader.name()
    if not {"context","documents","padding","tokenizer"}.issubset(fields):
        raise Fault("E-RECIPE","Declare tokenizer, documents, padding and context.")
    if engine is not None:
        spec = PortableText(**fields,asset_sha256=pin)
        object.__setattr__(spec,"engine",engine)
        boundary = {spec.bos,spec.eos,spec.pad}-{None}
        if (not {"bos","eos","pad"}<=fields.keys() or not boundary<=set(engine.special.values()) or
                spec.context<1 or (spec.documents,spec.padding)!=("lines","right")):
            raise Fault("E-TOKENIZER","Declare BOS, EOS and PAD from special IDs with positive context, lines and right padding.")
    else:
        spec = TextSpec(**fields)
    if engine is None and (spec.context<1 or spec!=TextSpec(spec.context)):
        raise Fault("E-RECIPE","Expected positive context and the utf8_bytes/lines/right profile with BOS 256, EOS 257, PAD 258.")
    reader.text_specs[name] = spec
    reader.active = None


def unsigned(reader):
    token = reader.token
    if not token.isascii() or not token.isdigit() or int(token)>=2**64:
        raise Fault("E-INIT","Expected an unsigned 64-bit seed.")
    reader.i += 1
    return int(token)


def initializer(reader):
    kind = reader.name()
    if kind in ("ones","zeros"):
        return {"init":kind}
    if kind!="xavier_uniform":
        raise Fault("E-INIT",f"Unknown initializer {kind}.")
    reader.take("(")
    seed = unsigned(reader)
    reader.take(")")
    return dict(init=kind,seed=seed)


def resolved_initializers(reader,fn,names=None):
    from .runtime import initialize
    def resolve(path,record,offset):
        rules = reader.initializers[record.name]
        tree = {}
        for field,typ in record.fields:
            rule = rules.get(field)
            if isinstance(typ,Record):
                tree[field] = resolve(path+"."+field,typ,offset+(rule or 0))
            else:
                rule = rule or rules.get("*")
                if rule is None:
                    raise Fault("E-INIT",f"Missing initializer for {path}.{field}.")
                raw = dict(rule)
                if "seed" in raw:
                    raw["seed"] += offset
                tree[field] = initialize(path+"."+field,typ,raw,None)
        return tree
    return {n:resolve(n,t,0) for n,t in fn.params.items() if isinstance(t,Record) and (names is None or n in names)}


def initialized_inputs(reader,fn,inputs):
    if not isinstance(inputs,dict):
        return inputs
    def annotated(record):
        return bool(reader.initializers[record.name]) or any(isinstance(t,Record) and annotated(t) for _,t in record.fields)
    missing = [n for n,t in fn.params.items() if n not in inputs and isinstance(t,Record) and annotated(t)]
    return inputs | resolved_initializers(reader,fn,missing) if missing else inputs


@dataclass(frozen=True)
class Evaluation:
    generation: str
    recipe: str
    split: str
    delimiter: str


def parse_evaluation(reader):
    from .testing import string
    name = declare(reader,reader.evaluations)
    reader.take("for")
    reader.take("generation")
    generation = reader.name()
    reader.take("{")
    reader.take("split")
    recipe = reader.name()
    reader.take(".")
    split = reader.name()
    for keyword in ("prompt","through","first"):
        reader.take(keyword)
    delimiter = string(reader)
    for keyword in ("expect","remaining_text","then","eos","}"):
        reader.take(keyword)
    policy = reader.generations.get(generation)
    data = reader.recipes.get(recipe)
    if (not policy or not data or data.corpus is None or split not in ("train","validation") or not delimiter
            or policy.spec(reader)!=(data.portable_text or TextSpec(data.context,data.tokenizer,data.documents,data.padding))):
        raise Fault("E-EVALUATION","Use a declared generator, compatible text split and nonempty delimiter.")
    reader.evaluations[name] = Evaluation(generation,recipe,split,delimiter)
    reader.active = None
