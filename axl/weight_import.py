"""Import an explicitly mapped, local PyTorch state_dict into a native AXL model."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import math
import re
from pickle import UnpicklingError

from .authoring import declare
from .dataset import export_model
from .ir import Fault
from .recipe import parameter_types


@dataclass(frozen=True)
class Binding:
    source: str
    target: str
    transform: str


@dataclass(frozen=True)
class WeightImport:
    entry: str
    source: str
    format: str
    text: str | None
    bindings: tuple[Binding,...]
    ties: tuple[tuple[str,str],...] = ()
    inventory_sha256: str | None = None
    budget_mib: int | None = None
    buffer_bytes: int | None = None
    namespace: str | None = None


def parse_weights(reader):
    from .testing import string
    name = declare(reader,reader.weight_imports)
    reader.take("for")
    entry = reader.name()
    if reader.accept("."):
        reader.take("forward")
        entry += ".forward"
    if entry not in reader.functions:
        raise Fault("E-WEIGHTS",f"Declare the model entry {entry} first.")
    types = parameter_types(reader.functions[entry])
    if not types:
        raise Fault("E-WEIGHTS","Weight imports require model parameter records.")
    fields,bindings,sources,targets = {},[],set(),set()
    ties = {}
    reader.take("{")
    while not reader.accept("}"):
        key = reader.name()
        if key=="tie":
            alias = string(reader)
            reader.take("=")
            target = reader.name()
            while reader.accept("."):
                target += "."+reader.name()
            if not alias or alias in ties or target not in types:
                raise Fault("E-WEIGHTS-ALIAS","Tie a unique external key to an existing AXL leaf.")
            ties[alias] = target
        elif key=="map":
            target = reader.name()
            while reader.accept("."):
                target += "."+("*" if reader.accept("*") else reader.name())
                if reader.accept("*"):
                    target += "*"
            reader.take("=")
            source = string(reader)
            transform = "transpose" if reader.accept("transpose") else "identity"
            pairs = [(target,source)]
            if "*" in target or "*" in source:
                if target.count("*")!=1 or source.count("*")!=1:
                    raise Fault("E-WEIGHTS","Use one matching capture on each side of a weight pattern.")
                head,tail = target.split("*")
                pattern = re.compile(re.escape(head)+r"([^.]+)"+re.escape(tail))
                pairs = [(path,source.replace("*",m[1])) for path in types if (m:=pattern.fullmatch(path))]
                if not pairs:
                    raise Fault("E-WEIGHTS","Mapping pattern matched no parameters.",target=target)
            for path,external in pairs:
                if not external or external in sources or path in targets or path not in types:
                    raise Fault("E-WEIGHTS","Each external key and declared target must be mapped exactly once.",source_key=external,target=path)
                typ = types[path]
                if typ is None or any(not isinstance(d,int) for d in typ) or (transform=="transpose" and len(typ)!=2):
                    raise Fault("E-WEIGHTS","Import requires concrete tensor shapes and rank-two transposes.",target=path)
                sources.add(external)
                targets.add(path)
                bindings.append(Binding(external,path,transform))
        elif key in ("budget_mib","buffer_bytes") and key not in fields:
            from .authoring import unsigned
            value = unsigned(reader)
            if not value or key=="buffer_bytes" and (value%8 or not 8<=value<=64*1024**2):
                raise Fault("E-MEMORY-BUDGET","Use a positive budget and a multiple-of-eight buffer up to 64 MiB.")
            fields[key] = value
        elif key in ("source","format","text","inventory_sha256","namespace") and key not in fields:
            fields[key] = string(reader) if key in ("source","inventory_sha256","namespace") else reader.name()
        else:
            raise Fault("E-WEIGHTS",f"Unknown or repeated import field {key}.")
    if fields.get("format") not in ("pytorch_state_dict","safetensors","safetensors_index") or not fields.get("source","").strip():
        raise Fault("E-WEIGHTS","Specify a local PyTorch state dictionary, Safetensors file or Safetensors index.")
    pin = fields.get("inventory_sha256")
    if pin is not None and (fields["format"]=="pytorch_state_dict" or not re.fullmatch("[0-9a-f]{64}",pin)):
        raise Fault("E-WEIGHTS-PIN","Use a lowercase SHA-256 inventory digest for Safetensors.")
    if fields["format"]=="pytorch_state_dict" and ("buffer_bytes" in fields or "budget_mib" in fields):
        raise Fault("E-MEMORY-BUDGET","Bounded import settings require Safetensors.")
    if set(ties)&sources or ties and fields["format"]=="pytorch_state_dict":
        raise Fault("E-WEIGHTS-ALIAS","Tie distinct redundant keys in a Safetensors checkpoint.")
    if "text" in fields and fields["text"] not in reader.text_specs:
        raise Fault("E-WEIGHTS","Unknown text specification.",actual=fields["text"])
    if types.keys()!=targets:
        raise Fault("E-WEIGHTS","Missing parameter mappings.",missing=sorted(types.keys()-targets))
    namespace = fields.get("namespace")
    if namespace is not None:
        if not re.fullmatch(r"(?:[A-Za-z0-9_]+\.)+",namespace) or fields["format"]=="pytorch_state_dict":
            raise Fault("E-WEIGHTS","Use a dotted Safetensors namespace ending in a period.")
        if any(not key.startswith(namespace) for key in sources | ties.keys()):
            raise Fault("E-WEIGHTS","All mapped and tied keys must belong to the selected namespace.")
    reader.weight_imports[name] = WeightImport(entry,fields["source"],fields["format"],fields.get("text"),tuple(bindings),tuple(ties.items()),pin,fields.get("budget_mib"),fields.get("buffer_bytes"),namespace)
    reader.active = None


def choose(reader,case):
    plans = reader.weight_imports
    name = next(iter(plans)) if case is None and len(plans)==1 else case
    if name not in plans:
        raise Fault("E-WEIGHTS","Select a declared weight import with --case.",expected=list(plans))
    return name,plans[name]


def import_weights(opt,reader,program,torch,env):
    from .cli import digest
    from .safeweights import Catalog
    name,plan = choose(reader,opt.case)
    source = opt.source.parent/plan.source
    if opt.out and opt.out.resolve() in (source.resolve(),opt.source.resolve()):
        raise Fault("E-ARTIFACT","Choose an output distinct from both input files.","import")
    from .weight_store import DEFAULT_BUFFER,write_store
    buffer_size = getattr(opt,"buffer_bytes",None)
    if buffer_size is None:
        buffer_size = plan.buffer_bytes or DEFAULT_BUFFER
    if not 8<=buffer_size<=64*1024**2 or buffer_size%8:
        raise Fault("E-USAGE","Use a buffer between 8 bytes and 64 MiB in multiples of eight.")
    binary = bool(opt.out and opt.out.suffix.lower()==".axlw")
    budget = getattr(opt,"budget_mib",None)
    if plan.budget_mib is not None:
        budget = plan.budget_mib if budget is None else min(budget,plan.budget_mib)
    if budget is not None and not (binary or getattr(opt,"plan",False)):
        raise Fault("E-USAGE","Select an .axlw output or --plan for a bounded import.")
    if binary and plan.format=="pytorch_state_dict":
        raise Fault("E-USAGE","Binary streaming import requires Safetensors.")
    catalog = None
    if plan.format=="pytorch_state_dict":
        if getattr(opt,"plan",False):
            raise Fault("E-USAGE","Header preflight requires Safetensors.")
        raw = source.read_bytes()
        file_hash = sha256(raw).hexdigest()
        try:
            state = torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
        except (UnpicklingError,EOFError,RuntimeError,ValueError,KeyError,IndexError,TypeError) as exc:
            raise Fault("E-WEIGHTS-FORMAT","Expected a local PyTorch tensor state_dict.","import") from exc
        if not isinstance(state,dict) or any(not isinstance(k,str) for k in state):
            raise Fault("E-WEIGHTS-FORMAT","Expected a dictionary with string keys.","import")
    else:
        metadata_left = None
        if budget is not None:
            from .weight_store import metadata_allowance
            metadata_left = metadata_allowance(budget,buffer_size)
        catalog = Catalog(source,plan.format=="safetensors_index",metadata_left)
        state = catalog.entries
        if any(p and p.resolve() in catalog.files.values() for p in (opt.out,*getattr(opt,"protected_outputs",()))):
            raise Fault("E-ARTIFACT","Output would overwrite a checkpoint shard.")
    keys = {b.source for b in plan.bindings}|{a for a,_ in plan.ties}
    selected = state.keys() if plan.namespace is None else {key for key in state if key.startswith(plan.namespace)}
    if keys!=selected:
        raise Fault("E-WEIGHTS-KEYS","External tensor keys differ from the mapping.","import",
                    missing=sorted(keys-selected),unexpected=sorted(selected-keys))
    fn = program[plan.entry]
    types = parameter_types(fn)
    bindings = {b.target:b for b in plan.bindings}
    if catalog:
        total = 0
        for key,b in [(b.source,b) for b in plan.bindings]+[(a,bindings[t]) for a,t in plan.ties]:
            _,_,desc = state[key]
            expected = list(types[b.target])
            if b.transform=="transpose":
                expected.reverse()
            if desc["shape"]!=expected:
                raise Fault("E-WEIGHTS-SHAPE","External shape differs from declaration.",key=key,expected=expected,actual=desc["shape"])
            start,end = desc["data_offsets"]
            total += end-start
        from .weight_store import memory_plan
        memory = memory_plan(catalog,plan,reader,name,types,source,buffer_size,budget)
        if getattr(opt,"plan",False):
            elements = sum(math.prod(types[b.target]) for b in plan.bindings)
            return dict(**memory,status="headers_checked",entry=plan.entry,shards=len(catalog.files),external_keys=len(keys),
                        namespace=plan.namespace,excluded_keys=len(state)-len(keys),
                        independent_leaves=len(bindings),ties=len(plan.ties),stored_bytes=total,
                        native_f64_bytes=8*elements,native_f32_bytes=4*elements,parameters=elements,
                        checkpoint_file_bytes=sum(p.stat().st_size for p in set(catalog.files.values())|{source.resolve()}),
                        import_buffer_bytes=buffer_size,
                        packed_payload_bytes=sum(state[b.source][2]["data_offsets"][1]-state[b.source][2]["data_offsets"][0] for b in plan.bindings),
                        execution_weight_bytes=elements*(4 if reader.precision=="f32" else 8),
                        execution_peak_bytes=None,execution_excludes=["mapped source pages","activations","gradients","optimizer state","allocator"],
                        import_excludes=["backend baseline","allocator and OS cache variation"])
        if binary:
            return dict(write_store(opt,reader,fn,name,plan,catalog,env,torch,buffer_size),**memory)
    if not opt.out:
        raise Fault("E-USAGE","Specify --out to import weights or --plan for Safetensors preflight.")
    arguments = {}
    storages = {}
    inventory = {}
    for b in plan.bindings:
        if catalog:
            value,inventory[b.source] = catalog.load(b.source,torch)
            value = value.to(torch.float64)
        else:
            value = state[b.source]
        if (not isinstance(value,torch.Tensor) or value.layout!=torch.strided or value.dtype!=torch.float64
                or value.device.type!="cpu" or value.is_nested):
            raise Fault("E-WEIGHTS-DTYPE","Expected a dense f64 tensor.","import",source_key=b.source)
        storage = value.untyped_storage()
        if not catalog and storage.nbytes():
            pointer = storage.data_ptr()
            if pointer in storages:
                raise Fault("E-WEIGHTS-ALIAS","Independent AXL leaves cannot preserve shared checkpoint storage.",
                            "import",source_keys=[storages[pointer],b.source])
            storages[pointer] = b.source
        expected = tuple(types[b.target])
        source_shape = expected[::-1] if b.transform=="transpose" else expected
        if tuple(value.shape)!=source_shape:
            raise Fault("E-WEIGHTS-SHAPE","External shape differs from mapped shape.","import",
                        source_key=b.source,target=b.target,expected=list(source_shape),actual=list(value.shape))
        if not value.isfinite().all().item():
            raise Fault("E-WEIGHTS-VALUE","Weight contains nonfinite values.","import",source_key=b.source)
        node = arguments
        *path,leaf = b.target.split(".")
        for field in path:
            node = node.setdefault(field,{})
        from .runtime import float_dtype
        value = value.to(float_dtype(torch))
        if not value.isfinite().all().item():
            raise Fault("E-WEIGHTS-VALUE","Weight exceeds execution precision.",source_key=b.source)
        node[leaf] = value.T if b.transform=="transpose" else value
    if catalog:
        for alias,target in plan.ties:
            _,inventory[alias] = catalog.load(alias,torch)
            ref = inventory[bindings[target].source]
            if any(inventory[alias][k]!=ref[k] for k in ("dtype","shape","sha256")):
                raise Fault("E-WEIGHTS-ALIAS","Tied external tensors differ.",key=alias,target=target)
        from hashlib import file_digest
        with source.open('rb') as stream:
            file_hash = file_digest(stream,'sha256').hexdigest()
    origin = dict(format=plan.format,file_sha256=file_hash,declaration=name,
                  entry=plan.entry,mapping=[asdict(b) for b in plan.bindings])
    if catalog:
        inventory_hash = digest(inventory)
        if plan.inventory_sha256 and inventory_hash!=plan.inventory_sha256:
            raise Fault("E-WEIGHTS-PIN","Weight inventory differs from its declared digest.",actual=inventory_hash,expected=plan.inventory_sha256)
        origin.update(inventory=inventory,inventory_digest=inventory_hash,ties=dict(plan.ties))
    export_model(opt.out,reader,fn,arguments,env,0,text_spec=reader.text_specs.get(plan.text),origin=origin)
    return dict(status="imported",model=str(opt.out),tensors=len(plan.bindings),file_sha256=origin["file_sha256"],
                entry=plan.entry,environment=env,**({"inventory_sha256":inventory_hash,"tensor_digest":digest({k:v["sha256"] for k,v in inventory.items()})} if catalog else {}))
