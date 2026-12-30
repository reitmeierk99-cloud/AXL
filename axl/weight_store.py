"""A single-file, relocatable base model. Tensor payloads retain external byte order and layout."""
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile

from .ir import Fault

MAGIC = b"AXLWGT1\n"
FOOTER = struct.Struct("<Q32s")
DEFAULT_BUFFER = 1 << 20
MAX_MANIFEST = 64 << 20


def require(condition, message):
    if not condition:
        raise Fault("E-WEIGHT-STORE", message)


class Backing:
    def __init__(self,file):
        self.file = file

    def __del__(self):
        self.file.close()


class PackedTensor(dict):
    """Only model metadata is JSON-serializable. The open backing file follows rename."""
    def __init__(self, descriptor, backing):
        super().__init__(descriptor)
        self.backing = backing

    def eager(self, torch, dtype):
        from .safeweights import TYPES
        count = math.prod(self["shape"])
        if not count:
            return torch.empty(self["shape"],dtype=dtype,device="cpu")
        start = self["offset"]
        page = start - start % mmap.ALLOCATIONGRANULARITY
        delta = start-page
        kind, size = TYPES[self["dtype"]]
        view = mmap.mmap(self.backing.file.fileno(),delta+count*size,access=mmap.ACCESS_COPY,offset=page)
        value = torch.frombuffer(view,dtype=getattr(torch,kind),count=count,offset=delta)
        if self["transpose"]:
            return value.reshape(self["shape"][::-1]).T.to(dtype,copy=True,memory_format=torch.contiguous_format)
        return value.reshape(self["shape"]).to(dtype)


def read_store(path):
    from .safeweights import TYPES,object_json
    file = Path(path).open("rb")
    try:
        require(sys.byteorder=="little","A little-endian execution host is required.")
        require(file.read(len(MAGIC))==MAGIC,"Unknown weight store format.")
        size = file.seek(0,2)
        require(size>=len(MAGIC)+FOOTER.size,"Truncated weight store.")
        file.seek(-FOOTER.size,2)
        length,checksum = FOOTER.unpack(file.read(FOOTER.size))
        end = size-FOOTER.size-length
        require(length<=MAX_MANIFEST and end>=len(MAGIC),"Invalid model manifest size.")
        file.seek(end)
        raw = file.read(length)
        require(hashlib.sha256(raw).digest()==checksum,"Model manifest checksum differs.")
        model = object_json(raw)
        require(isinstance(model.get("identity"),dict) and isinstance(model.get("parameters"),dict),"Invalid model metadata.")
        leaves = []
        owner = Backing(file)
        def visit(tree):
            require(isinstance(tree,dict),"Invalid parameter tree.")
            if set(tree)=={"shape","dtype","offset","transpose","sha256"}:
                shape = tree["shape"]
                require(isinstance(shape,list) and all(type(n) is int and n>=0 for n in shape)
                        and isinstance(tree["dtype"],str) and tree["dtype"] in TYPES and type(tree["offset"]) is int and type(tree["transpose"]) is bool
                        and isinstance(tree["sha256"],str) and len(tree["sha256"])==64
                        and (not tree["transpose"] or len(shape)==2),"Invalid model leaf.")
                leaves.append((tree["offset"],math.prod(shape)*TYPES[tree["dtype"]][1],tree["sha256"]))
                return PackedTensor(tree,owner)
            return {k:visit(v) for k,v in tree.items()}
        model["parameters"] = visit(model["parameters"])
        del visit
        cursor = len(MAGIC)
        for start,length,checksum in sorted(leaves):
            padding = -cursor % 8
            require(start==cursor+padding and start+length<=end,"Invalid or overlapping model payload ranges.")
            file.seek(cursor)
            require(file.read(padding)==bytes(padding),"Invalid alignment padding.")
            h = hashlib.sha256()
            remaining = length
            while remaining:
                block = file.read(min(DEFAULT_BUFFER,remaining))
                require(block,"Truncated tensor.")
                h.update(block)
                remaining -= len(block)
            require(h.hexdigest()==checksum,"Tensor checksum differs.")
            cursor = start+length
        require(cursor==end,"Unexpected model payload bytes.")
        return model
    except BaseException:
        file.close()
        raise


def stream_tensor(catalog,key,dest,buffer,torch,precision):
    from .safeweights import TYPES
    shard,base,row = catalog.entries[key]
    start,end = row["data_offsets"]
    kind,_ = TYPES[row["dtype"]]
    h = hashlib.sha256()
    with catalog.files[shard].open("rb") as src:
        src.seek(base+start)
        remaining = end-start
        while remaining:
            chunk = memoryview(buffer)[:min(remaining,len(buffer))]
            require(src.readinto(chunk)==len(chunk),"Shard changed during import.")
            values = torch.frombuffer(chunk,dtype=getattr(torch,kind))
            lo,hi = torch.aminmax(values)
            if not all(math.isfinite(v.to(precision).item()) for v in (lo,hi)):
                raise Fault("E-WEIGHTS-VALUE","Nonfinite or unrepresentable weight.",source_key=key)
            h.update(chunk)
            if dest is not None:
                dest.write(chunk)
            remaining -= len(chunk)
    return dict(shard=shard,dtype=row["dtype"],shape=row["shape"],sha256=h.hexdigest())


def write_store(opt,reader,fn,name,plan,catalog,env,torch,buffer_size):
    from dataclasses import asdict
    from .cli import digest
    from .dataset import model_roots
    from .identity import Graph
    from .runtime import float_dtype
    require(sys.byteorder=="little","A little-endian execution host is required.")
    parameters,inventory = {},{}
    buffer = bytearray(buffer_size)
    source = opt.source.parent/plan.source
    out = opt.out
    with source.open("rb") as f:
        file_hash = hashlib.file_digest(f,"sha256").hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp = NamedTemporaryFile(dir=out.parent,delete=False)
    try:
        with tmp:
            tmp.write(MAGIC)
            for b in plan.bindings:
                tmp.write(bytes(-tmp.tell() % 8))
                offset = tmp.tell()
                info = stream_tensor(catalog,b.source,tmp,buffer,torch,float_dtype(torch))
                inventory[b.source] = info
                transpose = b.transform=="transpose"
                node = parameters
                *parts,leaf = b.target.split(".")
                for part in parts:
                    node = node.setdefault(part,{})
                node[leaf] = dict(shape=info["shape"][::-1] if transpose else info["shape"],
                                  dtype=info["dtype"],offset=offset,transpose=transpose,sha256=info["sha256"])
            sources = {b.target:b.source for b in plan.bindings}
            for alias,target in plan.ties:
                alias_info = stream_tensor(catalog,alias,None,buffer,torch,float_dtype(torch))
                if any(alias_info[k]!=inventory[sources[target]][k] for k in ("dtype","shape","sha256")):
                    raise Fault("E-WEIGHTS-ALIAS","Tied external tensors differ.",key=alias,target=target)
                inventory[alias] = alias_info
            inventory_hash = digest(inventory)
            if plan.inventory_sha256 and inventory_hash!=plan.inventory_sha256:
                raise Fault("E-WEIGHTS-PIN","Weight inventory differs from its declared digest.",actual=inventory_hash)
            origin = dict(format=plan.format,file_sha256=file_hash,declaration=name,entry=plan.entry,
                          mapping=[asdict(b) for b in plan.bindings],inventory=inventory,inventory_digest=inventory_hash,ties=dict(plan.ties))
            roots = model_roots(fn)
            model = dict(source=reader.source_digest(),identity=Graph(reader).contract(roots),environment=env,
                         roots=roots,parameters=parameters,step=0,origin=origin)
            if plan.text:
                model["text_contract"] = reader.text_specs[plan.text].contract()
            raw = json.dumps(model,sort_keys=True,separators=(",",":")).encode()
            require(len(raw)<=MAX_MANIFEST,"Model manifest exceeds the supported size.")
            tmp.write(raw)
            tmp.write(FOOTER.pack(len(raw),hashlib.sha256(raw).digest()))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name,out)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dict(status="imported",storage="axlw-1",model=str(out),tensors=len(plan.bindings),environment=env,
                entry=plan.entry,file_sha256=file_hash,inventory_sha256=inventory_hash,
                tensor_digest=digest({k:v["sha256"] for k,v in inventory.items()}))


def bound_base_key(model,arguments,torch,*,logical_dtype=None):
    """Bind equivalent legacy JSON and packed bases to the same logical weight content."""
    import ctypes
    from .cli import digest
    width = torch.empty((),dtype=logical_dtype).element_size() if logical_dtype is not None else None
    def chunks(value):
        # A mixed bound base hashes canonical eager FP32 bytes, upcasting
        # only a bounded chunk instead of constructing a widened model.
        if value.numel()*(width or value.element_size())<=DEFAULT_BUFFER:
            data = value.detach()
            if logical_dtype is not None:
                data = data.to(logical_dtype)
            data = data.contiguous()
            yield ctypes.string_at(data.data_ptr(),data.numel()*data.element_size()) if data.numel() else b""
        else:
            axis = next(i for i,n in enumerate(value.shape) if n>1)
            for piece in value.tensor_split(2,dim=axis):
                yield from chunks(piece)
    def tree(value):
        if isinstance(value,dict):
            return {k:tree(v) for k,v in value.items()}
        h = hashlib.sha256()
        for chunk in chunks(value):
            h.update(chunk)
        return dict(shape=list(value.shape),sha256=h.hexdigest())
    metadata = dict(model,parameters={k:tree(arguments[k]) for k in model["roots"]})
    return digest(metadata)


BACKEND_RESERVE = 8 << 20
METADATA_BASE = 256 << 10
METADATA_MULTIPLIER = 12


def metadata_allowance(budget_mib,buffer_size):
    remaining = (budget_mib << 20)-buffer_size-BACKEND_RESERVE-METADATA_BASE
    if remaining<0:
        raise Fault("E-MEMORY-BUDGET","Import buffer and backend reserve exceed the budget.",budget_mib=budget_mib)
    return remaining//METADATA_MULTIPLIER


def memory_plan(catalog,plan,reader,name,types,source,buffer_size,budget_mib):
    from .recipe import selection
    # Allow for the parsed catalog, mapping/inventory dictionaries and serialized manifest.
    header_bytes = sum(base for base in {shard:base for shard,base,_ in catalog.entries.values()}.values())
    if plan.format=="safetensors_index":
        header_bytes += source.stat().st_size
    metadata = METADATA_BASE + METADATA_MULTIPLIER*header_bytes + 2048*len(catalog.entries)
    backend_reserve = BACKEND_RESERVE
    estimate = buffer_size+metadata+backend_reserve
    if budget_mib is not None and (budget_mib<=0 or estimate>budget_mib*1024**2):
        raise Fault("E-MEMORY-BUDGET","Estimated import workspace exceeds budget.",estimated_bytes=estimate,budget_mib=budget_mib)
    width = 4 if reader.precision=="f32" else 8
    weights = sum(math.prod(t)*width for t in types.values())
    recipes = {}
    for key,recipe in reader.recipes.items():
        if recipe.from_weights!=name:
            continue
        if recipe.adapter:
            extra = reader.adapters[recipe.adapter].describe()["trainable_count"]*width
            trained = extra
        else:
            names = selection(reader.functions[recipe.loss],recipe.trainable,recipe.exclude)["trainable"]
            trained = sum(math.prod(types[p])*width for p in names)
            extra = 0
        moments = trained*(2 if recipe.optimizer=="adamw" else int(bool(recipe.momentum)))
        recipes[key] = dict(base_weights=weights,adapter_weights=extra,gradients=trained,optimizer_state=moments,
                            weights_gradients_optimizer_bytes=weights+extra+trained+moments)
        if recipe.adapter:
            storage = reader.adapters[recipe.adapter].storage(reader.precision,types)
            recipes[key].update(dense_effective_weight_bytes=storage["dense_effective_weight_bytes"],
                                largest_dense_delta_bytes=storage["largest_dense_delta_bytes"],
                                peak_memory_verified=False)
    return dict(estimated_import_working_bytes=estimate,estimated_metadata_bytes=metadata,
                backend_reserve_bytes=backend_reserve,import_budget_mib=budget_mib,training_bytes_by_recipe=recipes)
