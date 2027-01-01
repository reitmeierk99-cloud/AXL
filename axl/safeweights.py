"""Local Safetensors index, exact range validation and CPU tensor interchange."""
import hashlib
import ctypes
import json
import math
from pathlib import Path,PureWindowsPath
import struct
import sys
from tempfile import TemporaryDirectory

from .assets import unique
from .cli import digest
from .ir import Fault


TYPES = {"F64":("float64",8),"F32":("float32",4),"F16":("float16",2),"BF16":("bfloat16",2)}


def check(ok,message,**details):
    if not ok:
        raise Fault("E-SAFETENSORS",message,**details)


def object_json(raw):
    try:
        obj = json.loads(raw.decode("utf-8"),object_pairs_hook=unique)
    except (ValueError,UnicodeError) as exc:
        raise Fault("E-SAFETENSORS","Invalid or duplicate-key JSON.") from exc
    check(isinstance(obj,dict),"Expected a JSON object.")
    return obj


def check_metadata_size(length,available):
    if available is not None and length>available:
        raise Fault("E-MEMORY-BUDGET","Serialized checkpoint metadata exceeds the import workspace allowance.",
                    metadata_bytes=length,remaining_metadata_bytes=available)


def header(path,metadata_left=None):
    with path.open("rb") as f:
        prefix = f.read(8)
        check(len(prefix)==8,"Missing Safetensors header length.")
        length, = struct.unpack("<Q",prefix)
        size = path.stat().st_size
        check(2<=length<=min(100_000_000,size-8),"Invalid Safetensors header length.")
        check_metadata_size(length+8,metadata_left)
        raw = f.read(length)
        check(raw.startswith(b"{"),"Header must start with an object.")
        entries = object_json(raw)
        metadata = entries.pop("__metadata__",{})
        check(isinstance(metadata,dict) and all(isinstance(v,str) for v in metadata.values()),"Invalid metadata.")
        spans = []
        for name,row in entries.items():
            check(isinstance(row,dict) and row.keys()=={"shape","dtype","data_offsets"},"Invalid tensor descriptor.",key=name)
            shape,dtype,offsets = row["shape"],row["dtype"],row["data_offsets"]
            check(isinstance(dtype,str) and dtype in TYPES,"Unsupported tensor dtype.",key=name,dtype=dtype)
            check(isinstance(shape,list) and all(type(x) is int and x>=0 for x in shape),"Invalid shape.",key=name)
            check(isinstance(offsets,list) and len(offsets)==2 and all(type(i) is int and i>=0 for i in offsets),
                  "Invalid byte offsets.",key=name)
            first,last = offsets
            check(last-first==math.prod(shape)*TYPES[dtype][1],"Shape and byte range differ.",key=name)
            spans.append((first,last))
        cursor = 0
        for first,last in sorted(spans):
            check(first==cursor,"Tensor byte ranges overlap or leave a gap.")
            cursor = last
        check(cursor==size-length-8,"Payload length differs from the header.")
    return entries,8+length


class Catalog:
    def __init__(self,path,indexed,metadata_left=None):
        self.files,self.entries = {},{}
        root = path.parent.resolve()
        mapping = None
        if indexed:
            size = path.stat().st_size
            check_metadata_size(size,metadata_left)
            with path.open("rb") as f:
                raw = f.read(size+1)
            check(len(raw)==size,"Index size changed during import.")
            obj = object_json(raw)
            del raw
            if metadata_left is not None:
                metadata_left -= size
            mapping = obj.get("weight_map")
            check(isinstance(mapping,dict) and mapping and all(isinstance(v,str) for v in mapping.values()),
                  "Index requires a nonempty weight_map.")
            names = sorted(set(mapping.values()))
        else:
            names = [path.name]
        for name in names:
            check(PureWindowsPath(name).name==name and "/" not in name and ":" not in name and name.endswith(".safetensors"),
                  "Use a local shard filename.",shard=name)
            shard = (root/name).resolve()
            check(shard.parent==root,"Shard resolves outside the index directory.")
            entries,base = header(shard,metadata_left)
            if metadata_left is not None:
                metadata_left -= base
            self.files[name] = shard
            for key,desc in entries.items():
                check(key not in self.entries and (mapping is None or mapping.get(key)==name),
                      "Duplicate, unindexed or misassigned tensor.",key=key,shard=name)
                self.entries[key] = (name,base,desc)
        check(mapping is None or self.entries.keys()==mapping.keys(),"Index lists missing tensors.")

    def raw(self,key):
        name,base,row = self.entries[key]
        start,end = row["data_offsets"]
        with self.files[name].open("rb") as f:
            f.seek(base+start)
            raw = f.read(end-start)
        check(len(raw)==end-start,"Shard changed during import.",key=key)
        return raw

    def load(self,key,torch):
        shard,_,row = self.entries[key]
        raw = self.raw(key)
        check(sys.byteorder=="little","This reader requires a little-endian machine.")
        dtype = getattr(torch,TYPES[row["dtype"]][0])
        value = torch.frombuffer(bytearray(raw),dtype=dtype) if raw else torch.empty(0,dtype=dtype,device="cpu")
        info = dict(shard=shard,dtype=row["dtype"],shape=row["shape"],sha256=hashlib.sha256(raw).hexdigest())
        return value.reshape(row["shape"]),info


def write_shard(path,rows,*,metadata=None):
    header = {}
    if metadata is not None:
        check(isinstance(metadata,dict) and all(isinstance(k,str) and isinstance(v,str) for k,v in metadata.items()),
              "Invalid Safetensors metadata.")
        check("__metadata__" not in rows,"Reserved Safetensors tensor key.")
        header["__metadata__"] = metadata
    offset = 0
    from .weight_store import PackedTensor,DEFAULT_BUFFER
    for key,(shape,dtype,raw) in rows.items():
        length = math.prod(shape)*TYPES[dtype][1]
        header[key] = dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+length])
        offset += length
    data = json.dumps(header,separators=(",",":")).encode()
    data += b" "*(-len(data)%8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q",len(data)))
        f.write(data)
        for shape,dtype,raw in rows.values():
            if not isinstance(raw,PackedTensor):
                f.write(raw)
                continue
            src = raw.backing.file
            src.seek(raw["offset"])
            remaining = math.prod(shape)*TYPES[dtype][1]
            while remaining:
                block = src.read(min(remaining,DEFAULT_BUFFER))
                check(bool(block),"Native store changed during export.")
                f.write(block)
                remaining -= len(block)


def export_weights(opt,reader,torch,env):
    from .dataset import load,validate_saved
    from .runtime import tensor
    from .weight_import import choose
    _,plan = choose(reader,opt.case)
    model = load(opt.model,"axl-model-2")
    validate_saved(model,reader,reader.functions[plan.entry],env,text_spec=reader.text_specs.get(plan.text),require_text=bool(plan.text))
    if opt.out.exists():
        raise Fault("E-ARTIFACT","Choose a new output directory for the exported weights.")
    groups,inventory,index = {},{},{}
    origin = model.get("origin",{}).get("inventory",{})
    keys = {b.target:b for b in plan.bindings}
    for name,target in [(b.source,b.target) for b in plan.bindings]+list(plan.ties):
        b = keys[target]
        node = model["parameters"]
        for part in target.split("."):
            node = node[part]
        from .weight_store import PackedTensor
        dtype = origin.get(name,{}).get("dtype","F64")
        check(dtype in TYPES,"Unsupported export dtype.")
        if isinstance(node,PackedTensor) and node["dtype"]==dtype and node["transpose"]==(b.transform=="transpose"):
            raw = node
            checksum = node["sha256"]
        else:
            v = tensor(node,torch)
            v = v.T if b.transform=="transpose" else v
            v = v.to(getattr(torch,TYPES[dtype][0])).contiguous().reshape(-1)
            check(v.isfinite().all().item(),"Conversion exceeds export dtype.",key=name)
            raw = ctypes.string_at(v.data_ptr(),v.numel()*v.element_size()) if v.numel() else b""
            checksum = hashlib.sha256(raw).hexdigest()
        shape = list(reversed(node["shape"])) if b.transform=="transpose" else node["shape"]
        shard = origin.get(name,{}).get("shard","weights.safetensors")
        check(isinstance(shard,str) and PureWindowsPath(shard).name==shard and ":" not in shard and
              shard.endswith(".safetensors"),"Invalid saved shard name.")
        groups.setdefault(shard,{})[name] = (shape,dtype,raw)
        inventory[name] = checksum
        index[name] = shard
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=opt.out.parent) as tmp:
        folder = Path(tmp)/"weights"
        folder.mkdir()
        for name,rows in groups.items():
            write_shard(folder/name,rows)
        (folder/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index),sort_keys=True),encoding="utf-8")
        folder.rename(opt.out)
    return dict(out=str(opt.out),tensors=len(index),shards=len(groups),tensor_digest=digest(inventory))
