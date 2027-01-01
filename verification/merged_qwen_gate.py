"""Offline experiment: stream a checked selected Qwen text LoRA merge.

The fixture's independently verified source inventory and selected-factor
digest are inputs, not derived from the untrusted export manifest. This is
a qualification helper, not a public CLI or a general model converter.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from axl.adapter_export import QWEN_TEXT_LINEAR, QWEN_TEXT_NAMESPACE
from axl.cli import digest
from axl.dataset import encode_tensor
from axl.safeweights import Catalog, TYPES


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stream_selected_merge(source, factors, manifest, inventory, selected_digest,
                          output, *, tile_rows, copy_bytes):
    import torch

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    require(type(tile_rows) is int and 0 < tile_rows <= 4096
            and type(copy_bytes) is int and 0 < copy_bytes <= 8*1024*1024,
            "Invalid streaming bounds.")
    require(manifest.get("format")=="axl-selected-lora-safetensors-1"
            and manifest.get("selected_factors_digest")==selected_digest
            and manifest.get("base_inventory_digest")==digest(inventory),
            "Untrusted selected or base identity.")
    rank,alpha,scale=manifest["rank"],manifest["alpha"],manifest["scale"]
    require(type(rank) is int and rank>0 and math.isfinite(alpha)
            and scale==alpha/rank and math.isfinite(scale),"Incompatible scale.")
    with factors.open("rb") as stream:
        require(hashlib.file_digest(stream,"sha256").hexdigest()==manifest["sha256"],
                "Factor file content differs.")
    base,delta=Catalog(source,False),Catalog(factors,False)
    prefix=QWEN_TEXT_NAMESPACE
    embedding=prefix+"embed_tokens.weight"
    require(set(base.entries)==set(inventory) and embedding in base.entries
            and all(key.startswith(prefix) for key in base.entries),
            "Expected exactly the independent text source inventory with one physical embedding.")
    for key,(_,_,desc) in base.entries.items():
        saved=inventory[key]
        require(desc["shape"]==saved["shape"] and desc["dtype"]==saved["dtype"]
                and desc["dtype"] in ("F32","BF16"),"Source shape/dtype differs.")
    target_rows,recovered,used={}, {}, set()
    for path,entry in manifest["targets"].items():
        key=entry["base_weight"]
        require(key in base.entries and key not in target_rows
                and key.startswith(prefix) and key.endswith(".weight")
                and QWEN_TEXT_LINEAR.fullmatch(key[len(prefix):-len(".weight")])
                and entry["transform"]=="transpose"
                and entry["base_shape"]==inventory[key]["shape"]
                and entry["base_weight_sha256"]==inventory[key]["sha256"],
                "Unexpected selected source tensor.")
        out_dim,in_dim=entry["base_shape"]
        fs={}
        for factor,shape in (("A",[rank,in_dim]),("B",[out_dim,rank])):
            meta=entry[factor]
            name=meta["key"]
            require(name==key.removesuffix(".weight")+".lora_"+factor+".weight"
                    and name in delta.entries and name not in used,"Unexpected factor key.")
            val,info=delta.load(name,torch)
            require(info["shape"]==meta["shape"]==shape and info["dtype"]=="F32"
                    and meta["sha256"]==info["sha256"] and val.isfinite().all().item(),
                    "Factor shape, dtype or content differs.")
            recovered[path+"."+factor]=encode_tensor(val.T.contiguous())
            fs[factor]=val
            used.add(name)
        target_rows[key]=fs
    require(target_rows and set(delta.entries)==used and digest(recovered)==selected_digest,
            "Selected factors differ from independently verified identity.")
    del recovered

    offset,header=0,{"__metadata__":{"format":"pt"}}
    names={}
    for key,(_,_,desc) in sorted(base.entries.items()):
        name="model."+key.removeprefix(prefix)
        require(name not in header and name!="lm_head.weight","Duplicate text tensor.")
        dtype="F32" if key in target_rows else desc["dtype"]
        length=math.prod(desc["shape"])*TYPES[dtype][1]
        header[name]=dict(dtype=dtype,shape=desc["shape"],data_offsets=[offset,offset+length])
        names[key]=name
        offset+=length
    require("model.embed_tokens.weight" in header and "lm_head.weight" not in header,
            "Output must have exactly one physical tied embedding.")
    raw_header=json.dumps(header,separators=(",",":")).encode()
    raw_header+=b" "*(-len(raw_header)%8)
    metrics=dict(tensor_count=len(names),adapted_tensors=len(target_rows),
                 untouched_tensors=len(names)-len(target_rows),adapted_tiles=0,
                 max_adapted_rows=0,max_copy_bytes=0,max_adapted_input_bytes=0,
                 max_adapted_fp32_elements=0,payload_bytes=offset)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged=Path(tmp)/"merged.safetensors"
        with staged.open("wb") as dest,torch.no_grad():
            dest.write(struct.pack("<Q",len(raw_header)))
            dest.write(raw_header)
            for key in sorted(names):
                shard,start,desc=base.entries[key]
                first,last=desc["data_offsets"]
                checksum=hashlib.sha256()
                with base.files[shard].open("rb") as src:
                    src.seek(start+first)
                    if key not in target_rows:
                        remaining=last-first
                        while remaining:
                            block=src.read(min(copy_bytes,remaining))
                            require(block,"Source truncated during copy.")
                            checksum.update(block)
                            dest.write(block)
                            metrics["max_copy_bytes"]=max(metrics["max_copy_bytes"],len(block))
                            remaining-=len(block)
                    else:
                        fs=target_rows[key]
                        rows,cols=desc["shape"]
                        row_bytes=cols*TYPES[desc["dtype"]][1]
                        dtype=getattr(torch,TYPES[desc["dtype"]][0])
                        for i in range(0,rows,tile_rows):
                            n=min(rows-i,tile_rows)
                            block=bytearray(src.read(n*row_bytes))
                            require(len(block)==n*row_bytes,"Source truncated during merge.")
                            checksum.update(block)
                            value=torch.frombuffer(block,dtype=dtype).reshape(n,cols).float()
                            # One FP32 output tile. In-place GEMM keeps the
                            # complete base and dense delta out of workspace.
                            value.addmm_(fs["B"][i:i+n],fs["A"],alpha=scale)
                            require(value.isfinite().all().item(),"Nonfinite merged weight.")
                            dest.write(memoryview(value.contiguous().numpy()).cast("B"))
                            metrics["adapted_tiles"]+=1
                            metrics["max_adapted_rows"]=max(metrics["max_adapted_rows"],n)
                            metrics["max_adapted_input_bytes"]=max(metrics["max_adapted_input_bytes"],len(block))
                            metrics["max_adapted_fp32_elements"]=max(metrics["max_adapted_fp32_elements"],value.numel())
                            del value,block
                require(checksum.hexdigest()==inventory[key]["sha256"],
                        "Source bytes differ from verified inventory.")
        checked=Catalog(staged,False)
        require(set(checked.entries)==set(names.values()),"Merged file key mismatch.")
        for key,(_,_,desc) in checked.entries.items():
            require(desc==header[key],"Merged file descriptor mismatch.")
        # Hard-link publication fails rather than overwriting an existing file.
        # This is a same-filesystem private experiment, not a cross-volume API.
        os.link(staged,output)
    return metrics
