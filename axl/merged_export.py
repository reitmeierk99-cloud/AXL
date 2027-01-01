"""Scoped, checkpoint-selected Qwen text merge from checked packed bytes."""
import ctypes
import hashlib
import json
import math
import re
import struct

from .adapter_export import QWEN_TEXT_NAMESPACE, QWEN_TEXT_LINEAR, require
from .safeweights import Catalog, TYPES
from .weight_store import PackedTensor

# Limit per-output FP32 tile independently of a caller's row count.
MAX_TILE_BYTES = 8 * 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024 * 1024
OTHER_QWEN_TEXT = re.compile(
    r"layers\.(?:0|[1-9][0-9]*)\.(?:"
    r"(?:input_layernorm|post_attention_layernorm)\.weight|"
    r"linear_attn\.(?:conv1d\.weight|A_log|dt_bias|norm\.weight)|"
    r"self_attn\.(?:q_norm|k_norm)\.weight)"
)


def package(stage, manifest, plan, selected, mapping, torch, *, reader, map_path):
    """Keep per-tile workspace bounded; selection verification is separate."""
    base = selected.base
    inventory = base["origin"]["inventory"]
    prefix = QWEN_TEXT_NAMESPACE
    embedding = prefix + "embed_tokens.weight"
    bindings = {b.source:b for b in mapping.bindings}
    require(mapping.namespace == prefix and not mapping.ties
            and set(bindings) == set(inventory) and embedding in bindings
            and bindings[embedding].target == selected.plan.native.head
            and bindings[embedding].transform == "identity"
            and prefix+"norm.weight" in bindings,
            "Expected the complete checked text inventory with one physical tied embedding.")
    targets = {entry["base_weight"]:path for path,entry in manifest["targets"].items()}
    require(len(targets) == len(manifest["targets"]) and embedding not in targets,
            "Selected text merge cannot adapt tied weights.")
    leaves, names, header, offset = {}, {}, {"__metadata__":{"format":"pt"}}, 0
    for key,binding in sorted(bindings.items()):
        require(key.startswith(prefix),"Unexpected non-text source tensor.")
        local = key.removeprefix(prefix)
        require(local in ("embed_tokens.weight","norm.weight")
                or (local.endswith(".weight") and QWEN_TEXT_LINEAR.fullmatch(local[:-7]))
                or OTHER_QWEN_TEXT.fullmatch(local),"Unknown Qwen text source tensor.",key=key)
        node = base["parameters"]
        for part in binding.target.split("."):
            node = node[part]
        info = inventory[key]
        transpose = binding.transform == "transpose"
        shape = node["shape"][::-1] if transpose else node["shape"]
        require(isinstance(node,PackedTensor) and node["transpose"] is transpose
                and shape == info["shape"] and node["dtype"] == info["dtype"]
                and node["sha256"] == info["sha256"] and node["dtype"] in ("BF16","F32"),
                "Packed source descriptor differs from verified inventory.",key=key)
        name = "model."+local
        require(name not in header,"Duplicate text tensor.",key=key)
        if key in targets:
            require(transpose and local.endswith(".weight")
                    and plan["targets"][targets[key]] == name[:-7]
                    and 0 < shape[1]*4 <= MAX_TILE_BYTES,
                    "Unsupported adapted projection or output row size.",key=key)
        dtype = "F32" if key in targets else info["dtype"]
        length = math.prod(shape)*TYPES[dtype][1]
        header[name] = dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+length])
        leaves[key],names[key] = node,name
        offset += length
    require(set(targets) <= set(leaves),"Selected text projection missing.")
    raw_header = json.dumps(header,separators=(",",":")).encode()
    raw_header += b" "*(-len(raw_header)%8)
    require(len(raw_header) <= MAX_HEADER_BYTES,"Merged text header exceeds the supported bound.")
    peer = stage/"merged"
    peer.mkdir()
    local_assets = None
    if "local_text_assets" in plan:
        from .local_text_assets import prepare
        local_assets = prepare(peer, plan["local_text_assets"], reader, map_path, inventory)
    weights = peer/"model.safetensors"
    copy_bytes, tile_rows = plan["copy_bytes"], plan["tile_rows"]
    report = dict(format=plan["format"],directory="merged",weights=weights.name,
        tensor_count=len(leaves),adapted_tensors=len(targets),untouched_tensors=len(leaves)-len(targets),
        source_shards=len({v["shard"] for v in inventory.values()}),payload_bytes=offset,
        adapted_tiles=0,max_adapted_rows=0,max_copy_bytes=0,max_adapted_input_bytes=0,
        max_adapted_fp32_elements=0,base_inventory_digest=manifest["base_inventory_digest"],
        source_digest=manifest["source_digest"],base_content_sha256=manifest["base_content_sha256"],
        selected_factors_digest=manifest["selected_factors_digest"],checkpoint_digest=manifest["checkpoint_digest"],
        selected_step=manifest["selected_step"],training_step=manifest["training_step"],
        rank=manifest["rank"],alpha=manifest["alpha"],scale=manifest["scale"],
        targets=plan["targets"],tile_rows=tile_rows,copy_bytes=copy_bytes,
        external_runtime_verified=False,device_fit_verified=False,peak_memory_verified=False)
    if local_assets is not None:
        report["local_text_assets"] = local_assets
    output_hashes = {}
    with weights.open("xb") as dest, torch.no_grad():
        dest.write(struct.pack("<Q",len(raw_header)))
        dest.write(raw_header)
        for key,node in leaves.items():
            src = node.backing.file
            src.seek(node["offset"])
            original,emitted = hashlib.sha256(),hashlib.sha256()
            info = inventory[key]
            shape,dtype = info["shape"],info["dtype"]
            if key not in targets:
                remaining = math.prod(shape)*TYPES[dtype][1]
                while remaining:
                    block = src.read(min(copy_bytes,remaining))
                    require(bool(block),"Packed source truncated during copy.",key=key)
                    original.update(block)
                    emitted.update(block)
                    dest.write(block)
                    report["max_copy_bytes"] = max(report["max_copy_bytes"],len(block))
                    remaining -= len(block)
            else:
                path = targets[key]
                a = selected.factors[path+".A"].detach().T.contiguous()
                b = selected.factors[path+".B"].detach().T.contiguous()
                rows,cols = shape
                row_bytes = cols*TYPES[dtype][1]
                limit = min(tile_rows,MAX_TILE_BYTES//(cols*4))
                for start in range(0,rows,limit):
                    n = min(rows-start,limit)
                    block = bytearray(src.read(n*row_bytes))
                    require(len(block)==n*row_bytes,"Packed source truncated during merge.",key=key)
                    original.update(block)
                    value = torch.frombuffer(block,dtype=getattr(torch,TYPES[dtype][0])).reshape(n,cols).float()
                    value.addmm_(b[start:start+n],a,alpha=manifest["scale"])
                    require(value.isfinite().all().item(),"Nonfinite merged text weight.",key=key)
                    raw = ctypes.string_at(value.data_ptr(),value.numel()*4)
                    emitted.update(raw)
                    dest.write(raw)
                    report["adapted_tiles"] += 1
                    report["max_adapted_rows"] = max(report["max_adapted_rows"],n)
                    report["max_adapted_input_bytes"] = max(report["max_adapted_input_bytes"],len(block))
                    report["max_adapted_fp32_elements"] = max(report["max_adapted_fp32_elements"],value.numel())
                    del block,value,raw
                del a,b
            require(original.hexdigest()==info["sha256"],"Packed source bytes changed during merge.",key=key)
            output_hashes[names[key]] = emitted.hexdigest()
    # Verify the staged file without materializing full tensors.
    catalog = Catalog(weights,False,metadata_left=MAX_HEADER_BYTES+8)
    require(set(catalog.entries)==set(names.values()),"Merged file tensor set differs.")
    with weights.open("rb") as stream:
        for name,(_,start,desc) in catalog.entries.items():
            require(desc==header[name],"Merged file descriptor differs.",key=name)
            first,last = desc["data_offsets"]
            stream.seek(start+first)
            remaining = last-first
            checksum = hashlib.sha256()
            while remaining:
                chunk = stream.read(min(copy_bytes,remaining))
                require(bool(chunk),"Merged file truncated during readback.",key=name)
                checksum.update(chunk)
                remaining -= len(chunk)
            require(checksum.hexdigest()==output_hashes[name],"Merged file payload differs.",key=name)
        stream.seek(0)
        report["sha256"] = hashlib.file_digest(stream,"sha256").hexdigest()
    (stage/"merged-manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return report
