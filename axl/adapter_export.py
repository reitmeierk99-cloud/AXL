"""Export only checkpoint-selected factors in explicitly mapped linear layout."""
from dataclasses import asdict
import ctypes
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .cli import digest
from .ir import Fault
from .safeweights import Catalog, write_shard
from .selected_holdout import verify_selection
from .weight_store import bound_base_key


def require(condition,message,**details):
    if not condition:
        raise Fault("E-ADAPTER-EXPORT",message,**details)


def export_selected(opt,reader,program,torch,env):
    if opt.out.exists() or opt.out.is_symlink():
        raise Fault("E-ARTIFACT","Choose a new output directory for the selected adapter.")
    require(sys.byteorder=="little" and reader.precision=="f32" and opt.mixed_storage is not None,
            "Export requires the exact mixed-storage CPU f32 policy.")
    selected=verify_selection(opt,reader,program,torch,env,require_test=False)
    adapter,base=selected.adapter,selected.base
    origin=base.get("origin",{})
    name=origin.get("declaration")
    mapping=reader.weight_imports.get(name) if isinstance(name,str) else None
    require(mapping is not None and mapping.entry==adapter.entry
            and origin.get("entry")==adapter.entry and origin.get("format")==mapping.format
            and origin.get("mapping")==[asdict(b) for b in mapping.bindings]
            and origin.get("ties")==dict(mapping.ties)
            and origin.get("inventory_digest")==digest(origin.get("inventory")),
            "Packed base provenance does not match the declared external mapping.")
    by_path={b.target:b for b in mapping.bindings}
    tied={target for _,target in mapping.ties}
    rows,targets={},{}
    for path,(inputs,outputs) in adapter.shapes.items():
        binding=by_path.get(path)
        require(binding is not None and binding.transform=="transpose" and path not in tied
                and binding.source.endswith(".weight") and len(binding.source)>len(".weight"),
                "Only untied transposed linear weight mappings can use this factor layout.",target=path)
        external=binding.source.removesuffix(".weight")
        inventory=origin["inventory"].get(binding.source,{})
        node=base["parameters"]
        for part in path.split("."):
            node=node[part]
        require(inventory.get("shape")==[outputs,inputs] and node["transpose"] is True
                and node["shape"]==[inputs,outputs] and inventory.get("dtype")==node["dtype"]
                and inventory.get("sha256")==node["sha256"],
                "Mapped external weight differs from packed leaf metadata.",target=path)
        targets[path]=dict(base_weight=binding.source,transform="transpose",base_shape=[outputs,inputs],
                           base_weight_sha256=node["sha256"])
        for factor in ("A","B"):
            key=external+".lora_"+factor+".weight"
            value=selected.factors[path+"."+factor]
            require(key not in rows and value.dtype==torch.float32 and str(value.device)=="cpu",
                    "Unexpected factor layout or duplicate external key.",target=path)
            stored=value.detach().T.contiguous()
            raw=ctypes.string_at(stored.data_ptr(),stored.numel()*stored.element_size())
            rows[key]=(list(stored.shape),"F32",raw)
            targets[path][factor]=dict(key=key,shape=list(stored.shape),sha256=hashlib.sha256(raw).hexdigest())
    require(len(rows)==2*len(adapter.shapes),"Incomplete external factor mapping.")
    manifest=dict(format="axl-selected-lora-safetensors-1",layout="external-linear-out-in",
        weights="adapter.safetensors",recipe=selected.name,adapter=selected.recipe.adapter,
        rank=adapter.rank,alpha=adapter.alpha,scale=adapter.alpha/adapter.rank,
        targets=targets,source_digest=reader.source_digest(),base_digest=selected.base_digest,
        base_content_sha256=selected.actual_base,base_inventory_digest=origin["inventory_digest"],
        checkpoint_digest=digest(selected.state),adapter_digest=digest(selected.saved),
        selected_factors_digest=digest(selected.choice.weights),selected_step=selected.choice.best["step"],
        training_step=selected.step,training_digest=selected.td,validation_digest=selected.vd,
        loss_execution=selected.plan.signature,environment=env)
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=opt.out.parent) as tmp:
        stage=Path(tmp)/"adapter"
        stage.mkdir()
        weights=stage/"adapter.safetensors"
        write_shard(weights,rows)
        loaded=Catalog(weights,False)
        require(set(loaded.entries)==set(rows),"Reloaded factor keys differ.")
        for key,(shape,dtype,raw) in rows.items():
            _,_,desc=loaded.entries[key]
            require(desc["shape"]==shape and desc["dtype"]==dtype and loaded.raw(key)==raw,
                    "Reloaded factor bytes differ.",key=key)
        with weights.open("rb") as f:
            manifest["sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
        (stage/"adapter-manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        selected.plan.check_frozen(selected.roots,torch)
        require(bound_base_key(base,selected.roots,torch,logical_dtype=torch.float32)==selected.actual_base,
                "Frozen base content changed during export.")
        if opt.out.exists() or opt.out.is_symlink():
            raise Fault("E-ARTIFACT","Choose a new output directory for the selected adapter.")
        stage.rename(opt.out)
    return dict(status="exported",out=str(opt.out),format=manifest["format"],
        tensors=len(rows),factor_payload_bytes=sum(len(row[2]) for row in rows.values()),
        sha256=manifest["sha256"],base_content_sha256=selected.actual_base,
        selected_factors_digest=manifest["selected_factors_digest"],selected_step=manifest["selected_step"],
        training_step=selected.step,checkpoint_digest=manifest["checkpoint_digest"],
        base_inventory_digest=manifest["base_inventory_digest"],frozen_unchanged=True,
        external_runtime_verified=False,device_fit_verified=False)
