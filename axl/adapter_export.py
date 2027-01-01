"""Export only checkpoint-selected factors in explicitly mapped linear layout."""
from dataclasses import asdict
import ctypes
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from .assets import unique
from .cli import digest
from .ir import Fault
from .safeweights import Catalog, write_shard
from .selected_holdout import verify_selection
from .weight_store import bound_base_key


def require(condition,message,**details):
    if not condition:
        raise Fault("E-ADAPTER-EXPORT",message,**details)


PEFT_QWEN_TEXT_FORMAT = "axl-peft-qwen-text-1"
QWEN_TEXT_NAMESPACE = "model.language_model."
# Scope to known ordinary linear modules of the Qwen3.5 text architecture.
# This is not a shape-based mapping for arbitrary peer architectures.
QWEN_TEXT_LINEAR = re.compile(
    r"layers\.(?:0|[1-9][0-9]*)\.(?:"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))"
)


def qwen_text_targets(path, manifest, namespace, *, merged=False):
    """Accept an explicit, inventory-pinned exact map, never a caller regex."""
    require(namespace == QWEN_TEXT_NAMESPACE, "Package requires the Qwen text source namespace.")
    try:
        with path.open("rb") as stream:
            raw = stream.read(1_000_001)
        require(len(raw) <= 1_000_000, "Package mapping exceeds the metadata limit.")
        supplied = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, UnicodeError, OSError) as exc:
        raise Fault("E-ADAPTER-EXPORT", "Cannot read the explicit package mapping JSON.") from exc
    fields = {"format","base_inventory_digest","targets"} | ({"tile_rows","copy_bytes"} if merged else set())
    require(isinstance(supplied, dict)
            and (set(supplied) == fields or
                 (merged and set(supplied) == fields | {"local_text_assets"}))
            and supplied["format"] == ("axl-merged-qwen-text-1" if merged else PEFT_QWEN_TEXT_FORMAT)
            and supplied["base_inventory_digest"] == manifest["base_inventory_digest"],
            "Package mapping format or base inventory differs.")
    targets = supplied["targets"]
    require(isinstance(targets, dict) and set(targets) == set(manifest["targets"])
            and targets and all(isinstance(v,str) for v in targets.values()),
            "Package target mapping must list each selected target exactly once.")
    for path, name in targets.items():
        source = manifest["targets"][path]["base_weight"]
        require(source.startswith(QWEN_TEXT_NAMESPACE) and source.endswith(".weight"),
                "Package target has an incompatible source tensor.", target=path)
        module = source[len(QWEN_TEXT_NAMESPACE):-len(".weight")]
        require(QWEN_TEXT_LINEAR.fullmatch(module) is not None and name == "model." + module,
                "Package target does not match the exact Qwen text linear source.", target=path)
    require(len(set(targets.values())) == len(targets), "Package target map is not bijective.")
    if merged:
        require(type(supplied["tile_rows"]) is int and 0 < supplied["tile_rows"] <= 4096
                and type(supplied["copy_bytes"]) is int and 0 < supplied["copy_bytes"] <= 8*1024*1024,
                "Invalid streaming bounds.")
        return supplied
    return targets


def readback_rows(weights, rows):
    loaded=Catalog(weights,False)
    require(set(loaded.entries)==set(rows),"Reloaded factor keys differ.")
    for key,(shape,dtype,raw) in rows.items():
        _,_,desc=loaded.entries[key]
        require(desc["shape"]==shape and desc["dtype"]==dtype and loaded.raw(key)==raw,
                "Reloaded factor bytes differ.",key=key)
    with weights.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def package_qwen_text(stage, manifest, rows, targets):
    """Write optional PEFT-native layout within the same atomic export."""
    peer = stage / "peft"
    peer.mkdir()
    # PEFT 0.18.1 treats target lists as exact OR suffix matches. Generate
    # an exact-pattern string from verified names; never trust input regex.
    exact = "(?:" + "|".join(re.escape(name) for name in sorted(targets.values())) + ")"
    config = dict(peft_type="LORA",task_type="CAUSAL_LM",inference_mode=True,
                  base_model_name_or_path=None,revision=None,r=manifest["rank"],
                  lora_alpha=manifest["alpha"],lora_dropout=0.0,bias="none",
                  fan_in_fan_out=False,use_rslora=False,use_dora=False,target_modules=exact)
    packed = {}
    for path,name in sorted(targets.items()):
        for factor in ("A","B"):
            key = "base_model.model."+name+".lora_"+factor+".weight"
            require(key not in packed,"Duplicate PEFT factor key.",key=key)
            packed[key] = rows[manifest["targets"][path][factor]["key"]]
    require(len(packed) == len(rows), "PEFT factors differ from the selected export.")
    weights = peer / "adapter_model.safetensors"
    write_shard(weights,packed,metadata={"format":"pt"})
    config_path = peer / "adapter_config.json"
    config_path.write_text(json.dumps(config,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    require(json.loads(config_path.read_text(encoding="utf-8"))==config,
            "Reloaded PEFT configuration differs.")
    with config_path.open("rb") as f:
        config_hash = hashlib.file_digest(f,"sha256").hexdigest()
    report=dict(format=PEFT_QWEN_TEXT_FORMAT,directory="peft",
                reference_versions={"transformers":"5.3.0","peft":"0.18.1"},
                scope="Qwen3.5 text-only exact linear mappings; compatible base required",
                files={"adapter_config.json":config_hash,
                       "adapter_model.safetensors":readback_rows(weights,packed)},
                original_factor_file_sha256=manifest["sha256"],targets=targets,
                source_digest=manifest["source_digest"],
                base_content_sha256=manifest["base_content_sha256"],
                base_inventory_digest=manifest["base_inventory_digest"],
                selected_factors_digest=manifest["selected_factors_digest"],
                checkpoint_digest=manifest["checkpoint_digest"],
                selected_step=manifest["selected_step"],training_step=manifest["training_step"],
                rank=manifest["rank"],alpha=manifest["alpha"],scale=manifest["scale"],
                external_runtime_verified=False,device_fit_verified=False)
    (stage/"peft-manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return report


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
    peft_path = getattr(opt,"peft_qwen_text",None)
    peft_targets = qwen_text_targets(peft_path,manifest,mapping.namespace) if peft_path is not None else None
    merged_path = getattr(opt,"merged_qwen_text",None)
    merged_plan = qwen_text_targets(merged_path,manifest,mapping.namespace,merged=True) if merged_path is not None else None
    peft_report = merged_report = None
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=opt.out.parent) as tmp:
        stage=Path(tmp)/"adapter"
        stage.mkdir()
        weights=stage/"adapter.safetensors"
        write_shard(weights,rows)
        manifest["sha256"]=readback_rows(weights,rows)
        (stage/"adapter-manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        if peft_targets is not None:
            peft_report = package_qwen_text(stage,manifest,rows,peft_targets)
        if merged_plan is not None:
            from .merged_export import package
            merged_report = package(stage,manifest,merged_plan,selected,mapping,torch,
                                    reader=reader,map_path=merged_path)
        selected.plan.check_frozen(selected.roots,torch)
        require(bound_base_key(base,selected.roots,torch,logical_dtype=torch.float32)==selected.actual_base,
                "Frozen base content changed during export.")
        if opt.out.exists() or opt.out.is_symlink():
            raise Fault("E-ARTIFACT","Choose a new output directory for the selected adapter.")
        stage.rename(opt.out)
    report = dict(status="exported",out=str(opt.out),format=manifest["format"],
        tensors=len(rows),factor_payload_bytes=sum(len(row[2]) for row in rows.values()),
        sha256=manifest["sha256"],base_content_sha256=selected.actual_base,
        selected_factors_digest=manifest["selected_factors_digest"],selected_step=manifest["selected_step"],
        training_step=selected.step,checkpoint_digest=manifest["checkpoint_digest"],
        base_inventory_digest=manifest["base_inventory_digest"],frozen_unchanged=True,
        external_runtime_verified=False,device_fit_verified=False)
    if peft_report is not None:
        report["peft_package"]=peft_report
    if merged_report is not None:
        report["merged_package"]=merged_report
    return report
