"""Materialize one declared LoRA adapter as an ordinary native model."""
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .adapter import attach
from .cli import digest
from .dataset import bind_model_payload, encode_tensor, load, model_roots, read_json, save, validate_saved
from .ir import Fault
from .runtime import bind, execute


@dataclass(frozen=True)
class Merge:
    adapter_name: str
    base: str
    adapter: str | None = None
    verify_inputs: str | None = None
    verify_suite: str | None = None


def parse_merge(reader):
    from .testing import string
    name = reader.name()
    reader.take("for")
    adapter = reader.name()
    if name in reader.merges or adapter not in reader.adapters:
        raise Fault("E-MERGE","Choose a unique merge name and a preceding adapter declaration.")
    reader.take("{")
    fields = {}
    while not reader.accept("}"):
        key = reader.name()
        if key not in ("base","adapter","verify_inputs","verify_suite") or key in fields:
            raise Fault("E-MERGE","Unknown or repeated merge field.",actual=key)
        fields[key] = reader.name() if key=="verify_suite" else string(reader)
        if not fields[key].strip():
            raise Fault("E-MERGE","Supply a nonempty local file path.",field=key)
    if "base" not in fields:
        raise Fault("E-MERGE","A merge requires a base path.")
    if "verify_suite" in fields:
        suite = reader.suites.get(fields["verify_suite"])
        if ("verify_inputs" in fields or suite is None or
                reader.generations[suite.generation].entry!=reader.adapters[adapter].entry):
            raise Fault("E-MERGE","Choose one preceding verification suite for the adapter's forward entry.")
    reader.merges[name] = Merge(adapter,**fields)


def materialize(reader,plan,fn,base,adapter,torch,env):
    # Bind model records alone so merging does not require invented input dimensions.
    roots = model_roots(fn)
    records = replace(fn,params={n:fn.params[n] for n in roots})
    validate_saved(base,reader,records,env,match_entry=False)
    args,_ = bind(records,base["parameters"],torch)
    effective = dict(zip(roots,attach(adapter,base,reader,records,args,torch,env),strict=True))
    from .weight_store import PackedTensor
    def portable(node):
        if isinstance(node,PackedTensor):
            from .runtime import tensor
            return encode_tensor(tensor(node,torch))
        if isinstance(node.get("shape"),list) and "data" in node:
            return node
        return {k:portable(v) for k,v in node.items()}
    parameters = portable(base["parameters"])
    for path in plan.shapes:
        *parents,leaf = path.split(".")
        src,dst = effective,parameters
        for field in parents:
            dst[field] = dict(dst[field])
            src,dst = src[field],dst[field]
        value = src[leaf]
        if not torch.isfinite(value).all().item():
            raise Fault("E-NUMERIC","Nonfinite merged weight.",target=path)
        dst[leaf] = encode_tensor(value)
    lineage = dict(operation="lora_merge", parent_digest=digest(base), parent_step=base["step"],
                   adapter_digest=digest(adapter), adapter_step=adapter["step"],
                   adapter_name=adapter["name"], contract=plan.contract())
    # A merged child inherits the base model ABI and tokenizer. Its immediate origin is this merge.
    return dict(source=reader.source_digest(), identity=base["identity"], environment=env, roots=roots,
                parameters=parameters, step=adapter["step"], lineage=lineage,
                **({"text_contract":base["text_contract"]} if "text_contract" in base else {}))


def verify_merge(inputs, reader, fn, base, adapter, merged, torch, env):
    with torch.inference_mode():
        before,_,_ = bind_model_payload(base,inputs,reader,fn,torch,env,adapter=adapter)
        after,_,_ = bind_model_payload(merged,inputs,reader,fn,torch,env)
        expected = execute(reader.functions,fn,before,torch,reader)
        actual = execute(reader.functions,fn,after,torch,reader)
        if not isinstance(actual,torch.Tensor) or not isinstance(expected,torch.Tensor):
            raise Fault("E-MERGE-PARITY","Verification requires a tensor or scalar output.")
        if not actual.numel() or actual.shape!=expected.shape:
            raise Fault("E-MERGE-PARITY","Expected equal, nonempty output shapes.",
                        actual=list(actual.shape),expected=list(expected.shape))
        mismatch = (actual!=expected) | ~torch.isfinite(actual)
        if mismatch.any().item():
            flat = mismatch.reshape(-1).to(torch.int8).argmax().item()
            index = []
            for extent in reversed(actual.shape):
                flat,axis = divmod(flat,extent)
                index.insert(0,axis)
            raise Fault("E-MERGE-PARITY","Merged output differs from the attached adapter.",
                        index=index,actual=actual[tuple(index)].item(),expected=expected[tuple(index)].item())
    return dict(entry=fn.name,inputs_digest=digest(inputs),shape=list(actual.shape),
                elements=actual.numel(),max_abs_error=0.0,exact=True)


def run_merge(opt,reader,torch,env,*,expected_adapter_digest=None):
    name = opt.case
    if name is None and len(reader.merges)==1 and not (opt.model and opt.adapter):
        name = next(iter(reader.merges))
    spec = reader.merges.get(name)
    if name is not None and spec is None:
        raise Fault("E-MERGE","Unknown merge declaration.",actual=name,expected=list(reader.merges))
    if spec is None and not (opt.model and opt.adapter):
        raise Fault("E-MERGE","Select a merge declaration or supply --model and --adapter.",expected=list(reader.merges))
    folder = opt.source.parent
    base_path = opt.model or folder/spec.base
    if not opt.adapter and not spec.adapter:
        raise Fault("E-MERGE","Supply a workflow adapter output or --adapter for this merge.")
    adapter_path = opt.adapter or folder/spec.adapter
    suite_name = spec.verify_suite if spec else None
    if suite_name and opt.verify_inputs:
        raise Fault("E-MERGE","This declaration requires its named verification suite.")
    fixture = opt.verify_inputs or (folder/spec.verify_inputs if spec and spec.verify_inputs else None)
    protected = {p.resolve() for p in (opt.source,base_path,adapter_path,fixture) if p}
    if opt.out.resolve() in protected | reader.dependencies.keys():
        raise Fault("E-ARTIFACT","Choose an output distinct from the inputs and source files.")
    base = load(base_path,"axl-model-2")
    adapter = load(adapter_path,"axl-adapter-1")
    if expected_adapter_digest is not None and digest(adapter)!=expected_adapter_digest:
        raise Fault("E-RUN-ARTIFACT","Adapter digest differs from producer output.",path=str(adapter_path))
    adapter_name = adapter.get("name")
    plan = reader.adapters.get(adapter_name) if isinstance(adapter_name,str) else None
    if plan is None or (spec and adapter_name!=spec.adapter_name):
        raise Fault("E-ADAPTER","Adapter artifact must match the declaration.",actual=adapter_name)
    fn = reader.functions[plan.entry]
    merged = materialize(reader,plan,fn,base,adapter,torch,env)
    verification = None
    if fixture or suite_name:
        # Verify the serialized candidate on the destination volume before publishing it.
        with TemporaryDirectory(dir=opt.out.parent) as directory:
            staged = Path(directory)/"model.json"
            save(staged,"axl-model-2",merged)
            reloaded = load(staged,"axl-model-2")
            if suite_name:
                from .publication import verify_suite
                verification = verify_suite(suite_name,reader,fn,base,adapter,reloaded,staged,torch,env)
            else:
                verification = verify_merge(read_json(fixture),reader,fn,base,adapter,reloaded,torch,env)
            staged.replace(opt.out)
    else:
        save(opt.out,"axl-model-2",merged)
    return dict(status="merged",case=name,model=str(opt.out),model_digest=digest(merged),
                lineage=merged["lineage"],verification=verification,environment=env)
