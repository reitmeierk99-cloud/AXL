"""A portable inference artifact with a closed set of AXL source modules."""
import os
import base64
from pathlib import Path, PurePosixPath, PureWindowsPath

from .cli import digest
from .compiler import Reader
from .dataset import load, save
from .generation import prepare
from .ir import Fault


def publish(path,reader,target,artifact,check):
    weights = artifact.read()
    if artifact.digest!=check["model_digest"]:
        raise Fault("E-BUNDLE","Evaluated and released model digests differ.")
    entry = Path(reader.filename).resolve()
    modules = {entry:reader,**reader.dependencies}
    root = Path(os.path.commonpath([p.parent for p in (*modules,*reader.assets)]))
    sources = {p.relative_to(root).as_posix():module.source for p,module in modules.items()}
    bundle = dict(entry=entry.relative_to(root).as_posix(),sources=sources,source_digest=reader.source_digest(),
                  inference={"generation":target} if target in reader.generations else {"forward":target},
                  weights=weights,validation=check)
    if reader.assets:
        bundle["assets"] = {p.relative_to(root).as_posix():base64.b64encode(raw).decode("ascii") for p,raw in reader.assets.items()}
    save(path,"axl-inference-1",bundle)
    return dict(kind="bundle",path=str(path),digest=digest(bundle))


def infer(path,prompt,inputs,torch,env):
    bundle = load(path,"axl-inference-1")
    sources = bundle.get("sources")
    entry = bundle.get("entry")
    if not isinstance(sources,dict) or not isinstance(entry,str) or entry not in sources:
        raise Fault("E-BUNDLE","Missing bundle entry or AXL source table.")
    # Paths name modules only. The compiler resolves imports from this table.
    root = path.resolve().parent
    sealed = {}
    for name,source in sources.items():
        rel = PurePosixPath(name)
        if (not isinstance(source,str) or rel.suffix!=".axl" or rel.as_posix()!=name or
                rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name or PureWindowsPath(name).anchor):
            raise Fault("E-BUNDLE","Invalid embedded source or module name.",actual=name)
        key = (root/rel).resolve()
        if key in sealed or not key.is_relative_to(root):
            raise Fault("E-BUNDLE","Ambiguous embedded module name.",actual=name)
        sealed[key] = source
    assets = {}
    table = bundle.get("assets",{})
    if not isinstance(table,dict):
        raise Fault("E-BUNDLE","Invalid asset table.")
    for spelling,encoded in table.items():
        rel = PurePosixPath(spelling)
        if (not isinstance(encoded,str) or rel.as_posix()!=spelling or rel.is_absolute() or ".." in rel.parts or
                "\\" in spelling or ":" in spelling or PureWindowsPath(spelling).anchor):
            raise Fault("E-BUNDLE","Invalid asset path.")
        key = (root/rel).resolve()
        if not key.is_relative_to(root) or key in sealed or key in assets:
            raise Fault("E-BUNDLE","Conflicting embedded asset.")
        try:
            assets[key] = base64.b64decode(encoded,validate=True)
        except ValueError as exc:
            raise Fault('E-BUNDLE','Invalid encoded asset.') from exc
    reader = Reader(sources[entry],root/entry,sources=sealed,asset_sources=assets)
    program = reader.compile()
    from .runtime import execution_precision
    with execution_precision(reader.precision):
        return run_bundle(bundle,path,prompt,inputs,reader,program,torch,dict(env,dtype=reader.precision))


def run_bundle(bundle,path,prompt,inputs,reader,program,torch,env):
    target = bundle.get("inference")
    check = bundle.get("validation")
    weights = bundle.get("weights")
    if (reader.source_digest()!=bundle.get("source_digest") or not isinstance(target,dict)
            or not isinstance(weights,dict) or not isinstance(check,dict) or check.get("model_digest")!=digest(weights)
            or check.get("passed") is not True or check.get("split")!="validation"):
        raise Fault("E-BUNDLE","Inconsistent source, generation policy or validation record.")
    name = target.get("generation")
    if set(target)=={"forward"} and isinstance(target["forward"],str) and target["forward"] in program:
        from .dataset import bind_model_payload, read_json
        from .runtime import execute
        if inputs is None:
            raise Fault("E-USAGE","This bundle requires --inputs with the inference columns.")
        fn = program[target["forward"]]
        args,_,step = bind_model_payload(weights,read_json(inputs),reader,fn,torch,env)
        with torch.inference_mode():
            value = execute(program,fn,args,torch,reader)
        return dict(entry=fn.name,model_step=step,result=value.tolist(),model_digest=check["model_digest"],environment=env)
    if set(target)!={"generation"} or not isinstance(name,str) or name not in reader.generations:
        raise Fault("E-BUNDLE","Unknown inference entry.")
    if prompt is None:
        raise Fault("E-USAGE","This bundle requires --prompt with one line of text.")
    complete,meta = prepare(name,reader.generations[name],path,reader,program,torch,env,payload=weights)
    return dict(meta,**complete(prompt))
