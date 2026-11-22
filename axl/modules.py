"""Compile local libraries independently and share their checked declarations."""
import os
from pathlib import Path, PureWindowsPath

from .ir import Fault


def load_import(reader, spelling):
    from .compiler import Reader
    path = Path(spelling)
    windows = PureWindowsPath(spelling)
    if path.suffix != ".axl" or path.is_absolute() or windows.anchor or "://" in spelling:
        raise Fault("E-IMPORT", "Import a relative local .axl path.", path=spelling)
    path = (Path(reader.filename).parent / path).resolve()
    if path in reader.ancestors:
        raise Fault("E-IMPORT-CYCLE", "Circular AXL import.", chain=list(map(str, (*reader.ancestors, path))))
    if path in reader.direct_imports:
        raise Fault("E-IMPORT", "Repeated direct import.", path=spelling)
    module = reader.module_cache.get(path)
    if module is None:
        try:
            if reader.sources is None:
                source = path.read_text(encoding="utf-8-sig")
            elif path in reader.sources:
                source = reader.sources[path]
            else:
                raise Fault("E-BUNDLE","Imported AXL source is missing from the bundle.",path=spelling)
        except (ValueError, OSError) as exc:
            raise Fault("E-IMPORT", str(exc), path=spelling) from exc
        module = Reader(source, path, ancestors=reader.ancestors, cache=reader.module_cache,sources=reader.sources,
                        asset_sources=reader.asset_sources)
        module.compile()
        reader.module_cache[path] = module
    # A diamond imports the same compiled objects twice. Independently defined names conflict.
    for name in module.export_names():
        origin = module.owners.get(name, module)
        if name in reader.owners and reader.owners[name] is not origin:
            raise Fault("E-IMPORT-NAME", "Conflicting imported declarations.", name=name,
                        files=[reader.owners[name].filename, origin.filename])
        reader.owners[name] = origin
    for table in ("constants", "functions", "models", "model_dims", "stacks", "initializers", "bindings", "text_specs"):
        getattr(reader, table).update(getattr(module, table))
    for rule in module.dimension_rules:
        if rule not in reader.dimension_rules:
            reader.dimension_rules.append(rule)
    reader.direct_imports.append(path)
    reader.dependencies.update(module.dependencies)
    reader.dependencies[path] = module
    reader.assets.update(module.assets)


def dependencies(reader):
    from .cli import digest
    folder = Path(reader.filename).resolve().parent
    return {Path(os.path.relpath(path, folder)).as_posix(): digest(module.source)
            for path, module in reader.dependencies.items()}
