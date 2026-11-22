"""Atomic AXL fit checkpoints with little-endian f64 and i64 tensor entries."""
from array import array
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

from .cli import digest
from .ir import Fault


def write(path,state):
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary,"w") as z:
            index = 0
            def encode(node):
                nonlocal index
                if isinstance(node,dict) and node.keys()=={"shape","data"}:
                    name = f"tensor/{index}"
                    index += 1
                    integer = bool(node["data"]) and type(node["data"][0]) is int
                    values = array("q" if integer else "d",node["data"])
                    if sys.byteorder!="little":
                        values.byteswap()
                    z.writestr(name,values.tobytes())
                    return {"$i64" if integer else "$f64":name,"shape":node["shape"]}
                if isinstance(node,dict):
                    return {k:encode(v) for k,v in node.items()}
                if isinstance(node,list):
                    return [encode(v) for v in node]
                return node
            manifest = dict(format="axl-fit-binary-1",state=encode(state),sha256=digest(state))
            z.writestr("manifest.json",json.dumps(manifest,allow_nan=False))
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def read(path):
    try:
        with ZipFile(path) as z:
            meta = json.loads(z.read("manifest.json"))
            def decode(node):
                if isinstance(node,dict) and node.keys() in ({"shape","$f64"},{"shape","$i64"}):
                    shape = node["shape"]
                    if not isinstance(shape,list) or any(type(n) is not int or n<0 for n in shape):
                        raise ValueError("Invalid tensor shape")
                    integer = "$i64" in node
                    info = z.getinfo(node["$i64" if integer else "$f64"])
                    if info.file_size!=8*math.prod(shape):
                        raise ValueError("Incorrect tensor size")
                    values = array("q" if integer else "d")
                    values.frombytes(z.read(info))
                    if sys.byteorder!="little":
                        values.byteswap()
                    return dict(shape=shape,data=values.tolist())
                if isinstance(node,dict):
                    return {k:decode(v) for k,v in node.items()}
                if isinstance(node,list):
                    return [decode(v) for v in node]
                return node
            if not isinstance(meta,dict) or meta.get("format")!="axl-fit-binary-1":
                raise ValueError("Unknown checkpoint format")
            state = decode(meta["state"])
            if not isinstance(state,dict) or digest(state)!=meta["sha256"]:
                raise ValueError("Checkpoint digest differs")
            return state
    except (BadZipFile,KeyError,TypeError,ValueError,OverflowError) as exc:
        raise Fault("E-CHECKPOINT","Damaged binary checkpoint.","resume") from exc
