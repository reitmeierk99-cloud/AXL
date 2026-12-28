"""Read-only verification of local indexed weight files against expected SHA-256."""
import hashlib
import json
from pathlib import PureWindowsPath
import re

from .assets import unique
from .ir import Fault

CHUNK = 1024 * 1024
METADATA_LIMIT = 16 * CHUNK

def require(ok, message):
    if not ok:
        raise Fault("E-WEIGHT-ASSETS", message)

def parse_object(raw):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (ValueError, UnicodeError) as exc:
        raise Fault("E-WEIGHT-ASSETS", "Invalid or duplicate-key JSON.") from exc
    require(isinstance(obj, dict), "Expected a JSON object.")
    return obj

def filename(name, suffix):
    return (isinstance(name, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name))
            and PureWindowsPath(name).name == name and name.endswith(suffix))

def valid_digest(value, length=64):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{%d}" % length, value))

def read_manifest(path):
    with path.open("rb") as f:
        raw = f.read(METADATA_LIMIT + 1)
    require(len(raw) <= METADATA_LIMIT, "Manifest exceeds metadata limit.")
    data = parse_object(raw)
    require(set(data) == {"format", "model", "revision", "index", "shards"}
            and data["format"] == "axl-weight-assets-1"
            and isinstance(data["model"], str) and bool(data["model"].strip())
            and valid_digest(data["revision"], 40), "Invalid weight manifest identity.")
    index, shards = data["index"], data["shards"]
    require(isinstance(index, dict) and set(index) == {"name", "sha256"}
            and filename(index["name"], ".safetensors.index.json")
            and valid_digest(index["sha256"]), "Invalid weight index specification.")
    require(isinstance(shards, dict) and bool(shards)
            and all(filename(name, ".safetensors") and valid_digest(pin)
                    for name, pin in shards.items()), "Invalid local shard name or digest.")
    # Windows may collapse different spellings to one file.
    require(len({name.casefold() for name in shards}) == len(shards), "Case-ambiguous shard name.")
    return data, hashlib.sha256(raw).hexdigest()

def check_file(root, name, expected, *, metadata=False):
    result = {"expected_sha256": expected, "bytes_read": 0, "actual_sha256": None}
    try:
        path = (root / name).resolve()
        if path.parent != root:
            return {**result, "status": "outside_directory"}, None
        path.stat()  # distinguish missing from an existing non-regular file
        if not path.is_file():
            return {**result, "status": "not_regular_file"}, None
        with path.open("rb") as f:
            if metadata:
                raw = f.read(METADATA_LIMIT + 1)
                result["bytes_read"] = len(raw)
                if len(raw) > METADATA_LIMIT:
                    return {**result, "status": "metadata_limit"}, None
                actual = hashlib.sha256(raw).hexdigest()
            else:
                raw = None
                digest = hashlib.sha256()
                while block := f.read(CHUNK):
                    digest.update(block)
                    result["bytes_read"] += len(block)
                actual = digest.hexdigest()
    except FileNotFoundError:
        return {**result, "status": "missing"}, None
    except (OSError, RuntimeError):
        return {**result, "status": "unreadable"}, None
    matched = actual == expected
    return {**result, "actual_sha256": actual,
            "status": "matched" if matched else "hash_mismatch"}, raw if matched else None

def verify_weight_files(manifest, directory):
    data, manifest_sha = read_manifest(manifest)
    root = directory.resolve()
    index, shards = data["index"], data["shards"]
    name = index["name"]
    report, raw = check_file(root, name, index["sha256"], metadata=True)
    files = {name: report}
    if raw is not None:
        mapping = parse_object(raw).get("weight_map")
        require(isinstance(mapping, dict) and bool(mapping)
                and all(filename(shard, ".safetensors") for shard in mapping.values()),
                "Invalid indexed shard mapping.")
        require(set(mapping.values()) == set(shards), "Manifest must cover exactly the indexed shards.")
    for name, expected in sorted(shards.items()):
        files[name], _ = check_file(root, name, expected)
    passed = all(row["status"] == "matched" for row in files.values())
    return dict(scope="local_weight_file_identity", status="verified_bytes" if passed else "unverified",
                passed=passed, model=data["model"], revision=data["revision"],
                manifest_sha256=manifest_sha, files=files, tensor_layout_verified=False,
                model_execution_verified=False)
