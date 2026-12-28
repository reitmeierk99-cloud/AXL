"""Offline byte identity, distinct from tensor layout or execution qualification."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples/qwen35-text"
INDEX = "model.safetensors.index.json"
NAMES = ["model-00001.safetensors", "model-00002.safetensors"]

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

class WeightAssetManifestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.index = self.folder / INDEX
        self.index.write_text(json.dumps({"weight_map": {"a": NAMES[0], "b": NAMES[1]}}))
        self.payloads = [b"synthetic bytes", b"x" * (2**20 + 13)]
        for name, payload in zip(NAMES, self.payloads, strict=True):
            (self.folder / name).write_bytes(payload)
        self.manifest = self.folder / "manifest.json"
        self.data = {"format": "axl-weight-assets-1", "model": "synthetic/example",
                     "revision": "a" * 40, "index": {"name": INDEX, "sha256": sha(self.index.read_bytes())},
                     "shards": dict(zip(NAMES, map(sha, self.payloads), strict=True))}
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.data))

    def run_check(self, manifest=None, root=None):
        result = subprocess.run([sys.executable, "-B", "-S", "-m", "axl", "verify-weight-files",
                                 str(manifest or self.manifest), "--directory", str(root or self.folder)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        return result

    def test_exact_bytes_pass_without_torch(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "verified_bytes")
        self.assertEqual(report["files"][NAMES[1]]["bytes_read"], len(self.payloads[1]))
        self.assertEqual(report["files"][NAMES[1]]["actual_sha256"], sha(self.payloads[1]))
        self.assertEqual(report["scope"], "local_weight_file_identity")
        self.assertFalse(report["tensor_layout_verified"])
        self.assertFalse(report["model_execution_verified"])

    def test_same_size_substitution_fails(self):
        (self.folder / NAMES[0]).write_bytes(b"!" * len(self.payloads[0]))
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertFalse(report["passed"])
        self.assertEqual(report["files"][NAMES[0]]["status"], "hash_mismatch")
        self.assertEqual(report["files"][NAMES[1]]["status"], "matched")

    def test_missing_shard_is_unverified(self):
        (self.folder / NAMES[1]).unlink()
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "unverified")
        self.assertEqual(report["files"][NAMES[1]]["status"], "missing")

    def test_changed_index_fails(self):
        self.index.write_bytes(self.index.read_bytes() + b" ")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["files"][INDEX]["status"], "hash_mismatch")

    def test_manifest_must_include_every_indexed_shard(self):
        del self.data["shards"][NAMES[1]]
        self.write_manifest()
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stderr)["code"], "E-WEIGHT-ASSETS")

    def test_manifest_rejects_path_escape(self):
        self.data["shards"]["../outside.safetensors"] = "a" * 64
        self.write_manifest()
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stderr)["code"], "E-WEIGHT-ASSETS")

    def test_pinned_qwen_expected_bytes_not_present(self):
        manifest = EX / "weights.expected.json"
        data = json.loads(manifest.read_bytes())
        self.assertEqual(data["revision"], "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
        self.assertEqual(data["shards"], {
            "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
            "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188"})
        # Copy only the checked-in pinned index, not model weights.
        self.index.write_bytes((EX / INDEX).read_bytes())
        result = self.run_check(manifest)
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual(report["files"][INDEX]["status"], "matched")
        self.assertTrue(all(report["files"][name]["status"] == "missing" for name in data["shards"]))
        self.assertFalse(report["passed"])
