"""Readiness and fail-closed target tests. No GPU allocation in regression suite."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "three-class" / "model.axl"


class CudaPreflight(unittest.TestCase):
    def cli(self,*args):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        return subprocess.run([sys.executable,"-B","-m","axl",*map(str,args)],
                              cwd=ROOT,env=env,capture_output=True,text=True)

    def test_real_masked_cli_fails_without_cpu_fallback(self):
        proc = self.cli("doctor","--target","torch-cuda","--device-index","0")
        self.assertEqual(proc.returncode,1,proc.stderr)
        r=json.loads(proc.stdout)
        self.assertFalse(r["passed"])
        self.assertFalse(r["axl_training_supported"])
        self.assertIsNone(r["fallback"])
        self.assertEqual(r["scope"],"hardware-preflight")
        self.assertEqual(r["probes"],{})
        self.assertIn(r["status"],{"cpu_only_build","no_visible_device","initialization_failed","backend_unavailable"})

    def test_negative_device_index_is_invalid(self):
        proc=self.cli("doctor","--target","torch-cuda","--device-index","-1")
        self.assertEqual(proc.returncode,1)
        r=json.loads(proc.stdout)
        self.assertEqual(r["status"],"invalid_device_index")
        self.assertEqual(r["probes"],{})

    def test_text_scope_is_explicit(self):
        proc=self.cli("doctor","--target","torch-cuda","--text")
        self.assertEqual(proc.returncode,1)
        self.assertIn("AXL CUDA training is not supported",proc.stdout)
        self.assertNotIn("passed optimizer update",proc.stdout)

    def test_cpu_device_index_is_invalid(self):
        proc=self.cli("doctor","--target","torch-cpu","--device-index","0")
        self.assertEqual(proc.returncode,1)
        self.assertEqual(json.loads(proc.stderr)["code"],"E-USAGE")

    def test_unqualified_cuda_model_commands_still_block(self):
        for action in ("plan","probe"):
            proc=self.cli(action,SOURCE,"--target","torch-cuda")
            self.assertEqual(proc.returncode,1)
            r=json.loads(proc.stdout)
            self.assertFalse(r["passed"])
            self.assertEqual(r["blocker"]["code"],"E-BACKEND")
        with TemporaryDirectory() as tmp:
            output=Path(tmp)/"must-not-exist.json"
            proc=self.cli("build",SOURCE,"--target","torch-cuda","--model-out",output)
            self.assertEqual(proc.returncode,1)
            self.assertFalse(output.exists())
        caps=json.loads(self.cli("capabilities").stdout)
        self.assertNotIn("torch-cuda",caps["backends"])
        self.assertIn("cuda execution",caps["unsupported"])
        self.assertEqual(caps["diagnostics"]["torch-cuda"]["scope"],"hardware-preflight")

    def test_explicit_selector_required_for_multiple_visible_devices(self):
        from axl.cuda_preflight import doctor
        # Selection-path test only; no tensor/compute simulation or qualification.
        torch=SimpleNamespace(__version__="test",version=SimpleNamespace(cuda="12.8"),
                              cuda=SimpleNamespace(device_count=lambda:2,is_available=lambda:True))
        with patch("axl.runtime.load_torch",return_value=torch):
            r=doctor(None)
            self.assertEqual(r["status"],"selection_required")
            self.assertEqual(r["visible_device_count"],2)
            self.assertFalse(r["passed"])
            self.assertEqual(r["probes"],{})
            r=doctor(2)
            self.assertEqual(r["status"],"device_not_visible")
            self.assertFalse(r["passed"])

    def test_cpu_only_and_initialization_failures_are_distinct(self):
        from axl.cuda_preflight import doctor
        def broken():
            raise RuntimeError("driver unavailable")
        torch=SimpleNamespace(__version__="test",version=SimpleNamespace(cuda=None))
        with patch("axl.runtime.load_torch",return_value=torch):
            self.assertEqual(doctor(0)["status"],"cpu_only_build")
        torch.version.cuda="12.8"
        torch.cuda=SimpleNamespace(device_count=broken)
        with patch("axl.runtime.load_torch",return_value=torch):
            r=doctor(0)
            self.assertEqual(r["status"],"initialization_failed")
            self.assertFalse(r["passed"])
            self.assertIsNone(r["fallback"])

    def test_no_visible_device_and_runtime_unavailable_do_not_allocate(self):
        from axl.cuda_preflight import doctor
        torch=SimpleNamespace(__version__="test",version=SimpleNamespace(cuda="12.8"),
                              cuda=SimpleNamespace(device_count=lambda:0))
        with patch("axl.runtime.load_torch",return_value=torch):
            r=doctor(None)
            self.assertEqual(r["status"],"no_visible_device")
            self.assertEqual(r["visible_device_count"],0)
        torch.cuda=SimpleNamespace(device_count=lambda:1,is_available=lambda:False)
        with patch("axl.runtime.load_torch",return_value=torch):
            r=doctor(None)
            self.assertEqual(r["status"],"initialization_failed")
            self.assertFalse(r["passed"])
            self.assertEqual(r["probes"],{})
