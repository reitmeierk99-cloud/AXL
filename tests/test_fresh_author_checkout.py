"""Replay the independent author's project using only files in a clean tracked snapshot."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile


class FreshAuthorCheckout(unittest.TestCase):
    def test_train_reload_assert_both_backends(self):
        root = Path(__file__).resolve().parents[1]
        if not shutil.which("git") or not (root / ".git").exists():
            self.skipTest("A Git checkout is required for the tracked-file export check.")
        with TemporaryDirectory() as tmp:
            checkout = Path(tmp) / "checkout"
            archive = Path(tmp) / "source.zip"
            subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), "HEAD"],
                           cwd=root, check=True)
            with ZipFile(archive) as source:
                source.extractall(checkout)
            project = Path("examples/authoring-adamw")
            model = project / "model.axl"
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["PYTHONDONTWRITEBYTECODE"] = "1"

            def axl(*args, success=True):
                # -S removes all site-packages for the stdlib lane, including any installed AXL.
                flags = ["-S"] if "stdlib-cpu" in args else ["-s"]
                proc = subprocess.run([sys.executable, *flags, "-m", "axl", *map(str, args)],
                                      cwd=checkout, env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0 if success else 1, proc.stderr or proc.stdout)
                return json.loads(proc.stdout)

            for target, case in (("stdlib-cpu", "stdlib_unseen"), ("torch-cpu", "torch_unseen")):
                with self.subTest(target=target):
                    saved = project / (target + ".model.json")
                    self.assertFalse((checkout / saved).exists())
                    build = axl("build", model, "--target", target, "--model-out", saved, "--brief")
                    self.assertEqual(build["model_step"], 160)
                    pred = axl("predict", model, "--target", target, "--model", saved,
                               "--entry", "Calibration.forward", "--inputs", project / "unseen.json")
                    self.assertAlmostEqual(pred["result"][0][0], 4.5, delta=0.002)
                    test = axl("test", model, "--case", case, "--target", target)
                    self.assertTrue(test["passed"])
                    self.assertEqual(test["tests"][0]["model_step"], 160)
            path = checkout / model
            path.write_text(path.read_text().replace("[[4.5]]", "[[40.5]]"))
            failed = axl("test", model, "--case", "stdlib_unseen", "--target", "stdlib-cpu", success=False)
            check = failed["tests"][0]["assertions"][0]
            self.assertEqual((check["code"], check["index"]), ("E-ASSERT", [0, 0]))
