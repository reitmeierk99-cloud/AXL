"""The published capability snapshot must match the checked-out runtime."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]

class ReleaseCapabilities(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, "-BS", "-m", "verification.capability_snapshot", *map(str,args)],
            cwd=ROOT, capture_output=True, text=True,
        )

    def test_generate_and_check_published_capabilities(self):
        with TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "CAPABILITIES.md"
            self.assertEqual(self.invoke("--path", snapshot).returncode, 1)
            written = self.invoke("--write", "--path", snapshot)
            self.assertEqual(written.returncode, 0, written.stderr)
            content = snapshot.read_text(encoding="utf-8")
            observed = json.loads(content.split("```json\n", 1)[1].split("\n```",1)[0])
            expected = json.loads(subprocess.check_output(
                [sys.executable, "-BS", "-m", "axl", "capabilities"], cwd=ROOT, text=True))
            self.assertEqual(observed, expected)
            self.assertEqual(self.invoke("--path", snapshot).returncode, 0)
            snapshot.write_text(content.replace('"version":', '"stale_version":'), encoding="utf-8")
            stale = self.invoke("--path", snapshot)
            self.assertEqual(stale.returncode, 1)
            self.assertIn("stale", stale.stderr.lower())
            self.assertIn('"stale_version":', snapshot.read_text(encoding="utf-8"))

    def test_repository_snapshot_matches_runtime(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
