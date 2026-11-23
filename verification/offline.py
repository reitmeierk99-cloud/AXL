"""Run inside the repository's network-isolated verification container."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if sys.platform != "linux" or {x.name for x in Path("/sys/class/net").iterdir()} != {"lo"}:
    sys.exit("Run in a Linux container with --network none (see verification/README.md).")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))
os.chdir(ROOT)

class Result(unittest.TextTestResult):
    def startTest(self, test):
        os.environ["AXL_ACTIVE_TEST"] = test.id()
        super().startTest(test)

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "sockets.jsonl"
    path.touch()
    os.environ["AXL_NETWORK_LOG"] = str(path)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "verification"),str(ROOT)])
    from sitecustomize import guard
    # The script directory is on sys.path after interpreter startup. Install once here.
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    result = unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
    attempts = [json.loads(line) for line in path.read_text().splitlines()]
    report = dict(ran=result.testsRun, skipped=[(t.id(),why) for t,why in result.skipped],
                  failed=[t.id() for t,_ in result.failures], errors=[t.id() for t,_ in result.errors],
                  network_attempts=attempts, python=sys.version, platform=sys.platform)
    print(json.dumps(report),flush=True)
    sys.exit(int(bool(attempts) or not result.wasSuccessful()))
