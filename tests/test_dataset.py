import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from axl.cli import command, options
from axl.ir import Fault


ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
BASE = ["fit", EX / "linear.axl", "--entry", "loss", "--dataset", EX / "jobs.dataset.json",
        "--trainable", "p.w", "--lr", "0.065", "--batch-size", "4", "--seed", "19",
        "--momentum", "0.6", "--epochs", "25"]


def contents(path):
    return json.loads(path.read_text(encoding="utf-8"))


def invoke(*args):
    return command(options(list(map(str, args))))


def fresh(*args):
    proc = subprocess.run([sys.executable, "-m", "axl", *map(str, args)], cwd=ROOT,
                          text=True, capture_output=True)
    if proc.returncode:
        raise AssertionError(proc.stderr)
    return json.loads(proc.stdout)


class DatasetTests(unittest.TestCase):
    def test_momentum_update_matches_hand_calculation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "checkpoint"
            invoke(*BASE, "--lr", ".1", "--batch-size", 1, "--momentum", ".5", "--no-shuffle",
                   "--max-steps", 2, "--checkpoint", ck)
            state = contents(ck)["payload"]
            # The first two single-row gradients are [-4,0] and [0,-6].
            self.assertEqual(state["velocity"]["p.w"]["data"], [-2, -6])
            for w in state["parameters"]["p.w"]["data"]:
                self.assertAlmostEqual(w, 0.6)

    def test_terminated_writer_recovers_last_committed_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "live"
            args = [*BASE, "--epochs", 10000]
            proc = subprocess.Popen([sys.executable, "-m", "axl", *map(str, args), "--checkpoint", str(ck)],
                                    cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 45
                while not ck.is_file() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(ck.is_file(), "writer did not publish a checkpoint")
            finally:
                if proc.poll() is None:
                    proc.kill()
                _, errors = proc.communicate(timeout=15)
            self.assertFalse(errors, errors)
            saved_step = contents(ck)["payload"]["step"]
            resumed = Path(tmp) / "resumed"
            direct = Path(tmp) / "direct"
            invoke(*args, "--max-steps", 1, "--resume", ck, "--checkpoint", resumed)
            invoke(*args, "--max-steps", saved_step + 1, "--checkpoint", direct)
            self.assertEqual(contents(resumed), contents(direct))

    def test_resume_next_update_and_held_out_in_fresh_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ck, next_ck, direct_ck = [folder / name for name in ("pause", "next", "direct")]
            partial_model, full_model = folder / "resumed.model", folder / "full.model"
            paused = fresh(*BASE, "--max-steps", 2, "--checkpoint", ck)
            self.assertEqual(paused["next"], {"epoch": 0, "row": 8})
            self.assertFalse(paused["complete"])
            next_step = fresh(*BASE, "--resume", ck, "--max-steps", 1, "--checkpoint", next_ck)
            direct = fresh(*BASE, "--max-steps", 3, "--checkpoint", direct_ck)
            self.assertEqual(next_step["steps"], direct["steps"][2:])
            self.assertEqual(len(next_step["steps"][0]["ids"]), 3)
            self.assertEqual(contents(next_ck), contents(direct_ck))  # weights, velocities and next cursor
            resumed = fresh(*BASE, "--resume", ck, "--model-out", partial_model)
            full = fresh(*BASE, "--model-out", full_model)
            self.assertTrue(full["complete"])
            self.assertEqual(full["step"], 75)
            self.assertEqual(full["steps"], paused["steps"] + resumed["steps"])
            self.assertEqual(full["metrics"], resumed["metrics"])
            self.assertEqual(contents(partial_model), contents(full_model))
            ids = set(contents(EX / "jobs.train.json")["ids"])
            for e in range(25):
                seen = [i for s in full["steps"][3*e:3*e+3] for i in s["ids"]]
                self.assertCountEqual(seen, ids)
            self.assertNotEqual(full["steps"][0]["ids"], full["steps"][3]["ids"])
            w = contents(full_model)["payload"]["parameters"]["p"]["w"]["data"]
            for actual, expected in zip(w, (2, 3), strict=True):
                self.assertAlmostEqual(actual, expected, places=6)
            held = contents(EX / "jobs.validation.json")["inputs"]
            inputs = folder / "held.json"
            inputs.write_text(json.dumps({"x": held["x"]}))
            predict = ["predict", EX / "linear.axl", "--entry", "Linear.forward", "--model", partial_model]
            scores = fresh(*predict, "--inputs", inputs)["result"]
            mse = sum((a[0]-b[0])**2 for a,b in zip(scores, held["target"], strict=True)) / len(scores)
            self.assertAlmostEqual(mse, full["metrics"][-1]["validation_loss"], delta=1e-21)
            for row, expected in zip(fresh(*predict, "--inputs", EX / "jobs.new.json")["result"],
                                     (6.5, 7.5), strict=True):
                self.assertAlmostEqual(row[0], expected, places=6)

    def test_split_integrity_and_frozen_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = contents(EX / "jobs.dataset.json")
            val = contents(EX / manifest["validation"])
            manifest.update(train=str(EX / manifest["train"]), validation="v.json")
            path, split = folder / "dataset.json", folder / "v.json"
            path.write_text(json.dumps(manifest))
            split.write_text(json.dumps(val))
            model = folder / "model.json"
            args = [*BASE, "--dataset", path, "--max-steps", 3, "--model-out", model, "--no-shuffle"]
            original = invoke(*args)
            original_model = contents(model)
            self.assertEqual(original["steps"][0]["ids"], ["T01", "T02", "T03", "T04"])
            val["inputs"]["target"] = [[100], [100], [100]]
            split.write_text(json.dumps(val))
            other = invoke(*args)
            self.assertEqual(original["steps"], other["steps"])
            self.assertEqual(original_model, contents(model))
            self.assertNotEqual(original["metrics"], other["metrics"])
            val["ids"][0] = "T01"
            split.write_text(json.dumps(val))
            with self.assertRaises(Fault) as caught:
                invoke(*args)
            self.assertEqual(caught.exception.data["code"], "E-SPLIT")
            val["ids"] = ["only-one"]
            split.write_text(json.dumps(val))
            with self.assertRaises(Fault):
                invoke(*args)

    def test_incompatible_resume_and_artifact_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint"
            args = [*BASE, "--max-steps", 1, "--checkpoint", path]
            invoke(*args)
            before = path.read_bytes()
            for extra in (["--seed", 20], ["--momentum", 0], ["--batch-size", 2]):
                with self.subTest(extra=extra), self.assertRaises(Fault) as caught:
                    invoke(*args, "--resume", path, *extra)
                self.assertEqual(caught.exception.data["code"], "E-CHECKPOINT")
                self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(Fault):
                invoke(*args, "--model-out", EX / "jobs.train.json")
            state = contents(path)
            state["payload"]["step"] += 1
            path.write_text(json.dumps(state))
            with self.assertRaises(Fault) as caught:
                invoke(*args, "--resume", path)
            self.assertEqual(caught.exception.data["code"], "E-ARTIFACT")

    def test_nested_frozen_weights_survive_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture = contents(EX / "xor.json")
            params = fixture.pop("p")
            train_file = folder / "t"
            train_file.write_text(json.dumps({"ids": list("abcd"), "inputs": fixture}))
            (folder / "v").write_text(json.dumps({"ids": ["e"], "inputs": {"x": [[0.25, 0.75]], "target": [[0.5]]}}))
            (folder / "m").write_text(json.dumps({"format": "axl-dataset-1", "parameters": {"p": params},
                                                  "train": "t", "validation": "v"}))
            model = folder / "model"
            args = ["fit", EX / "xor.axl", "--dataset", folder / "m", "--entry", "loss",
                    "--lr", ".1", "--batch-size", 2, "--epochs", 1, "--trainable", "p.output.b",
                    "--model-out", model]
            invoke(*args, "--max-steps", 1)
            first = contents(model)["payload"]["parameters"]["p"]
            invoke(*args)
            second = contents(model)["payload"]["parameters"]["p"]
            self.assertEqual(first["hidden"], second["hidden"])
            self.assertEqual(first["output"]["w"], second["output"]["w"])
            self.assertNotEqual(first["output"]["b"], second["output"]["b"])
            inputs = folder / "inputs"
            inputs.write_text(json.dumps({"x": fixture["x"]}))
            result = invoke("predict", EX / "xor.axl", "--model", model, "--entry", "XorNet.forward",
                            "--inputs", inputs)
            inputs.write_text(json.dumps({"p": second, "x": fixture["x"]}))
            reference = invoke("run", EX / "xor.axl", "--entry", "XorNet.forward", "--inputs", inputs)
            self.assertEqual(result["result"], reference["result"])
