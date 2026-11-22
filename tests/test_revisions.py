import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from axl.cli import command, options
from axl.identity import Graph
from axl.compiler import Reader
from axl.ir import Fault
from axl.revisions import Store

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
NEW_TEST = ('test trained for XorNet.forward { model "weights.json" '
            'inputs "xor-forward.json" assert result ~= [[0],[1],[1],[0]] atol 0.01 }')


def cli(*args):
    return command(options(list(map(str, args))))


class RevisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src = self.dir / "xor.axl"
        self.src.write_bytes((EX / "xor.axl").read_bytes())
        self.model = self.dir / "weights.json"
        shutil.copyfile(EX / "xor-forward.json", self.dir / "xor-forward.json")
        for name in ("xor-step400.model.json","xor-smooth.json"):
            shutil.copyfile(EX / name, self.dir / name)

    def view(self):
        return cli("inspect", self.src, "--entry", "XorNet.forward", "--canonical")

    def edit(self, base, target, value, *extra):
        return cli("edit", self.src, "--base", base, "--target", target, "--value", value, *extra)

    def predict(self):
        return cli("predict", self.src, "--model", self.model, "--entry", "XorNet.forward",
                   "--inputs", EX / "xor-forward.json")["result"]

    def train(self, steps=400):
        cli("train", self.src, "--entry", "loss", "--inputs", EX / "xor.json", "--lr", ".1",
            "--steps", steps, "--trainable", "p.hidden.w", "p.hidden.b", "p.output.w", "p.output.b",
            "--model-out", self.model)

    def test_end_to_end_test_edit_width_and_undo(self):
        self.train()
        scores = self.predict()
        self.assertEqual([int(row[0] >= .5) for row in scores], [0,1,1,0])
        model_bytes = self.model.read_bytes()
        original = self.view()
        appended = self.edit(original["revision"], "tests:+", NEW_TEST, "--commit")
        self.assertEqual(appended["impact"]["test_evidence"]["trained"], "new; run test")
        self.assertTrue(cli("test", self.src)["passed"])
        base = self.view()
        self.assertEqual(original["model_ids"], base["model_ids"])
        self.assertNotEqual(original["revision"], base["revision"])
        saved_source = self.src.read_bytes()
        preview = self.edit(base["revision"], "dim:Hidden", "12")
        self.assertEqual(self.src.read_bytes(), saved_source)
        changes = preview["impact"]["changed_models"]["XorNet"]["parameters"]
        self.assertEqual({p["path"]: (p["before"], p["after"]) for p in changes}, {
            "p.hidden.w": ([2,8],[2,12]), "p.hidden.b": ([8],[12]),
            "p.output.w": ([8,1],[12,1]), "p.output.b": ([1],[1])})
        self.assertEqual(preview["impact"]["test_evidence"]["trained"], "rerun")
        result = self.edit(base["revision"], "dim:Hidden", "12", "--expect", preview["after"], "--commit")
        self.assertEqual(result["revision"], preview["revision"])
        with self.assertRaises(Fault) as mismatch:
            self.predict()
        self.assertEqual(mismatch.exception.data["code"], "E-MODEL")
        self.assertFalse(cli("test", self.src)["passed"])
        undo = cli("undo", self.src, "--base", result["revision"])
        self.assertEqual(self.src.read_bytes(), saved_source)
        self.assertNotEqual(undo["revision"], base["revision"])  # ABA protection
        self.assertEqual(self.predict(), scores)
        self.assertEqual(self.model.read_bytes(), model_bytes)
        self.assertEqual(self.view()["model_ids"], original["model_ids"])
        self.assertTrue(cli("test", self.src)["passed"])
        self.assertEqual(len(cli("history", self.src)["events"]), 3)

    def test_transitive_same_shape_change_and_alpha_rename(self):
        self.train(2)
        original = self.view()
        scores = self.predict()
        text = self.src.read_text().replace("let h =", "let activations =").replace("output, h)", "output, activations)")
        self.src.write_text("// reviewer comment\n" + text)
        self.assertEqual(self.view()["canonical"]["entries"], original["canonical"]["entries"])
        self.assertEqual(self.predict(), scores)
        base = self.view()["revision"]
        receipt = self.edit(base, "return:Dense.forward", "x @ p.w", "--commit")
        self.assertEqual(set(receipt["impact"]["changed_functions"]), {"Dense.forward", "XorNet.forward", "loss"})
        self.assertTrue(all(not p["shape_changed"] for p in receipt["impact"]["changed_models"]["XorNet"]["parameters"]))
        with self.assertRaises(Fault):
            self.predict()

    def test_invalid_stale_and_idempotent_retries(self):
        original = self.src.read_bytes()
        rev = self.view()["revision"]
        for target, value in (("dim:Hidden", "-1"), ("return:XorNet.forward", "missing"),
                              ("dim:Hidden", "12 dim Extra = 1"), ("tests:+", "dim Extra = 2")):
            with self.subTest(value=value), self.assertRaises(Fault):
                self.edit(rev, target, value, "--commit")
            self.assertEqual(self.src.read_bytes(), original)
        with self.assertRaises(Fault):
            self.edit(rev, "dim:Hidden", "12", "--expect", "incorrect", "--commit")
        args = (rev, "dim:Hidden", "12", "--reason", "increase width", "--request-id", "trial-1", "--commit")
        receipt = self.edit(*args)
        self.assertEqual(self.edit(*args), receipt)
        for extra, code in (([], "E-EDIT-CONFLICT"), (["--request-id", "trial-1"], "E-EDIT-ID")):
            with self.assertRaises(Fault) as caught:
                self.edit(rev, "dim:Hidden", "10", "--commit", *extra)
            self.assertEqual(caught.exception.data["code"], code)
        self.assertEqual(len(cli("history", self.src)["events"]), 1)

    def test_two_process_compare_and_swap(self):
        base = self.view()["revision"]
        cmd = [sys.executable, "-m", "axl", "edit", str(self.src), "--base", base, "--commit", "--target", "dim:Hidden"]
        procs = [subprocess.Popen(cmd + ["--value", w], cwd=ROOT, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) for w in ("10", "12")]
        outcomes = [(p.communicate(timeout=20), p.returncode) for p in procs]
        self.assertEqual(sorted(code for _, code in outcomes), [0, 1])
        self.assertEqual([json.loads(err)["code"] for (_,err), code in outcomes if code], ["E-EDIT-CONFLICT"])
        self.assertEqual(len(cli("history", self.src)["events"]), 1)

    def test_pending_recovery_and_source_bytes(self):
        raw = b"\xef\xbb\xbf" + self.src.read_text().replace("\n", "\r\n").encode()
        self.src.write_bytes(raw)
        rev = self.view()["revision"]
        real_save = Store.save
        def fail_finalize(store, events, pending=None):
            if pending is None:
                raise OSError("simulated interruption after source replacement")
            real_save(store, events, pending)
        with patch.object(Store, "save", fail_finalize), self.assertRaises(OSError):
            self.edit(rev, "dim:Hidden", "12", "--commit", "--request-id", "recover")
        receipt = self.edit(rev, "dim:Hidden", "12", "--commit", "--request-id", "recover")
        self.assertEqual(len(cli("history", self.src)["events"]), 1)
        cli("undo", self.src, "--base", receipt["revision"])
        self.assertEqual(self.src.read_bytes(), raw)

    def test_legacy_upgrade_requires_original_source(self):
        from axl.dataset import save
        self.train(1)
        payload = json.loads(self.model.read_text())["payload"]
        del payload["identity"]
        legacy, upgraded = self.dir/"old.json", self.dir/"new.json"
        save(legacy, "axl-model-1", payload)
        cli("upgrade-model", self.src, "--model", legacy, "--out", upgraded)
        self.assertEqual(json.loads(upgraded.read_text())["payload"]["parameters"], payload["parameters"])
        self.src.write_text(self.src.read_text() + "\n// audit\n")
        with self.assertRaises(Fault):
            cli("upgrade-model", self.src, "--model", legacy, "--out", self.dir/"bad.json")
        for model, ok in ((legacy, False), (upgraded, True)):
            self.model = model
            if ok:
                self.predict()
            else:
                with self.assertRaises(Fault):
                    self.predict()

    def test_canonical_assertion_semantics(self):
        def ids(expr):
            reader = Reader("module demo @v0_2 fn f(x:f64) -> f64 { " + expr + " }", "inline")
            reader.compile()
            return Graph(reader).entries
        a = 'let y = x * 1 assert y ~= 2 atol 1, "original" return y'
        b = 'let z=x*1.0 assert z ~= 2.0 atol 1, "editor note" return z'
        self.assertEqual(ids(a), ids(b))
        self.assertNotEqual(ids(a), ids(b.replace("atol 1", "atol 2")))
