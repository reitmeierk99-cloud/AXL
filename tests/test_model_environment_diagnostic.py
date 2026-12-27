"""Saved-artifact compatibility reports why strict replay was rejected."""
import copy
from pathlib import Path
import unittest

from axl.compiler import Reader
from axl.dataset import load, validate_saved
from axl.ir import Fault

EX = Path(__file__).resolve().parents[1] / "examples"


class ModelEnvironmentDiagnostic(unittest.TestCase):
    def setUp(self):
        src = EX / "orders.axl"
        self.reader = Reader(src.read_text(),src)
        self.reader.compile()
        self.fn = self.reader.functions["OrderLM.forward"]
        self.model = load(EX/"orders.model.json","axl-model-2")
        self.env = dict(self.model["environment"])

    def fail(self, model, env):
        with self.assertRaises(Fault) as caught:
            validate_saved(model,self.reader,self.fn,env)
        result = caught.exception.data
        self.assertEqual(result["code"],"E-MODEL")
        return result

    def test_exact_environment_retains_strict_success(self):
        validate_saved(self.model,self.reader,self.fn,self.env)

    def test_python_patch_mismatch_explains_expected_and_actual(self):
        env = dict(self.env,python="3.12.16")
        result = self.fail(self.model,env)
        self.assertEqual(result["mismatch_fields"],["environment"])
        self.assertEqual(result["environment_mismatches"],[
            dict(field="python",saved_present=True,current_present=True,
                 saved="3.12.14",current="3.12.16")])

    def test_multiple_mismatches_and_malformed_environment(self):
        model = copy.deepcopy(self.model)
        model["roots"] = {"p":"bad"}
        model["parameters"] = {}
        model["environment"] = None
        result = self.fail(model,self.env)
        self.assertEqual(set(result["mismatch_fields"]),{"environment","roots","parameters"})
        self.assertEqual(result["saved_environment_valid"],False)
        self.assertEqual(result["environment_mismatches"],[])

    def test_missing_and_extra_environment_keys_remain_rejected(self):
        model = copy.deepcopy(self.model)
        model["environment"].pop("python")
        model["environment"]["unexpected"] = "not-an-environment-field"
        result = self.fail(model,self.env)
        entries = {d["field"]:d for d in result["environment_mismatches"]}
        self.assertFalse(entries["python"]["saved_present"])
        self.assertTrue(entries["python"]["current_present"])
        self.assertTrue(entries["unexpected"]["saved_present"])
        self.assertFalse(entries["unexpected"]["current_present"])
        self.assertNotIn("saved",entries["unexpected"])
