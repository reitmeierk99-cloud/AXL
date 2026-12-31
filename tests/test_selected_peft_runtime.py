"""Optional offline reference: AXL-selected factors in a real PEFT Qwen text model.

This is a qualification fixture, not a new AXL deployment command or a generic
adapter converter. The PEFT-native folder is created only inside the test.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import test_mixed_recipe as fixture
from test_qwen35_lora import cli


# This fixture intentionally names each target, rather than using a broad suffix
# list or silently dropping the original conditional-generation namespace.
TARGETS = {
    "p.l0.qkv": "model.layers.0.linear_attn.in_proj_qkv",
    "p.l3.q": "model.layers.3.self_attn.q_proj",
    "p.l3.v": "model.layers.3.self_attn.v_proj",
    "p.l31.q": "model.layers.31.self_attn.q_proj",
    "p.l31.v": "model.layers.31.self_attn.v_proj",
}
UPSTREAM = "model.language_model."


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in
                        ("transformers", "safetensors", "peft", "numpy")),
                     "install the optional qwen-reference and PEFT qualification dependencies")
class SelectedPeftRuntime(unittest.TestCase):
    setUp = fixture.MixedRecipeTests.setUp
    prepare = fixture.MixedRecipeTests.prepare
    build = fixture.MixedRecipeTests.build

    def test_real_peft_adapter_load_and_disabled_control(self):
        import numpy
        import peft
        import safetensors
        import torch
        import transformers
        from peft import LoraConfig, PeftModel, TaskType
        from peft.tuners.lora.layer import LoraLayer
        from safetensors.torch import load_file, save_file
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from axl.cli import digest
        from axl.dataset import load, encode_tensor

        self.assertEqual((transformers.__version__, safetensors.__version__, numpy.__version__, peft.__version__),
                         ("5.3.0", "0.8.0", "2.5.5", "0.18.1"))
        torch.set_num_threads(1)
        self.prepare()
        folder = self.root / "lora-fixture"
        dataset = folder / "dataset.json"
        # Reference probes are fixed synthetic inputs, NOT an independent
        # holdout. Publication must not read the reserved split.
        dataset.write_text(json.dumps(dict(json.loads(dataset.read_text()), test="unopened-test.json")))
        trained = self.build("peer")
        adapter = self.root / "peer.json"
        checkpoint = self.root / "peer.ck"
        self.assertEqual((trained["step"], trained["model_step"]), (6, 3))
        state = load(checkpoint, "axl-fit-1")
        chosen = load(adapter, "axl-adapter-1")
        self.assertEqual(chosen["factors"], state["selection"]["weights"])
        self.assertNotEqual(chosen["factors"], state["parameters"])
        exported = self.root / "exported"
        report = cli("export-adapter", self.src, "--recipe", "adapt", "--model", self.base,
                     "--checkpoint", checkpoint, "--adapter", adapter, "--mixed-storage", self.policy,
                     "--out", exported)
        manifest = json.loads((exported / "adapter-manifest.json").read_text())
        factorfile = exported / "adapter.safetensors"
        self.assertEqual(manifest["sha256"], hashlib.sha256(factorfile.read_bytes()).hexdigest())
        self.assertEqual(manifest["selected_factors_digest"], digest(state["selection"]["weights"]))
        self.assertEqual((manifest["rank"], manifest["alpha"], manifest["scale"]), (4, 8, 2))
        self.assertEqual(set(manifest["targets"]), set(TARGETS))
        self.assertEqual(len(set(TARGETS.values())), 5)
        source_weights = self.root / "mixed.safetensors"
        saved_inputs = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        (self.base, adapter, checkpoint, dataset, self.policy, source_weights,
                         factorfile, exported / "adapter-manifest.json")}
        config = Qwen3_5TextConfig(**json.loads((self.root / "config.json").read_text())["text_config"])
        config._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3504)
            model = Qwen3_5ForCausalLM(config).cpu().float().eval()
        self.assertEqual(model.lm_head.weight.data_ptr(), model.model.embed_tokens.weight.data_ptr())
        # Read the actual source shard with the independent Safetensors library.
        # It contains the same BF16-rounded values as the AXL mixed recipe;
        # the peer executes the entire reduced model in FP32.
        raw = load_file(str(source_weights), device="cpu")
        original = {k.removeprefix(UPSTREAM): v.float() for k, v in raw.items()}
        self.assertEqual(len(original), 426)
        self.assertEqual(set(original), set(model.model.state_dict()))
        model.model.load_state_dict(original, strict=True)
        modules = dict(model.named_modules())
        external = load_file(str(factorfile), device="cpu")
        peft_tensors, recovered = {}, {}
        for path, target in TARGETS.items():
            entry = manifest["targets"][path]
            src = UPSTREAM + target.removeprefix("model.") + ".weight"
            self.assertEqual(entry["base_weight"], src)
            self.assertEqual(entry["transform"], "transpose")
            self.assertIn(target, modules)
            layer = modules[target]
            self.assertIsInstance(layer, torch.nn.Linear)
            self.assertEqual(list(layer.weight.shape), entry["base_shape"])
            self.assertTrue(torch.equal(layer.weight, raw[src].float()))
            self.assertEqual(hashlib.sha256(raw[src].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                             entry["base_weight_sha256"])
            for factor in ("A", "B"):
                field = entry[factor]
                key = src.removesuffix(".weight") + ".lora_" + factor + ".weight"
                self.assertEqual(field["key"], key)
                value = external[key]
                self.assertEqual(value.dtype, torch.float32)
                self.assertEqual(list(value.shape), field["shape"])
                self.assertEqual(hashlib.sha256(value.numpy().tobytes()).hexdigest(), field["sha256"])
                peer_key = "base_model.model." + target + ".lora_" + factor + ".weight"
                self.assertNotIn(peer_key, peft_tensors)
                peft_tensors[peer_key] = value
                recovered[path + "." + factor] = encode_tensor(value.T.contiguous())
        self.assertEqual(len(peft_tensors), len(external))
        self.assertEqual(digest(recovered), manifest["selected_factors_digest"])
        self.assertEqual(recovered, chosen["factors"])

        # Baseline must agree before any adapter is bound. Include a batch and
        # a longer prompt exercising all 32 hybrid blocks.
        probes = json.loads((self.root / "probes.json").read_text())
        prompt_rows = {name: probes[name] for name in ("batch", "chunk_boundary")}
        inputs, refs, expected, base = {}, {}, {}, {}
        def close(a, b):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        def maximum(a, b):
            return (a-b).abs().max().item()
        with torch.no_grad():
            for name, rows in prompt_rows.items():
                path = self.root / (name + ".json")
                path.write_text(json.dumps({"tokens": rows}))
                inputs[name] = torch.tensor(rows)
                request = ("predict", self.src, "--entry", "QwenText.forward", "--model", self.base, "--inputs", path)
                refs[name] = torch.tensor(cli(*request)["result"])
                expected[name] = torch.tensor(cli(*request, "--adapter", adapter)["result"])
                base[name] = model(input_ids=inputs[name], use_cache=False).logits.detach().clone()
                close(base[name], refs[name])
                self.assertGreater(maximum(expected[name], refs[name]), 1e-4)

        # Build only the fixture's explicit PEFT wrapper/layout and use PEFT's
        # actual local from_pretrained loader. AXL output remains unchanged;
        # no assertion that its original folder is directly PEFT-loadable.
        peer = self.root / "peft-local"
        peer.mkdir()
        LoraConfig(r=manifest["rank"], lora_alpha=manifest["alpha"], lora_dropout=0.0,
                   bias="none", target_modules=list(TARGETS.values()), task_type=TaskType.CAUSAL_LM,
                   inference_mode=True).save_pretrained(str(peer))
        save_file(peft_tensors, str(peer / "adapter_model.safetensors"), metadata={"format": "pt"})
        loaded = PeftModel.from_pretrained(model, str(peer), is_trainable=False, local_files_only=True).eval()
        layers = {name: layer for name, layer in loaded.get_base_model().named_modules()
                  if isinstance(layer, LoraLayer)}
        self.assertEqual(set(layers), set(TARGETS.values()))
        for path, name in TARGETS.items():
            layer = layers[name]
            self.assertEqual(layer.scaling["default"], 2)
            self.assertEqual(layer.r["default"], 4)
            for factor in ("A", "B"):
                actual = getattr(layer, "lora_" + factor)["default"].weight
                self.assertTrue(torch.equal(actual, external[manifest["targets"][path][factor]["key"]]))
        results = {}
        with torch.no_grad():
            for name, ids in inputs.items():
                actual = loaded(input_ids=ids, use_cache=False).logits.detach().clone()
                close(actual, expected[name])
                close(actual - base[name], expected[name] - refs[name])
                self.assertGreater(maximum(actual, base[name]), 1e-4)
                with loaded.disable_adapter():
                    disabled = loaded(input_ids=ids, use_cache=False).logits
                    self.assertTrue(torch.equal(disabled, base[name]))
                restored = loaded(input_ids=ids, use_cache=False).logits
                self.assertTrue(torch.equal(restored, actual))
                results[name] = dict(tokens=ids.numel(), logits=actual.numel(),
                    baseline_max_abs=maximum(base[name], refs[name]),
                    enabled_max_abs=maximum(actual, expected[name]),
                    delta_max_abs=maximum(actual-base[name], expected[name]-refs[name]),
                    enabled_delta_max_abs=maximum(actual, base[name]), disabled_exact=True, reenabled_exact=True)
        base_state = loaded.get_base_model().model.state_dict()
        for key, value in original.items():
            full_name = "model." + key.removesuffix(".weight")
            key_in_peer = key.removesuffix(".weight") + ".base_layer.weight" if full_name in layers else key
            self.assertTrue(torch.equal(base_state[key_in_peer], value), msg=key)
        self.assertEqual(model.lm_head.weight.data_ptr(), model.model.embed_tokens.weight.data_ptr())
        self.assertEqual(saved_inputs, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in saved_inputs})
        self.assertFalse((folder / "unopened-test.json").exists())
        print(json.dumps(dict(scope="Reduced-width synthetic 32-block Qwen CPU, actual Transformers and PEFT local loader",
            environment=dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                             safetensors=safetensors.__version__, numpy=numpy.__version__),
            selected_step=report["selected_step"], training_step=report["training_step"],
            selected_digest=manifest["selected_factors_digest"], base_inventory_digest=manifest["base_inventory_digest"],
            exact_target_count=len(layers), exact_loaded_factors=10, unchanged_base_tensors=len(original),
            target_map=TARGETS, results=results, base_unchanged=True, artifact_inputs_unchanged=True,
            heldout_unopened=True, peft_native_folder_is_test_only=True, actual_pretrained_weights=False,
            device_fit_verified=False, cache_and_tokenizer_not_qualified=True)))
