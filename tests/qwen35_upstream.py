"""Independent Hugging Face reference for the reduced-width Qwen3.5 CPU fixture."""
import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

ROOT = Path(__file__).resolve().parents[1] / "examples/qwen35-text/tiny"
PREFIX = "model.language_model."
WEIGHTS = "tiny.safetensors"
GOLD = "upstream.safetensors"
GRADS = {
    "embedding": "model.embed_tokens.weight",
    "delta": "model.layers.0.linear_attn.in_proj_qkv.weight",
    "query": "model.layers.3.self_attn.q_proj.weight",
}


def reference(model):
    outputs = {}
    for name, ids in json.loads((ROOT / "probes.json").read_bytes()).items():
        layers = []
        hooks = [layer.register_forward_hook(lambda mod, args, out: layers.append(out.detach()))
                 for layer in model.model.layers]
        try:
            with torch.set_grad_enabled(name == "batch"):
                logits = model(input_ids=torch.tensor(ids), use_cache=False).logits
                if name == "batch":
                    params = dict(model.named_parameters())
                    grads = torch.autograd.grad(logits.square().sum(), [params[k] for k in GRADS.values()])
                    outputs.update({"grad." + k: g for k, g in zip(GRADS, grads)})
            outputs[name + ".layers"] = torch.stack(layers)
            outputs[name + ".logits"] = logits.detach()
        finally:
            for hook in hooks:
                hook.remove()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", type=Path, help="Create fixture assets in a new directory.")
    args = parser.parse_args()
    if transformers.__version__ != "5.3.0":
        parser.error("Use transformers==5.3.0 for this versioned reference.")
    torch.set_num_threads(1)
    torch.manual_seed(3504)
    cfg = Qwen3_5TextConfig(**json.loads((ROOT / "config.json").read_bytes())["text_config"])
    cfg._attn_implementation = "eager"
    model = Qwen3_5ForCausalLM(cfg).cpu().float().eval()
    if args.generate:
        args.generate.mkdir(parents=True, exist_ok=False)
        # Exercise learned offset norms, including non-uniform values.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "norm" in name:
                    param.add_(torch.randn_like(param) * 0.05)
        weights = {PREFIX + k: v.detach().contiguous() for k, v in model.model.state_dict().items()}
        weights["model.visual.fixture_only"] = torch.ones(1)
        weights["mtp.fixture_only"] = torch.zeros(1)
        save_file(weights, str(args.generate / WEIGHTS))
        index = {"weight_map": {k: WEIGHTS for k in sorted(weights)}}
        (args.generate / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        save_file(reference(model), str(args.generate / GOLD))
        return
    weights = load_file(str(ROOT / WEIGHTS))
    model.model.load_state_dict({k.removeprefix(PREFIX): v for k, v in weights.items() if k.startswith(PREFIX)}, strict=True)
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise AssertionError("The reference output head must share the embedding.")
    actual, expected = reference(model), load_file(str(ROOT / GOLD))
    assert actual.keys() == expected.keys()
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], atol=1e-6, rtol=1e-5, msg=lambda s: key + " " + s)
    print(f"Verified {len(actual)} reference arrays with Transformers {transformers.__version__} on CPU.")


if __name__ == "__main__":
    main()

