"""32-layer text graph, official key inventory and offline upstream numerical parity."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

from axl.cli import command, environment, options
from axl.compiler import Reader
from axl.dataset import bind_model_payload, load
from axl.ir import Fault
from axl.runtime import execute, execution_precision
from axl.safeweights import Catalog
from axl.weight_import import parameter_types

EX = Path(__file__).resolve().parents[1] / "examples/qwen35-text"
ENTRY = "QwenText.forward"
PREFIX = "model.language_model."


def cli(*args):
    return command(options(list(map(str, args))))


def compile_model(path):
    reader = Reader(path.read_text(encoding="utf-8"), path)
    return reader, reader.compile()[ENTRY]


class QwenTextParity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "text.axl"
        shutil.copyfile(EX / "text.axl", self.source)
        for path in (EX / "tiny").iterdir():
            if path.is_file():
                shutil.copyfile(path, self.folder / path.name)

    def test_full_index_and_schedule(self):
        reader, fn = compile_model(EX / "text.axl")
        cfg = json.loads((EX / "config.json").read_bytes())["text_config"]
        blocks = {"LinearBlock.forward": "linear_attention", "FullBlock.forward": "full_attention"}
        schedule = [blocks[i.op] for i in fn.code if i.op in blocks]
        self.assertEqual(schedule, cfg["layer_types"])
        raw = (EX / "model.safetensors.index.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d")
        index = json.loads(raw)["weight_map"]
        expected = {k for k in index if k.startswith(PREFIX)}
        self.assertEqual(expected, {b.source for b in reader.weight_imports["pretrained"].bindings})
        self.assertEqual(len(expected), 426)
        self.assertEqual(sum(math.prod(s) for s in parameter_types(fn).values()), 4_205_751_296)
        print(json.dumps({"full_layers": len(schedule), "mapped_text_tensors": len(expected),
                          "text_parameters": sum(math.prod(s) for s in parameter_types(fn).values())}))

    def test_text_namespace_is_strict(self):
        plan = cli("import-weights", self.source, "--plan")
        self.assertEqual((plan["external_keys"], plan["excluded_keys"]), (426, 2))
        # Replace a declared external key with a plausible typo. Both sides of the mismatch matter.
        source = self.source.read_text().replace("embed_tokens.weight", "embed_token.weight")
        self.source.write_text(source)
        with self.assertRaises(Fault) as error:
            cli("import-weights", self.source, "--plan")
        self.assertEqual(error.exception.data["code"], "E-WEIGHTS-KEYS")
        self.assertIn(PREFIX + "embed_token.weight", error.exception.data["missing"])
        self.assertIn(PREFIX + "embed_tokens.weight", error.exception.data["unexpected"])

    def test_incremental_logits_against_stored_transformers(self):
        from axl.decode import DecodeSession
        reader, fn = compile_model(self.source)
        path = self.folder / "tiny.axlw"
        cli("import-weights",self.source,"--out",path)
        saved = load(path,"axl-model-2")
        ids = json.loads((self.folder/"probes.json").read_bytes())["chunk_boundary"]
        with execution_precision(reader.precision):
            torch,env = environment()
            args,_,_ = bind_model_payload(saved,{"tokens":ids},reader,fn,torch,env)
            session = DecodeSession(reader.functions,fn,args,torch,reader,"incremental")
            tokens = torch.tensor(ids)
            outputs = [session.push(tokens[:,:8])]
            for i in range(8,tokens.shape[1]):
                outputs.append(session.push(tokens[:,i:i+1]))
            actual = torch.cat(outputs,1)
            gold,_ = Catalog(self.folder/"upstream.safetensors",False).load("chunk_boundary.logits",torch)
            torch.testing.assert_close(actual,gold,atol=2e-6,rtol=1e-5)
            torch.testing.assert_close(actual.argmax(-1),gold.argmax(-1))
            print(json.dumps(dict(cached_upstream_ids=tokens.numel(),cached_upstream_max_logit_error=
                                  (actual-gold).abs().max().item())))

    def test_upstream_layers_logits_tokens_and_gradients(self):
        reader, fn = compile_model(self.source)
        path = self.folder / "tiny.axlw"
        cli("import-weights", self.source, "--out", path)
        saved = load(path, "axl-model-2")
        gold = Catalog(self.folder / "upstream.safetensors", False)
        with execution_precision(reader.precision):
            torch, env = environment()
            for name, ids in json.loads((self.folder / "probes.json").read_bytes()).items():
                with self.subTest(probe=name), torch.set_grad_enabled(name == "batch"):
                    args, leaves, _ = bind_model_payload(saved, {"tokens": ids}, reader, fn, torch, env)
                    chosen = ["p.embed", "p.l0.qkv", "p.l3.q"]
                    if name == "batch":
                        for key in chosen:
                            leaves[key].requires_grad_()
                    layers = []
                    def trace(function, slot, ins, value):
                        if function is fn and ins.op in ("FullBlock.forward", "LinearBlock.forward"):
                            layers.append(value.detach())
                    logits = execute(reader.functions, fn, args, torch, reader, trace=trace)
                    def compare(key, actual, atol=2e-6):
                        expected, _ = gold.load(key, torch)
                        torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-5,
                                                   msg=lambda s: key + " " + s)
                        return (actual.detach() - expected).abs().max().item()
                    layer_error = compare(name + ".layers", torch.stack(layers))
                    logit_error = compare(name + ".logits", logits)
                    expected_logits, _ = gold.load(name + ".logits", torch)
                    torch.testing.assert_close(logits.argmax(-1), expected_logits.argmax(-1))
                    report = dict(probe=name, layer_max_abs=layer_error, logit_max_abs=logit_error,
                                  greedy_matches=logits.shape[0]*logits.shape[1], logits=logits.numel())
                    if name == "batch":
                        grads = torch.autograd.grad(logits.square().sum(), [leaves[k] for k in chosen])
                        report["gradient_max_abs"] = [compare("grad." + k, g, atol=2e-5) for k, g in
                                                       zip(("embedding", "delta", "query"), (grads[0], grads[1].T, grads[2].T))]
                    print(json.dumps(report))

