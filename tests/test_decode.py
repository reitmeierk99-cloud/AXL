"""Incremental generation, AXL declarations, cache isolation and failure behavior."""
from pathlib import Path
import shutil
import tempfile
import unittest

from axl.cli import command, environment, options
from axl.compiler import Reader
from axl.dataset import bind_model_payload, load
from axl.decode import DecodeSession
from axl.ir import Fault
from axl.runtime import execution_precision

EX = Path(__file__).resolve().parents[1] / "examples"


def cli(*args):
    return command(options(list(map(str, args))))


class DecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "text.axl"
        shutil.copytree(EX / "qwen35-text/tiny", self.root, dirs_exist_ok=True)
        shutil.copy(EX / "qwen35-text/text.axl", self.src)
        self.model = self.root / "model.json"
        cli("import-weights", self.src, "--out", self.model)

    def test_chunk_boundaries_batch_and_independent_sessions(self):
        reader = Reader(self.src.read_text(), self.src)
        program = reader.compile()
        fn = program["QwenText.forward"]
        with execution_precision("f32"):
            t, env = environment()
            args, _, _ = bind_model_payload(load(self.model, "axl-model-2"), {"tokens": [[2],[3]]}, reader, fn, t, env)
            def session(mode):
                return DecodeSession(program, fn, args, t, reader, mode)
            pairs = [(session("incremental"), session("full")) for _ in range(2)]
            for start, width in [(0, 2), (2, 1), (3, 5), (8, 1)]:
                for i, (cached, full) in enumerate(pairs):
                    tokens = (t.arange(2*width).reshape(2, width) + start + 11*i) % 43
                    t.testing.assert_close(cached.push(tokens), full.push(tokens), rtol=1e-5, atol=2e-6)
                    self.assertEqual(cached.cache.position, start + width)
            with self.assertRaises(Fault):
                pairs[0][0].push(t.tensor([[500], [0]]))
            with self.assertRaisesRegex(Fault, "fresh session"):
                pairs[0][0].push(t.tensor([[0], [1]]))

    def test_cli_raw_ids(self):
        inputs = self.root / "prompt.json"
        inputs.write_text('{"tokens":[[7,8,9]]}')
        def decode(count, *options):
            return cli("decode", self.src, "--entry", "QwenText.forward", "--model", self.model,
                       "--inputs", inputs, "--max-new-tokens", count, *options)
        result = decode(4)
        ids = result["generated_ids"]
        self.assertEqual(len(ids), 4)
        self.assertEqual(ids, decode(4, "--cache", "full")["generated_ids"])
        self.assertEqual(decode(4, "--eos", ids[0])["stop_reason"], "eos")
        self.assertEqual(decode(0)["generated_ids"], [])
        with self.assertRaises(Fault):
            decode(-1)

    def test_declared_text_policy_and_unsupported_graph(self):
        folder = self.root / "hybrid"
        shutil.copytree(EX / "hybrid13", folder)
        path = folder / "hybrid.axl"
        src = path.read_text().replace("strategy greedy", "strategy greedy cache incremental")
        path.write_text(src)
        model = folder / "base.axlw"
        cli("import-weights", path, "--out", model)
        def generate(*options):
            return cli("generate", path, "--prompt", "hello", "--model", model, "--trace", *options)
        for opts in [(), ("--strategy", "sample", "--seed", 14, "--top-k", 3)]:
            cached, full = generate(*opts), generate(*opts, "--cache", "full")
            self.assertEqual(cached["generated_ids"], full["generated_ids"])
            self.assertEqual(cached["stop_reason"], full["stop_reason"])
            self.assertEqual(cached["policy"]["cache"], "incremental")
        path.write_text(src.replace("let x = embedding(tokens,p.embed)", "let x = cumsum_time(embedding(tokens,p.embed))"))
        with self.assertRaises(Fault) as failed:
            cli("check", path)
        self.assertEqual(failed.exception.data["code"], "E-CACHE-GRAPH")

