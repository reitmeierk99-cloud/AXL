import importlib.util
import json
from pathlib import Path
import unittest

from axl.cli import command,options
from axl.compiler import Reader
from axl.corpus import windows

HERE = Path(__file__).resolve().parents[1]/"examples/qwen35-tokenizer"

@unittest.skipUnless(importlib.util.find_spec("regex"),"install the qwen-text extra")
class VendorTextTests(unittest.TestCase):
    def test_pinned_vendor_vectors(self):
        result = command(options(["tokenize",str(HERE/"text.axl"),"--goldens",str(HERE/"goldens.json")]))
        self.assertEqual((result["cases"],result["tokens"]),(114,553))

    def test_no_synthetic_bos(self):
        p = HERE/"text.axl"
        reader = Reader(p.read_text(),p)
        reader.compile()
        spec = reader.text_specs["qwen"]
        cols = windows(["cafe\u0301"],8,spec)["inputs"]
        ids = spec.encode("café")
        self.assertEqual(cols["tokens"][0][:len(ids)],ids)
        self.assertEqual(cols["targets"][0][len(ids)-1],spec.eos)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"),"optional independent tokenizer oracle")
    def test_live_vendor_oracle(self):
        from tokenizers import Tokenizer
        model = Tokenizer.from_file(str(HERE/"tokenizer.json"))
        for row in json.loads((HERE/"goldens.json").read_text(encoding="utf-8"))["cases"]:
            model.encode_special_tokens = not row["special"]
            ids = model.encode(row["text"],add_special_tokens=False).ids
            self.assertEqual(ids,row["ids"])
            self.assertEqual(model.decode(ids,skip_special_tokens=False).encode().hex(),row["utf8_hex"])
