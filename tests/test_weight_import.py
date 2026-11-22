import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, digest, options
from axl.dataset import load
from axl.ir import Fault
from examples.external_tiny import TinyDecoder, batch, torch, trained_model

EX = Path(__file__).resolve().parents[1]/"examples"


def call(*args):
    return command(options(list(map(str,args))))


class WeightImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for name in ("import_tiny.axl","tiny_core.axl","external_tiny.pt","tiny.train.txt","tiny.validation.txt"):
            shutil.copyfile(EX/name,self.folder/name)
        self.source = self.folder/"import_tiny.axl"
        self.external = self.folder/"external_tiny.pt"
        self.native = self.folder/"tiny.imported.model.json"
        torch.set_num_threads(1)

    def convert(self):
        return call("import-weights",self.source,"--case","external","--out",self.native)

    def reference(self):
        model = TinyDecoder().double()
        model.load_state_dict(torch.load(self.external,map_location="cpu",weights_only=True))
        return model

    def predict(self,rows):
        inputs = self.folder/"inputs.json"
        inputs.write_text(json.dumps(dict(tokens=rows)))
        output = call("predict",self.source,"--entry","Tiny.forward","--inputs",inputs,"--model",self.native)
        return torch.tensor(output["result"],dtype=torch.float64)

    def test_reproducible_import_and_all_logits(self):
        receipt = self.convert()
        raw = self.native.read_bytes()
        self.assertEqual(raw,(EX/self.native.name).read_bytes())
        self.convert()
        self.assertEqual(raw,self.native.read_bytes())
        payload = load(self.native,"axl-model-2")
        self.assertEqual(receipt["file_sha256"],hashlib.sha256(self.external.read_bytes()).hexdigest())
        self.assertEqual(payload["origin"]["file_sha256"],receipt["file_sha256"])
        self.assertEqual((receipt["tensors"],payload["step"]),(11,0))
        reference = self.reference()
        rebuilt = trained_model()
        # The producer samples its initial embedding in f32 before promoting to f64.
        # Replay the pinned Windows producer there, and require exact same-host replay elsewhere.
        replay = reference if sys.platform=="win32" else trained_model()
        for key,value in rebuilt.state_dict().items():
            self.assertTrue(torch.equal(value,replay.state_dict()[key]))
        maximum = 0.
        count = 0
        for rows in ([[256]],[[256,65,66,65,66],[256,67,68,67,68]],
                     [[256,*"caf\u00e9 \U0001f600".encode("utf-8")]],[[256,*range(15)]]):
            gold = reference(torch.tensor(rows)).detach()
            actual = self.predict(rows)
            torch.testing.assert_close(actual,gold,atol=1e-12,rtol=1e-12)
            self.assertTrue(torch.equal(actual.argmax(-1),gold.argmax(-1)))
            maximum = max(maximum,(actual-gold).abs().max().item())
            count += actual.numel()
        print(json.dumps(dict(import_logits=count,max_logit_error=maximum)))

    def test_import_to_native_training_update(self):
        self.convert()
        before = self.native.read_bytes()
        model = self.reference()
        inputs,targets = batch(["BAB","CDC"],16)
        optimizer = torch.optim.SGD(model.parameters(),lr=.01)
        gold = torch.nn.functional.cross_entropy(model(inputs).flatten(0,1),targets.flatten())
        raw = dict(tokens=inputs.tolist(),targets=targets.masked_fill(targets==-100,258).tolist(),
                   mask=(targets!=-100).long().tolist())
        fixture = self.folder/"batch.json"
        fixture.write_text(json.dumps(raw))
        loss = call("predict",self.source,"--entry","loss","--inputs",fixture,"--model",self.native)["result"]
        self.assertAlmostEqual(loss,gold.item(),places=12)
        gold.backward()
        optimizer.step()
        child = self.folder/"adapted.json"
        result = call("build",self.source,"--recipe","adapt","--model-out",child)
        self.assertEqual(result["step"],1)
        self.assertEqual(self.native.read_bytes(),before)
        parent = load(self.native,"axl-model-2")
        after = load(child,"axl-model-2")
        self.assertEqual(after["lineage"]["parent_digest"],digest(parent))
        self.assertEqual(after["text_contract"],parent["text_contract"])
        maximum = 0.
        for b in parent["origin"]["mapping"]:
            node = after["parameters"]
            for field in b["target"].split("."):
                node = node[field]
            value = torch.tensor(node["data"],dtype=torch.float64).reshape(node["shape"])
            expected = model.state_dict()[b["source"]]
            if b["transform"]=="transpose":
                expected = expected.T
            torch.testing.assert_close(value,expected,rtol=1e-12,atol=1e-12)
            maximum = max(maximum,(value-expected).abs().max().item())
        print(json.dumps(dict(import_loss=loss,loss_error=abs(loss-gold.item()),compared_weights=11,
                              max_update_error=maximum)))

    def test_autoregressive_parity(self):
        self.convert()
        self.assertTrue(call("test",self.source,"--case","imported_prefix")["passed"])
        model = self.reference()
        decisions = 0
        for prompt in ("AB","CD","BA","DC",""):
            history = [256,*prompt.encode("utf-8")]
            generated = []
            for _ in range(8):
                logits = model(torch.tensor([history]))[0,-1].detach().clone()
                logits[[256,258]] = -float("inf")
                token = logits.argmax().item()
                generated.append(token)
                if token==257:
                    break
                history.append(token)
            actual = call("generate",self.source,"--prompt",prompt)
            self.assertEqual(actual["generated_ids"],generated)
            self.assertEqual(actual["stop_reason"],"eos" if generated[-1]==257 else "max_new_tokens")
            decisions += len(generated)
        print(json.dumps(dict(import_generation_prompts=5,matching_decisions=decisions)))

    def test_square_transpose_affects_behavior(self):
        source = self.source.read_text()
        self.source.write_text(source.replace('"block.query.weight" transpose','"block.query.weight"'))
        self.convert()
        rows = [[256,65,66,65]]
        gold = self.reference()(torch.tensor(rows)).detach()
        self.assertGreater((self.predict(rows)-gold).abs().max().item(),1e-4)

    def test_bad_files_fail_atomically(self):
        self.convert()
        previous = self.native.read_bytes()
        state = torch.load(self.external,map_location="cpu",weights_only=True)
        invalid = dict(state)
        del invalid["token.weight"]
        corrupted = state["readout.weight"].clone()
        corrupted[0,0] = float("nan")
        for case,code in [(invalid,"E-WEIGHTS-KEYS"),(dict(state,unused=torch.ones(1)),"E-WEIGHTS-KEYS"),
                          (dict(state,**{"block.key.weight":state["block.query.weight"]}),"E-WEIGHTS-ALIAS"),
                          (dict(state,**{"token.weight":state["token.weight"].float()}),"E-WEIGHTS-DTYPE"),
                          (dict(state,**{"block.up.weight":state["block.up.weight"].T}),"E-WEIGHTS-SHAPE"),
                          (dict(state,**{"readout.weight":corrupted}),"E-WEIGHTS-VALUE")]:
            with self.subTest(code=code):
                torch.save(case,self.external)
                with self.assertRaises(Fault) as exc:
                    self.convert()
                self.assertEqual(exc.exception.data["code"],code)
                self.assertEqual(self.native.read_bytes(),previous)
        self.external.write_bytes(b"invalid checkpoint")
        with self.assertRaises(Fault) as exc:
            self.convert()
        self.assertEqual(exc.exception.data["code"],"E-WEIGHTS-FORMAT")
        self.assertEqual(self.native.read_bytes(),previous)

    def test_bad_mappings_and_output_paths(self):
        source = self.source.read_text()
        for old,new in [('map p.pos = "position.weight"',''),("map p.pos","map p.embed"),
                        ('"position.weight"','"token.weight"'),("map p.pos","map p.typo"),
                        ('"block.norm.weight"','"block.norm.weight" transpose')]:
            self.source.write_text(source.replace(old,new))
            with self.subTest(new=new),self.assertRaises(Fault) as exc:
                call("check",self.source)
            self.assertEqual(exc.exception.data["code"],"E-WEIGHTS")
        self.source.write_text(source)
        for target in (self.source,self.external):
            original = target.read_bytes()
            with self.assertRaises(Fault) as exc:
                call("import-weights",self.source,"--out",target)
            self.assertEqual(exc.exception.data["code"],"E-ARTIFACT")
            self.assertEqual(target.read_bytes(),original)
