"""Selected artifact identity and separate holdout scoring via the public CLI."""
import json
import unittest

from axl.cli import digest
from axl.dataset import load, save
import test_bounded_loss_runtime as fixture
from test_qwen35_lora import cli


class SelectedHoldoutTests(unittest.TestCase):
    setUp = fixture.BoundedLossRuntimeTests.setUp
    larger_splits = fixture.BoundedLossRuntimeTests.larger_splits
    build = fixture.BoundedLossRuntimeTests.build
    compare = fixture.BoundedLossRuntimeTests.compare
    reject = fixture.BoundedLossRuntimeTests.reject

    def test_selected_packed_adapter_dense_and_bounded_holdout(self):
        self.larger_splits()
        folder = self.root / "lora-fixture"
        manifest = folder / "dataset.json"
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), test="test.json")))
        self.src.write_text(self.src.read_text().replace("batch_size 2 epochs 2",
            "select min loss min_delta 1 patience 1\n    batch_size 2 epochs 2"))
        test = folder / "test.json"
        raw = dict(ids=["held-0", "held-1", "held-2"], inputs=dict(
            tokens=[[5,14,16,32,8,6], [6,9,1,10,2,3], [36,37,38,39,40,41]],
            targets=[[-99]*6, [-99]*6, [37,38,-99,40,41,42]],
            mask=[[0]*6,[0]*6,[1,1,0,1,1,1]]))
        test.write_text(json.dumps(raw))
        base = self.root / "base.axlw"
        cli("import-weights", self.src, "--out", base)
        original = base.read_bytes()
        report = self.build("selected", "--bounded-eval-examples", 2)
        self.assertEqual((report["step"], report["model_step"]), (6,3))
        adapter, checkpoint = self.root/"selected.json", self.root/"selected.ck"
        payload, state = load(adapter,"axl-adapter-1"), load(checkpoint,"axl-fit-1")
        self.assertEqual(payload["factors"],state["selection"]["weights"])
        self.assertNotEqual(payload["factors"],state["parameters"])
        stale = self.root/"stale.json"
        # A valid same-base artifact containing the actual later optimizer state.
        save(stale,"axl-adapter-1",dict(payload,step=state["step"],factors=state["parameters"]))
        flags = ("score-adapter",self.src,"--recipe","adapt","--model",base,
                 "--checkpoint",checkpoint)
        request = (*flags,"--adapter",adapter)
        tiled = ("--bounded-loss-rows",3,"--bounded-eval-examples",2)
        dense = cli(*request)
        bounded = cli(*request,*tiled)
        tiled_whole = cli(*request,"--bounded-loss-rows",3)
        for row in (dense,bounded,tiled_whole):
            self.assertEqual(row["artifact_scope"],"checkpoint-selected")
            self.assertEqual(row["selected_step"],3)
            self.assertEqual(row["training_step"],6)
            self.assertEqual(row["adapter_digest"],digest(payload))
            self.assertEqual(row["selected_factors_digest"],digest(state["selection"]["weights"]))
            self.assertEqual(row["checkpoint_digest"],digest(state))
            self.assertEqual(row["base_content_sha256"],payload["base_content_sha256"])
            self.assertEqual(row["data_digest"],digest(raw))
            self.assertEqual(row["validation_digest"],report["validation_digest"])
            self.assertEqual(row["active_tokens"],5)
            self.assertEqual(row["rows"],3)
        self.compare(dense["loss"],bounded["loss"])
        self.compare(dense["loss"],tiled_whole["loss"])
        self.assertEqual(tiled_whole["loss_tiles"]["holdout"],bounded["loss_tiles"]["holdout"])
        self.assertNotIn("eval_batches",tiled_whole)
        self.assertNotIn("loss_tiles",dense)
        self.assertEqual(bounded["loss_tiles"]["holdout"],dict(calls=6,max_tile_rows=3,projected_rows=18))
        self.assertEqual(bounded["eval_batches"]["holdout"],dict(calls=2,max_examples=2,examples=3))
        inputs = self.root/"tokens.json"
        inputs.write_text(json.dumps({"tokens":[[5,14,16,32,8,6]]}))
        compatible = cli("predict",self.src,"--entry","QwenText.forward","--model",base,
                         "--adapter",stale,"--inputs",inputs)
        self.assertEqual(compatible["adapter_digest"],digest(load(stale,"axl-adapter-1")))
        self.reject(*flags,"--adapter",stale,*tiled,code="E-HOLDOUT-IDENTITY")
        # Even changing only the stale step to the right step cannot pass.
        save(stale,"axl-adapter-1",dict(payload,factors=state["parameters"]))
        self.reject(*flags,"--adapter",stale,*tiled,code="E-HOLDOUT-IDENTITY")
        # A selected checkpoint from a paused run is not a final selection.
        self.build("paused","--bounded-eval-examples",2,"--max-steps",3)
        self.reject("score-adapter",self.src,"--recipe","adapt","--model",base,
                    "--checkpoint",self.root/"paused.ck","--adapter",self.root/"paused.json",
                    *tiled,code="E-HOLDOUT-IDENTITY")
        # Change only test labels. A new training run must produce identical artifacts.
        raw["inputs"]["targets"][2][0:2] = [2,3]
        test.write_text(json.dumps(raw))
        self.build("repeat","--bounded-eval-examples",2)
        self.assertEqual(adapter.read_bytes(),(self.root/"repeat.json").read_bytes())
        self.assertEqual(checkpoint.read_bytes(),(self.root/"repeat.ck").read_bytes())
        changed = cli(*request,*tiled)
        self.assertNotEqual(changed["data_digest"],bounded["data_digest"])
        self.assertNotEqual(changed["loss"],bounded["loss"])
        self.assertEqual(changed["adapter_digest"],bounded["adapter_digest"])
        # A changed training split is not the checkpoint's original split.
        train = folder/"train.json"
        old = train.read_text()
        edited = json.loads(old)
        edited["inputs"]["targets"][0][0] = 8
        train.write_text(json.dumps(edited))
        self.reject(*request,*tiled,code="E-HOLDOUT-IDENTITY")
        train.write_text(old)
        # Test overlap must fail even if the example is entirely masked.
        raw["ids"][0] = "train-0"
        test.write_text(json.dumps(raw))
        self.reject(*request,*tiled,code="E-SPLIT")
        raw["ids"][0] = "held-0"
        mask = raw["inputs"]["mask"]
        mask[2][0]=2
        test.write_text(json.dumps(raw))
        self.reject(*request,*tiled,code="E-MASK")
        mask[2][0]=1
        raw["inputs"]["targets"][2][0]=99
        test.write_text(json.dumps(raw))
        self.reject(*request,*tiled,code="E-INDEX")
        raw["inputs"]["mask"]=[[0]*6]*3
        test.write_text(json.dumps(raw))
        self.reject(*request,*tiled,code="E-EMPTY")
        self.assertEqual(original,base.read_bytes())
        print(json.dumps(dict(dense=dense,tiled_whole=tiled_whole,bounded=bounded,changed_test=changed,
                              unchanged_training=True,stale_rejected=True,base_unchanged=True)))

    def test_example_limit_requires_tiled_loss(self):
        self.reject("score-adapter",self.src,"--recipe","adapt","--model",self.root/"base.axlw",
                    "--checkpoint",self.root/"selected.ck","--adapter",self.root/"selected.json",
                    "--bounded-eval-examples",2,code="E-EVAL-GATE")
