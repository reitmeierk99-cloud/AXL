"""Public packed bounded merge and independent reference, not a GPU test."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import unittest

import test_mixed_recipe as fixture
from test_qwen35_lora import cli


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in
                        ("transformers", "safetensors", "numpy")),
                     "install the pinned optional qwen-reference dependencies")
class MergedQwenQualification(unittest.TestCase):
    setUp = fixture.MixedRecipeTests.setUp
    prepare = fixture.MixedRecipeTests.prepare
    build = fixture.MixedRecipeTests.build
    reject = fixture.MixedRecipeTests.reject

    def test_selected_bounded_merge_fresh_loader_and_axl_reimport(self):
        import numpy
        import safetensors
        import torch
        import transformers
        from safetensors.torch import load_file, save_file
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from axl.cli import digest
        from axl.dataset import load
        from axl.weight_store import read_store
        from verification.merged_qwen_gate import stream_selected_merge

        self.assertEqual((transformers.__version__, safetensors.__version__, numpy.__version__),
                         ("5.3.0", "0.8.0", "2.5.5"))
        torch.set_num_threads(1)
        self.prepare()
        folder = self.root / "lora-fixture"
        dataset = folder / "dataset.json"
        dataset.write_text(json.dumps(dict(json.loads(dataset.read_text()), test="unopened-test.json")))
        # Import from two real indexed source shards. The merged exporter must
        # use only checked packed base bytes, not re-open those external shards.
        from axl.safeweights import Catalog, write_shard
        weights = self.root/"mixed.safetensors"
        original = Catalog(weights, False)
        groups = [{}, {}]
        for i, (key, (_, _, desc)) in enumerate(sorted(original.entries.items())):
            groups[i % 2][key] = (desc["shape"], desc["dtype"], original.raw(key))
        index = self.root/"model.safetensors.index.json"
        shards = []
        for i, group in enumerate(groups):
            shard = self.root/f"input-{i}.safetensors"
            write_shard(shard, group)
            shards.append(shard)
        index.write_text(json.dumps({"weight_map": {key: shard.name
            for group, shard in zip(groups, shards) for key in group}}))
        cli("import-weights", self.src, "--out", self.base)
        trained = self.build("merge")
        adapter, checkpoint = self.root/"merge.json", self.root/"merge.ck"
        state, chosen = load(checkpoint,"axl-fit-1"), load(adapter,"axl-adapter-1")
        self.assertEqual((trained["step"], trained["model_step"]), (6,3))
        self.assertEqual(chosen["factors"], state["selection"]["weights"])
        self.assertNotEqual(chosen["factors"], state["parameters"])
        exported = self.root/"selected"
        cli("export-adapter", self.src, "--recipe","adapt","--model",self.base,
            "--checkpoint",checkpoint,"--adapter",adapter,"--mixed-storage",self.policy,"--out",exported)
        manifest = json.loads((exported/"adapter-manifest.json").read_text())
        inventory = read_store(self.base)["origin"]["inventory"]
        self.assertEqual(manifest["base_inventory_digest"], digest(inventory))
        selected_digest = digest(state["selection"]["weights"])
        self.assertEqual(manifest["selected_factors_digest"], selected_digest)
        weights = self.root/"mixed.safetensors"
        factors = exported/"adapter.safetensors"
        old = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in
               (self.src,self.base,weights,adapter,checkpoint,dataset,self.policy,factors,
                exported/"adapter-manifest.json",index,*shards)}
        reference=self.root/"reference.safetensors"
        stream_selected_merge(weights,factors,manifest,inventory,selected_digest,reference,
                                     tile_rows=3,copy_bytes=257)
        plan=self.root/"merge-map.json"
        mapping=dict(format="axl-merged-qwen-text-1",base_inventory_digest=digest(inventory),
            targets={k:"model."+v["base_weight"].removeprefix("model.language_model.").removesuffix(".weight")
                     for k,v in manifest["targets"].items()},tile_rows=3,copy_bytes=257)
        plan.write_text(json.dumps(mapping))
        args=("export-adapter",self.src,"--recipe","adapt","--model",self.base,
              "--checkpoint",checkpoint,"--adapter",adapter,"--mixed-storage",self.policy,
              "--merged-qwen-text",plan)
        merged_package=self.root/"public-merged"
        for shard in shards:
            shard.rename(shard.with_suffix(".offline"))
        try:
            public=cli(*args,"--out",merged_package)
        finally:
            for shard in shards:
                shard.with_suffix(".offline").rename(shard)
        merged_dir=merged_package/"merged"
        merged=merged_dir/"model.safetensors"
        report=json.loads((merged_package/"merged-manifest.json").read_text())
        self.assertEqual(public["merged_package"],report)
        self.assertEqual(report["selected_factors_digest"],selected_digest)
        self.assertEqual(report["base_inventory_digest"],digest(inventory))
        self.assertFalse(report["external_runtime_verified"])
        self.assertFalse(report["device_fit_verified"])
        self.assertEqual(report["source_shards"],2)
        self.assertEqual(report["sha256"],hashlib.sha256(merged.read_bytes()).hexdigest())
        self.assertEqual(merged.read_bytes(),reference.read_bytes())
        for name in ("adapter.safetensors","adapter-manifest.json"):
            self.assertEqual((merged_package/name).read_bytes(),(exported/name).read_bytes())
        wrong=dict(mapping["targets"])
        first=next(iter(wrong))
        wrong[first]="model.layers.2.self_attn.q_proj"
        for change in (dict(base_inventory_digest="0"*64),dict(tile_rows=0),
                       dict(targets={}),dict(targets=wrong),dict(copy_bytes=9*1024*1024)):
            plan.write_text(json.dumps(dict(mapping,**change)))
            self.reject(*args,"--out",self.root/"bad-package",code="E-ADAPTER-EXPORT")
            self.assertFalse((self.root/"bad-package").exists())
        plan.write_text(json.dumps(mapping))
        corrupted_base=self.root/"corrupt.axlw"
        store=bytearray(self.base.read_bytes())
        store[16]^=1
        corrupted_base.write_bytes(store)
        bad_args=tuple(corrupted_base if item==self.base else item for item in args)
        self.reject(*bad_args,"--out",self.root/"bad-package",code="E-WEIGHT-STORE")
        self.assertFalse((self.root/"bad-package").exists())
        self.reject(*args,"--out",merged_package,code="E-ARTIFACT")
        self.assertEqual(merged.read_bytes(),reference.read_bytes())
        self.assertEqual(report["tensor_count"],426)
        self.assertEqual(report["adapted_tensors"],5)
        self.assertEqual(report["untouched_tensors"],421)
        self.assertLessEqual(report["max_copy_bytes"],257)
        self.assertEqual(report["max_adapted_rows"],3)
        self.assertGreater(report["adapted_tiles"],5)

        raw=load_file(str(weights),device="cpu")
        fused=load_file(str(merged),device="cpu")
        ext=load_file(str(factors),device="cpu")
        prefix="model.language_model."
        changed={v["base_weight"]:v for v in manifest["targets"].values()}
        names={"model."+k.removeprefix(prefix) for k in raw}
        self.assertEqual(set(fused),names)
        self.assertIn("model.embed_tokens.weight",fused)
        self.assertNotIn("lm_head.weight",fused)
        for key, original in raw.items():
            out=fused["model."+key.removeprefix(prefix)]
            if key not in changed:
                self.assertEqual(out.dtype,original.dtype)
                self.assertTrue(torch.equal(out,original),msg=key)
                continue
            entry=changed[key]
            expected=original.float()+manifest["scale"]*(ext[entry["B"]["key"]]@ext[entry["A"]["key"]])
            self.assertEqual(out.dtype,torch.float32)
            torch.testing.assert_close(out,expected,atol=2e-7,rtol=2e-6)
            self.assertGreater((out-original.float()).abs().max().item(),0)
        with safetensors.safe_open(str(merged),framework="pt",device="cpu") as f:
            self.assertEqual(f.metadata(),{"format":"pt"})

        config=Qwen3_5TextConfig(**json.loads((self.root/"config.json").read_text())["text_config"])
        self.assertTrue(config.tie_word_embeddings)
        config.save_pretrained(merged_dir)
        model,info=Qwen3_5ForCausalLM.from_pretrained(str(merged_dir),local_files_only=True,
                     output_loading_info=True,dtype=torch.float32,attn_implementation="eager")
        model.eval()
        self.assertIs(model.get_input_embeddings().weight,model.get_output_embeddings().weight)
        for key in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"):
            self.assertFalse(info.get(key),msg=str(info))
        self.assertEqual(set(dict(model.named_parameters())),names)
        # Reimport the exact same merged bytes into a separate AXL source copy
        # (its conditional-generation config stays pinned; only key namespace
        # and input file change). Never overwrite the original recipe.
        reimport=self.root/"axl-reimport"
        reimport.mkdir()
        for name in ("config.json","dimensions.axl"):
            shutil.copyfile(self.root/name,reimport/name)
        shutil.copyfile(merged,reimport/"model.safetensors")
        src=reimport/"text.axl"
        src.write_text(self.src.read_text().replace("model.language_model.","model.")
                       .replace('source "model.safetensors.index.json" format safetensors_index',
                                'source "model.safetensors" format safetensors'))
        imported=reimport/"merged.axlw"
        cli("import-weights",src,"--out",imported)
        results={}
        with torch.no_grad():
            probes=json.loads((self.root/"probes.json").read_text())
            for name in ("batch","chunk_boundary"):
                rows=probes[name]
                inp=self.root/(name+".json")
                inp.write_text(json.dumps({"tokens":rows}))
                args=("predict",self.src,"--entry","QwenText.forward","--model",self.base,"--inputs",inp)
                baseline=torch.tensor(cli(*args)["result"])
                selected=torch.tensor(cli(*args,"--adapter",adapter)["result"])
                restored=torch.tensor(cli("predict",src,"--entry","QwenText.forward","--model",imported,
                                          "--inputs",inp)["result"])
                peer=model(input_ids=torch.tensor(rows),use_cache=False).logits
                for other in (restored,peer):
                    torch.testing.assert_close(other,selected,atol=2e-6,rtol=2e-5)
                    torch.testing.assert_close(other-baseline,selected-baseline,atol=2e-6,rtol=2e-5)
                self.assertGreater((peer-baseline).abs().max().item(),1e-4)
                results[name]={"tokens":sum(map(len,rows)),"logits":peer.numel(),
                    "axl_reimport_max_abs":(restored-selected).abs().max().item(),
                    "transformers_max_abs":(peer-selected).abs().max().item(),
                    "selected_effect_max_abs":(selected-baseline).abs().max().item()}

        # Check rejection before publishing: wrong selection, missing source
        # key, extra duplicate tied head, changed bytes, wrong factor data.
        errors=[]
        bad=self.root/"bad.safetensors"
        def reject(label,source=weights,factorfile=factors,expected=selected_digest,destination=bad):
            with self.assertRaises((ValueError,FileExistsError)):
                stream_selected_merge(source,factorfile,manifest,inventory,expected,destination,
                                      tile_rows=3,copy_bytes=257)
            if destination==bad:
                self.assertFalse(bad.exists())
            errors.append(label)
        reject("stale selected identity",expected="0"*64)
        missing=self.root/"missing.safetensors"
        save_file({k:v for k,v in raw.items() if k!=prefix+"embed_tokens.weight"},str(missing))
        reject("missing embedding",source=missing)
        duplicate=self.root/"duplicate.safetensors"
        save_file(dict(raw,**{"lm_head.weight":raw[prefix+"embed_tokens.weight"].clone()}),str(duplicate))
        reject("equal duplicate head",source=duplicate)
        corrupt=self.root/"changed.safetensors"
        corrupted=dict(raw)
        first=next(k for k in raw if k not in changed)
        corrupted[first]=raw[first].clone()
        corrupted[first].flatten()[0]+=1
        save_file(corrupted,str(corrupt))
        reject("changed source bytes",source=corrupt)
        bad_factors=self.root/"changed-factors.safetensors"
        altered=dict(ext)
        first_factor=next(iter(altered))
        altered[first_factor]=altered[first_factor].clone()
        altered[first_factor].flatten()[0]+=1
        save_file(altered,str(bad_factors))
        reject("changed factor file",factorfile=bad_factors)
        output_hash=hashlib.sha256(merged.read_bytes()).hexdigest()
        reject("existing output",destination=merged)
        self.assertEqual(output_hash,hashlib.sha256(merged.read_bytes()).hexdigest())
        self.assertEqual(old,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in old})
        self.assertFalse((folder/"unopened-test.json").exists())
        print(json.dumps(dict(scope="Synthetic reduced-width 32-block Qwen CPU, public packed merge and external reimport",
            environment=dict(torch=torch.__version__,transformers=transformers.__version__,
                             safetensors=safetensors.__version__,numpy=numpy.__version__),
            selected_step=3,training_step=6,selected_digest=selected_digest,
            base_inventory_digest=manifest["base_inventory_digest"],stream=report,
            probes=results,merged_sha256=output_hash,rejected=errors,
            actual_tied_parameter_identity=True,load_report_clean=True,source_unchanged=True,
            heldout_unopened=True,actual_pretrained_weights=False,device_fit_verified=False,
            public_rejected=["stale inventory","zero tile","missing targets","wrong target",
                "oversize copy","corrupt packed base","existing output"],
            ordinary_export_byte_identical=True,source_shards_unavailable_during_merge=True,
            independent_helper_byte_identical=True)))
