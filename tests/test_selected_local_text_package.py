"""A text-input local runtime test of the selected reduced Qwen export."""
import hashlib
import importlib.util
import json
import unittest

import test_mixed_recipe as fixture
from test_qwen35_lora import cli


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in
                        ('transformers','safetensors','numpy','tokenizers')),
                     'install the pinned optional qwen-reference dependencies')
class LocalTextPackageTests(unittest.TestCase):
    setUp = fixture.MixedRecipeTests.setUp
    prepare = fixture.MixedRecipeTests.prepare
    build = fixture.MixedRecipeTests.build
    reject = fixture.MixedRecipeTests.reject

    def test_selected_package_with_pinned_text_assets_and_cached_generation(self):
        import torch
        import tokenizers
        import transformers
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (AutoTokenizer, PreTrainedTokenizerFast,
                                  Qwen3_5ForCausalLM, GenerationConfig)
        from copy import deepcopy
        from axl.cli import digest
        from axl.dataset import load
        from axl.weight_store import read_store

        self.assertEqual((transformers.__version__,tokenizers.__version__),('5.3.0','0.22.2'))
        torch.set_num_threads(1)
        self.prepare()
        self.build('local-text')
        adapter, checkpoint = self.root/'local-text.json', self.root/'local-text.ck'
        state=load(checkpoint,'axl-fit-1')
        self.assertEqual(state['selection']['best']['step'],3)
        inventory=read_store(self.base)['origin']['inventory']
        source_config=self.root/'config.json'
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        vocab={'[PAD]':0,'[UNK]':1,'[EOS]':2,**{f't{i}':i for i in range(3,43)}}
        raw=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
        raw.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
        tok=PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='[PAD]',
                                     unk_token='[UNK]',eos_token='[EOS]',model_max_length=256)
        tok.save_pretrained(self.root)
        assets={name:sha(self.root/name) for name in ('tokenizer.json','tokenizer_config.json')}
        target_names={
            'p.l0.qkv':'model.layers.0.linear_attn.in_proj_qkv',
            **{f'p.l{i}.{p}':f'model.layers.{i}.self_attn.{p}_proj'
               for i in (3,31) for p in ('q','v')}}
        plan=dict(format='axl-merged-qwen-text-1',base_inventory_digest=digest(inventory),
                  targets=target_names,tile_rows=3,copy_bytes=257,
                  local_text_assets=dict(source_config_sha256=sha(source_config),**assets))
        map_path=self.root/'merge-map.json'
        map_path.write_text(json.dumps(plan))
        original={p:sha(p) for p in (self.src,self.base,source_config,adapter,checkpoint,
                                    self.policy,*(self.root/name for name in assets))}
        args=('export-adapter',self.src,'--recipe','adapt','--model',self.base,
              '--checkpoint',checkpoint,'--adapter',adapter,'--mixed-storage',self.policy,
              '--merged-qwen-text',map_path)
        out=self.root/'local-package'
        result=cli(*args,'--out',out)
        report=result['merged_package']
        self.assertEqual(report,json.loads((out/'merged-manifest.json').read_text()))
        local=report['local_text_assets']
        self.assertEqual(local['source_config_sha256'],sha(source_config))
        self.assertEqual(local['tokenizer_vocab_size'],43)
        self.assertFalse(local['tokenizer_semantic_identity_verified'])
        self.assertFalse(report['external_runtime_verified'])
        self.assertFalse(report['device_fit_verified'])
        peer=out/'merged'
        self.assertEqual(set(p.name for p in peer.iterdir()),
                         {'config.json','model.safetensors','tokenizer.json','tokenizer_config.json'})
        for name in assets:
            self.assertEqual(sha(peer/name),assets[name])
        self.assertEqual(local['files'],{name:sha(peer/name) for name in ('config.json',*assets)})
        self.assertEqual(report['sha256'],sha(peer/'model.safetensors'))
        cfg=json.loads((peer/'config.json').read_text())
        self.assertEqual(cfg['model_type'],'qwen3_5_text')
        self.assertEqual(cfg['architectures'],['Qwen3_5ForCausalLM'])
        self.assertTrue(cfg['tie_word_embeddings'])
        self.assertEqual(cfg['dtype'],'float32')
        # Fresh load of the public directory using text, no handwritten model
        # config or tokenizer setup in the consumer, no downloads or retie.
        loaded=AutoTokenizer.from_pretrained(str(peer),local_files_only=True,trust_remote_code=False)
        model,info=Qwen3_5ForCausalLM.from_pretrained(str(peer),local_files_only=True,
                    output_loading_info=True,attn_implementation='eager')
        model.eval()
        self.assertIs(model.get_input_embeddings().weight,model.get_output_embeddings().weight)
        self.assertTrue(all(p.dtype==torch.float32 for p in model.parameters()))
        for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
            self.assertFalse(info.get(key),msg=str(info))
        prompt='t7 t18 t29 t40 t8 t19 t30'
        encoded=loaded(prompt,add_special_tokens=False,return_tensors='pt')
        ids=encoded.input_ids
        self.assertEqual(ids.tolist(),[[7,18,29,40,8,19,30]])
        generation=GenerationConfig(max_new_tokens=4,do_sample=False,pad_token_id=0,
                                    eos_token_id=None,return_dict_in_generate=True,output_scores=True)
        with torch.no_grad():
            cached_config=deepcopy(generation); cached_config.use_cache=True
            uncached_config=deepcopy(generation); uncached_config.use_cache=False
            cached=model.generate(**encoded,generation_config=cached_config)
            uncached=model.generate(**encoded,generation_config=uncached_config)
        self.assertIsNotNone(cached.past_key_values)
        self.assertEqual(cached.sequences.tolist(),uncached.sequences.tolist())
        self.assertEqual(len(cached.scores),4)
        running=ids.tolist()[0]
        errors=[]
        cache_errors=[]
        for i,(a,b) in enumerate(zip(cached.scores,uncached.scores,strict=True)):
            inp=self.root/'text-probe.json'
            inp.write_text(json.dumps({'tokens':[running]}))
            got=torch.tensor(cli('predict',self.src,'--entry','QwenText.forward',
                                 '--model',self.base,'--adapter',adapter,'--inputs',inp)['result'])[:,-1]
            torch.testing.assert_close(a,got,atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(b,got,atol=2e-6,rtol=2e-5)
            expected=int(got.argmax(-1).item())
            self.assertEqual(int(cached.sequences[0,ids.shape[1]+i]),expected)
            running.append(expected)
            errors.append((a-got).abs().max().item())
            cache_errors.append((a-b).abs().max().item())
        self.assertEqual(loaded.decode(cached.sequences[0],skip_special_tokens=False),
                         tok.decode(running,skip_special_tokens=False))
        for change in (dict(source_config_sha256='0'*64),{'tokenizer.json':'0'*64}):
            map_path.write_text(json.dumps(dict(plan,local_text_assets=dict(plan['local_text_assets'],**change))))
            self.reject(*args,'--out',self.root/'invalid-local',code='E-ADAPTER-EXPORT')
            self.assertFalse((self.root/'invalid-local').exists())
        # A correct digest is necessary, not sufficient: verify vocab and
        # refuse executable tokenizer dispatch configuration.
        for name,mutate in (
            ('tokenizer.json',lambda x:x['model']['vocab'].update({'overflow':43})),
            ('tokenizer_config.json',lambda x:x.update(auto_map={'AutoTokenizer':['broken.Code',None]})),
            ('tokenizer_config.json',lambda x:x.update(additional_special_tokens=['ghost'])),
            ('tokenizer_config.json',lambda x:x.update(tokenizer_file='external.json')),
        ):
            p=self.root/name
            data=p.read_bytes()
            try:
                obj=json.loads(data);mutate(obj);p.write_text(json.dumps(obj))
                map_path.write_text(json.dumps(dict(plan,local_text_assets=dict(plan['local_text_assets'],**{name:sha(p)}))))
                self.reject(*args,'--out',self.root/'invalid-local',code='E-ADAPTER-EXPORT')
                self.assertFalse((self.root/'invalid-local').exists())
            finally:
                p.write_bytes(data)
        self.assertEqual(original,{p:sha(p) for p in original})
        print(json.dumps(dict(scope='synthetic reduced Qwen text generation with caller-pinned synthetic tokenizer',
            versions=dict(torch=torch.__version__,transformers=transformers.__version__,tokenizers=tokenizers.__version__),
            selected_step=3,training_step=6,selected_digest=digest(state['selection']['weights']),
            assets=local,weight_sha256=report['sha256'],prompt_ids=ids.tolist()[0],
            generated_ids=running[ids.shape[1]:],cached_vs_axl_max_abs=max(errors),
            cached_vs_uncached_max_abs=max(cache_errors),logits_compared=4*43,
            actual_tied_parameter_identity=True,local_text_load=True,original_inputs_unchanged=True,
            actual_pretrained_weights=False,device_fit_verified=False,
            rejected=['unbound config digest','wrong tokenizer digest','out-of-range token','custom tokenizer dispatch','new metadata token','external tokenizer path'])))
