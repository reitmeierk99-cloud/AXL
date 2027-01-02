"""Explicit, narrowly pinned dispatch derivation; no arbitrary class or code."""
import hashlib
import json
import unittest
from copy import deepcopy

from axl import local_text_assets as assets
from axl.ir import Fault


class TokenizerDispatchPolicyTests(unittest.TestCase):
    def setUp(self):
        self.outer = {'model_type':'qwen3_5', 'architectures':['Qwen3_5ForConditionalGeneration']}
        self.definition = {'model':{'type':'BPE'}}
        self.metadata = {'tokenizer_class':'Qwen2Tokenizer', 'chat_template':'fixture\n',
                         'eos_token':'<eos>', 'pad_token':'<pad>'}
        self.original = json.dumps(self.metadata, ensure_ascii=False).encode()
        self.expected = dict(self.metadata, tokenizer_class='TokenizersBackend')
        self.derived = (json.dumps(self.expected, sort_keys=True, indent=2, ensure_ascii=False)+'\n').encode()
        self.policy = dict(format='axl-qwen-tokenizer-dispatch-1', source_class='Qwen2Tokenizer',
                           consumer_class='TokenizersBackend',
                           derived_sha256=hashlib.sha256(self.derived).hexdigest())

    def test_one_field_derivation_and_exact_source_receipt(self):
        result = assets.derive_tokenizer_metadata(self.outer,self.definition,self.metadata,self.original,self.policy)
        self.assertEqual(result,self.derived)
        self.assertEqual(json.loads(result),self.expected)
        self.assertEqual(json.loads(self.original),self.metadata)
        self.assertEqual(self.metadata['tokenizer_class'],'Qwen2Tokenizer')

    def test_reject_wrong_scope_or_policy(self):
        mutations = [(dict(self.outer,model_type='qwen3_5_text'),self.definition,self.metadata,self.policy),
                     (dict(self.outer,architectures=['Unknown']),self.definition,self.metadata,self.policy),
                     (self.outer,{'model':{'type':'WordLevel'}},self.metadata,self.policy),
                     (self.outer,self.definition,dict(self.metadata,tokenizer_class='Qwen2TokenizerFast'),self.policy)]
        for change in ({'source_class':'Qwen2TokenizerFast'}, {'consumer_class':'ArbitraryClass'},
                       {'derived_sha256':'0'*64}, {'format':'other'}, {'fix_mistral_regex':True}):
            mutations.append((self.outer,self.definition,self.metadata,dict(self.policy,**change)))
        mutations.append((self.outer,self.definition,self.metadata,None))
        for outer, definition, metadata, policy in mutations:
            with self.subTest(outer=outer,definition=definition,metadata=metadata,policy=policy):
                with self.assertRaises(Fault) as error:
                    assets.derive_tokenizer_metadata(outer,definition,metadata,self.original,policy)
                self.assertEqual(error.exception.data['code'],'E-ADAPTER-EXPORT')


import importlib.util
import test_mixed_recipe as fixture
from test_qwen35_lora import cli


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in
                        ('transformers','safetensors','numpy','tokenizers')),
                     'install the pinned optional qwen-reference dependencies')
class SelectedTokenizerDispatchTests(unittest.TestCase):
    setUp = fixture.MixedRecipeTests.setUp
    prepare = fixture.MixedRecipeTests.prepare
    build = fixture.MixedRecipeTests.build
    reject = fixture.MixedRecipeTests.reject

    def test_selected_export_explicit_derived_consumer(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
        from transformers.tokenization_utils_tokenizers import TokenizersBackend
        from axl.cli import digest
        from axl.weight_store import read_store
        import re
        def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
        cfg=self.root/'config.json';outer=json.loads(cfg.read_text())
        outer.update(model_type='qwen3_5',architectures=['Qwen3_5ForConditionalGeneration'])
        cfg.write_text(json.dumps(outer))
        dims=self.root/'dimensions.axl'
        dims.write_text(re.sub(r'(config "config.json" sha256 ")[a-f0-9]{64}"',
                               lambda m:m.group(1)+sha(cfg)+'"',dims.read_text(),count=1))
        self.prepare();self.build('dispatch')
        adapter,checkpoint=self.root/'dispatch.json',self.root/'dispatch.ck'
        inventory=read_store(self.base)['origin']['inventory']
        vocab={'[PAD]':0,'[UNK]':1,'[EOS]':2,**{chr(97+i):i+3 for i in range(26)}}
        raw=Tokenizer(models.BPE(vocab=vocab,merges=[],unk_token='[UNK]'))
        raw.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
        tok=PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]')
        tok.save_pretrained(self.root)
        meta=self.root/'tokenizer_config.json';m=json.loads(meta.read_text());m['tokenizer_class']='Qwen2Tokenizer';meta.write_text(json.dumps(m))
        expected=dict(m,tokenizer_class='TokenizersBackend')
        derived=(json.dumps(expected,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()
        policy=dict(format='axl-qwen-tokenizer-dispatch-1',source_class='Qwen2Tokenizer',
                    consumer_class='TokenizersBackend',derived_sha256=hashlib.sha256(derived).hexdigest())
        asset_pins={'source_config_sha256':sha(cfg),'tokenizer.json':sha(self.root/'tokenizer.json'),'tokenizer_config.json':sha(meta)}
        targets={'p.l0.qkv':'model.layers.0.linear_attn.in_proj_qkv',
                 **{f'p.l{i}.{p}':f'model.layers.{i}.self_attn.{p}_proj' for i in (3,31) for p in ('q','v')}}
        plan=dict(format='axl-merged-qwen-text-1',base_inventory_digest=digest(inventory),targets=targets,tile_rows=3,copy_bytes=257,
                  local_text_assets=dict(asset_pins,tokenizer_dispatch=policy))
        map_path=self.root/'map.json';map_path.write_text(json.dumps(plan))
        original={p:sha(p) for p in (cfg,dims,self.src,self.base,adapter,checkpoint,self.policy,meta,self.root/'tokenizer.json')}
        args=('export-adapter',self.src,'--recipe','adapt','--model',self.base,'--checkpoint',checkpoint,
              '--adapter',adapter,'--mixed-storage',self.policy,'--merged-qwen-text',map_path)
        out=self.root/'derived-package';result=cli(*args,'--out',out)['merged_package'];peer=out/'merged';report=result['local_text_assets']
        self.assertEqual((peer/'tokenizer_config.source.json').read_bytes(),meta.read_bytes())
        self.assertEqual((peer/'tokenizer_config.json').read_bytes(),derived)
        self.assertEqual(report['tokenizer_dispatch'],dict(policy=policy,source_sha256=sha(meta),consumer_sha256=sha(peer/'tokenizer_config.json'),preserved_source_file='tokenizer_config.source.json'))
        self.assertEqual(report['files']['tokenizer_config.source.json'],sha(meta))
        self.assertFalse(report['tokenizer_semantic_identity_verified'])
        baseline=TokenizersBackend.from_pretrained(str(self.root),local_files_only=True,trust_remote_code=False)
        loaded=AutoTokenizer.from_pretrained(str(peer),local_files_only=True,trust_remote_code=False)
        self.assertEqual(type(loaded).__name__,'TokenizersBackend')
        self.assertEqual(json.loads(loaded.backend_tokenizer.to_str()),json.loads(baseline.backend_tokenizer.to_str()))
        self.assertEqual(loaded.get_vocab(),baseline.get_vocab())
        for prompt in ('abc def','a b [EOS]','hello [PAD]'):
            self.assertEqual(loaded.encode(prompt,add_special_tokens=False),baseline.encode(prompt,add_special_tokens=False))
        for invalid in (None,dict(policy,derived_sha256='0'*64),dict(policy,consumer_class='Other')):
            map_path.write_text(json.dumps(dict(plan,local_text_assets=dict(asset_pins,tokenizer_dispatch=invalid))))
            self.reject(*args,'--out',self.root/'bad',code='E-ADAPTER-EXPORT')
            self.assertFalse((self.root/'bad').exists())
        self.assertEqual(original,{p:sha(p) for p in original})
        print(json.dumps(dict(scope='synthetic selected public export; built-in dispatch and exact source preservation',
                              weight_sha256=result['sha256'],dispatch=report['tokenizer_dispatch'],
                              consumer=type(loaded).__name__,backend_equal=True,all_vocab_equal=True,
                              original_inputs_unchanged=True,invalid_rejections=3)))
