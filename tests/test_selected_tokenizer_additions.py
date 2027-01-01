"""Explicit metadata-only special tokens: exporter and actual offline consumer."""
import hashlib
import importlib.util
import json
import unittest
from copy import deepcopy

import test_mixed_recipe as fixture
from test_qwen35_lora import cli


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in
                        ('transformers', 'safetensors', 'numpy', 'tokenizers')),
                     'install the pinned optional qwen-reference dependencies')
class SelectedTokenizerAdditionsTests(unittest.TestCase):
    setUp = fixture.MixedRecipeTests.setUp
    prepare = fixture.MixedRecipeTests.prepare
    build = fixture.MixedRecipeTests.build
    reject = fixture.MixedRecipeTests.reject

    def test_explicit_metadata_additions_preserve_all_raw_ids_and_load_locally(self):
        import tokenizers
        import transformers
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
        from axl.cli import digest
        from axl.weight_store import read_store
        self.assertEqual((transformers.__version__, tokenizers.__version__), ('5.3.0', '0.22.2'))
        self.prepare()
        self.build('additions')
        adapter, checkpoint = self.root/'additions.json', self.root/'additions.ck'
        inventory = read_store(self.base)['origin']['inventory']
        source_config = self.root/'config.json'
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        vocab = {'[PAD]':0, '[UNK]':1, '[EOS]':2, **{f't{i}':i for i in range(3,41)}}
        raw = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
        raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token='[PAD]',
                                      unk_token='[UNK]', eos_token='[EOS]')
        tok.save_pretrained(self.root)
        meta_path = self.root/'tokenizer_config.json'
        meta = json.loads(meta_path.read_text())
        flags = dict(special=True, normalized=False, single_word=False, lstrip=False, rstrip=False)
        records = [dict(id=i, content=name, **flags) for i,name in ((41,'<audio>'),(42,'<tts>'))]
        for row in records:
            meta.setdefault('added_tokens_decoder',{})[str(row['id'])] = {k:v for k,v in row.items() if k!='id'}
        meta['extra_special_tokens'] = {'audio_token':'<audio>'}
        meta_path.write_text(json.dumps(meta))
        self.assertEqual(Tokenizer.from_file(str(self.root/'tokenizer.json')).get_vocab(), vocab)
        vendor = AutoTokenizer.from_pretrained(str(self.root), local_files_only=True, trust_remote_code=False)
        expected = dict(vocab, **{'<audio>':41,'<tts>':42})
        self.assertEqual(vendor.get_vocab(), expected)
        assets = {name:sha(self.root/name) for name in ('tokenizer.json','tokenizer_config.json')}
        additions = dict(format='axl-tokenizer-metadata-additions-1',tokens=records)
        target_names = {'p.l0.qkv':'model.layers.0.linear_attn.in_proj_qkv',
                        **{f'p.l{i}.{p}':f'model.layers.{i}.self_attn.{p}_proj' for i in (3,31) for p in ('q','v')}}
        pins = dict(source_config_sha256=sha(source_config), **assets)
        plan = dict(format='axl-merged-qwen-text-1',base_inventory_digest=digest(inventory),
                    targets=target_names,tile_rows=3,copy_bytes=257,
                    local_text_assets=dict(pins,tokenizer_metadata_additions=additions))
        map_path = self.root/'merge-map.json'
        map_path.write_text(json.dumps(plan))
        original = {p:sha(p) for p in (self.src,self.base,source_config,adapter,checkpoint,self.policy,
                                       *(self.root/name for name in assets))}
        args = ('export-adapter',self.src,'--recipe','adapt','--model',self.base,
                '--checkpoint',checkpoint,'--adapter',adapter,'--mixed-storage',self.policy,
                '--merged-qwen-text',map_path)
        out = self.root/'metadata-package'
        result = cli(*args,'--out',out)
        local = result['merged_package']['local_text_assets']
        self.assertEqual(local['tokenizer_metadata_additions'], additions)
        self.assertEqual(local['raw_tokenizer_vocab_size'],41)
        self.assertEqual(local['tokenizer_vocab_size'],43)
        self.assertEqual(local['tokenizer_max_id'],42)
        self.assertFalse(local['tokenizer_semantic_identity_verified'])
        peer = out/'merged'
        for name in assets:
            self.assertEqual(sha(peer/name),assets[name])
        loaded = AutoTokenizer.from_pretrained(str(peer), local_files_only=True, trust_remote_code=False)
        self.assertEqual(loaded.get_vocab(), expected)
        self.assertEqual(vendor.get_vocab(),loaded.get_vocab())
        for row in records:
            for consumer in (vendor,loaded):
                added = consumer.added_tokens_decoder[row['id']]
                self.assertEqual(added.content,row['content'])
                self.assertEqual({k:getattr(added,k) for k in flags},flags)
                self.assertEqual(consumer.encode(row['content'],add_special_tokens=False),[row['id']])
                self.assertEqual(consumer.decode([row['id']],skip_special_tokens=False),row['content'])
                self.assertEqual(consumer.decode([row['id']],skip_special_tokens=True),'')
        probes = ['t7 <audio> t18 <tts> t30','<audio><tts>','t7 t18']
        for s in probes:
            ids=vendor.encode(s,add_special_tokens=False)
            self.assertEqual(loaded.encode(s,add_special_tokens=False),ids)
            for skip in (True,False):
                self.assertEqual(loaded.decode(ids,skip_special_tokens=skip),vendor.decode(ids,skip_special_tokens=skip))
        self.assertEqual(loaded.encode(probes[0],add_special_tokens=False),[7,41,18,42,30])
        malformed = [('absent', None),('unlisted',dict(additions,tokens=records[:1])),
                     ('wrong-id',dict(additions,tokens=[dict(records[0],id=40),records[1]])),
                     ('wrong-name',dict(additions,tokens=[dict(records[0],content='ghost'),records[1]])),
                     ('wrong-flag',dict(additions,tokens=[dict(records[0],special=False),records[1]])),
                     ('boolean-id',dict(additions,tokens=[dict(records[0],id=True),records[1]])),
                     ('duplicate',dict(additions,tokens=[records[0],records[0]])),
                     ('outside-model',dict(additions,tokens=[records[0],dict(records[1],id=43)])),
                     ('unknown-field',dict(additions,other=True))]
        for label,bad in malformed:
            candidate = pins if bad is None else dict(pins,tokenizer_metadata_additions=bad)
            map_path.write_text(json.dumps(dict(plan,local_text_assets=candidate)))
            self.reject(*args,'--out',self.root/'invalid-addition',code='E-ADAPTER-EXPORT')
            self.assertFalse((self.root/'invalid-addition').exists(),label)
        # Even a correctly re-pinned source is not allowed to introduce a gap,
        # ordinary token, remapping, or an extra special role absent from the policy.
        for label,mutate in (
            ('gap',lambda m:m['added_tokens_decoder'].__setitem__('43',m['added_tokens_decoder'].pop('42'))),
            ('ordinary',lambda m:m['added_tokens_decoder']['41'].__setitem__('special',False)),
            ('remap',lambda m:m['added_tokens_decoder']['41'].__setitem__('content','t7')),
            ('ghost-role',lambda m:m['extra_special_tokens'].__setitem__('ghost_token','<ghost>')),
        ):
            changed=deepcopy(meta);mutate(changed);meta_path.write_text(json.dumps(changed))
            plan2=deepcopy(plan);plan2['local_text_assets']['tokenizer_config.json']=sha(meta_path)
            map_path.write_text(json.dumps(plan2))
            self.reject(*args,'--out',self.root/'invalid-addition',code='E-ADAPTER-EXPORT')
            self.assertFalse((self.root/'invalid-addition').exists(),label)
        meta_path.write_text(json.dumps(meta))
        self.assertEqual(original,{p:sha(p) for p in original})
        print(json.dumps(dict(scope='synthetic reduced Qwen local tokenizer addition policy; actual tokenizer consumer',
            tokenizer_version=tokenizers.__version__,transformers_version=transformers.__version__,
            raw_vocab_size=41,consumer_vocab_size=43,exact_raw_id_preservation=True,
            whole_vocab_equal=True,decoder_flags_equal=True,isolated_and_in_text_probes=True,
            original_inputs_unchanged=True,weight_sha256=result['merged_package']['sha256'],
            caller_additions=additions,actual_pretrained_weights=False,device_fit_verified=False,
            rejected=[label for label,_ in malformed]+['gap','ordinary','remap','ghost-role'])))
