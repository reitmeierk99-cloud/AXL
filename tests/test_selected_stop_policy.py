"""Caller-selected dual-stop policy through the public local text export."""
import hashlib
import importlib.util
import json
import unittest

import test_mixed_recipe as fixture
from test_qwen35_lora import cli


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in
                        ('transformers','safetensors','numpy','tokenizers')),
                     'install the pinned optional qwen-reference dependencies')
class SelectedStopPolicyTests(unittest.TestCase):
    setUp = fixture.MixedRecipeTests.setUp
    prepare = fixture.MixedRecipeTests.prepare
    build = fixture.MixedRecipeTests.build
    reject = fixture.MixedRecipeTests.reject

    def test_distinct_model_and_tokenizer_eos_with_explicit_stop_policy(self):
        import torch
        import tokenizers
        import transformers
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (AutoTokenizer, PreTrainedTokenizerFast,
                                  Qwen3_5ForCausalLM, LogitsProcessor)
        from axl.cli import digest
        from axl.dataset import load
        from axl.weight_store import read_store

        self.assertEqual((transformers.__version__,tokenizers.__version__),('5.3.0','0.22.2'))
        torch.set_num_threads(1)
        self.prepare()
        self.build('stops')
        adapter, checkpoint = self.root/'stops.json', self.root/'stops.ck'
        state=load(checkpoint,'axl-fit-1')
        self.assertEqual(state['selection']['best']['step'],3)
        inventory=read_store(self.base)['origin']['inventory']
        source_config=self.root/'config.json'
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        # Analogues of the actual model's end-of-text/pad ID and distinct
        # tokenizer end-of-turn ID. Original tiny source EOS is 2.
        vocab={'[UNK]':1,'[TEXT_END]':2,'[TURN_END]':3,'t0':0,
               **{f't{i}':i for i in range(4,43)}}
        raw=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
        raw.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
        tok=PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='[TEXT_END]',
                                     unk_token='[UNK]',eos_token='[TURN_END]',model_max_length=256)
        tok.save_pretrained(self.root)
        pins={name:sha(self.root/name) for name in ('tokenizer.json','tokenizer_config.json')}
        target_names={'p.l0.qkv':'model.layers.0.linear_attn.in_proj_qkv',
            **{f'p.l{i}.{p}':f'model.layers.{i}.self_attn.{p}_proj'
               for i in (3,31) for p in ('q','v')}}
        policy=dict(format='axl-caller-stop-policy-1',source_eos_token_id=2,
                    tokenizer_eos_token_id=3,pad_token_id=2,eos_token_ids=[3,2])
        assets=dict(source_config_sha256=sha(source_config),**pins)
        plan=dict(format='axl-merged-qwen-text-1',base_inventory_digest=digest(inventory),
                  targets=target_names,tile_rows=3,copy_bytes=257,
                  local_text_assets=dict(assets,stop_policy=policy))
        map_path=self.root/'merge-map.json'
        map_path.write_text(json.dumps(plan))
        original={p:sha(p) for p in (self.src,self.base,source_config,adapter,checkpoint,
                                    self.policy,*(self.root/name for name in pins))}
        args=('export-adapter',self.src,'--recipe','adapt','--model',self.base,
              '--checkpoint',checkpoint,'--adapter',adapter,'--mixed-storage',self.policy,
              '--merged-qwen-text',map_path)
        out=self.root/'stop-package'
        result=cli(*args,'--out',out)
        report=result['merged_package']
        self.assertEqual(report,json.loads((out/'merged-manifest.json').read_text()))
        local=report['local_text_assets']
        self.assertEqual(local['stop_policy'],policy)
        self.assertFalse(local['tokenizer_semantic_identity_verified'])
        self.assertFalse(report['external_runtime_verified'])
        self.assertFalse(report['device_fit_verified'])
        peer=out/'merged'
        self.assertEqual(set(p.name for p in peer.iterdir()),
                         {'config.json','model.safetensors','tokenizer.json','tokenizer_config.json','generation_config.json'})
        for name in pins:
            self.assertEqual(sha(peer/name),pins[name])
        self.assertEqual(local['files'],{name:sha(peer/name) for name in ('config.json','generation_config.json',*pins)})
        cfg=json.loads((peer/'config.json').read_text())
        self.assertEqual(cfg['eos_token_id'],2)
        expected_source=json.loads(source_config.read_text())['text_config']
        self.assertEqual(cfg.get('pad_token_id'),expected_source.get('pad_token_id'))
        generation=json.loads((peer/'generation_config.json').read_text())
        self.assertEqual(generation['eos_token_id'],[3,2])
        self.assertEqual(generation['pad_token_id'],2)
        self.assertEqual(set(generation),{'eos_token_id','pad_token_id'})
        loaded=AutoTokenizer.from_pretrained(str(peer),local_files_only=True,trust_remote_code=False)
        model,info=Qwen3_5ForCausalLM.from_pretrained(str(peer),local_files_only=True,
                    output_loading_info=True,attn_implementation='eager')
        model.eval()
        self.assertIs(model.get_input_embeddings().weight,model.get_output_embeddings().weight)
        for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
            self.assertFalse(info.get(key),msg=str(info))
        self.assertEqual((loaded.eos_token_id,loaded.pad_token_id),(3,2))
        self.assertEqual(model.config.eos_token_id,2)
        self.assertEqual(model.generation_config.eos_token_id,[3,2])
        self.assertEqual(model.generation_config.pad_token_id,2)
        # Controlled logits test the consumer's actual stop path, not the
        # trained model's likelihood of emitting these synthetic IDs.
        # Both stop IDs in the prompt must not count as generated stops.
        encoded=loaded('t7 [TURN_END] [TEXT_END] t18',add_special_tokens=False,return_tensors='pt')
        self.assertEqual(encoded.input_ids.tolist(),[[7,3,2,18]])
        class Emit(LogitsProcessor):
            def __init__(self,sequence):
                self.sequence=sequence
            def __call__(self,input_ids,scores):
                i=input_ids.shape[1]-encoded.input_ids.shape[1]
                forced=torch.full_like(scores,float('-inf'))
                forced[:,self.sequence[i]]=0
                return forced
        results={}
        for label,script,expected in [('turn_end',[7,3,9,10],[7,3]),
                                      ('text_end',[7,8,2,10],[7,8,2]),
                                      ('length',[7,8,9,10],[7,8,9,10])]:
            observed={}
            for cache in (True,False):
                with torch.no_grad():
                    output=model.generate(**encoded,max_new_tokens=4,do_sample=False,use_cache=cache,
                        logits_processor=[Emit(script)],return_dict_in_generate=True,output_scores=True)
                tokens=output.sequences[0,encoded.input_ids.shape[1]:].tolist()
                self.assertEqual(tokens,expected)
                self.assertEqual(len(output.scores),len(tokens))
                first_stop=next((i for i,t in enumerate(tokens) if t in (3,2)),None)
                self.assertEqual(first_stop,None if label=='length' else len(tokens)-1)
                observed[str(cache)]=dict(tokens=tokens,first_stop_index=first_stop,
                                           finish='length' if first_stop is None else 'eos')
            self.assertEqual(observed['True'],observed['False'])
            results[label]=observed['True']
        # No policy does not silently accept mismatch; invalid exact pins,
        # stop IDs, duplicated/omitted IDs, or extra settings never publish.
        malformed=[('absent',None),('wrong-source',dict(policy,source_eos_token_id=3)),
                   ('wrong-tokenizer',dict(policy,tokenizer_eos_token_id=2)),
                   ('wrong-pad',dict(policy,pad_token_id=0)),
                   ('incomplete',dict(policy,eos_token_ids=[3])),
                   ('unknown-stop',dict(policy,eos_token_ids=[3,2,43])),
                   ('duplicate',dict(policy,eos_token_ids=[3,2,2])),
                   ('boolean',dict(policy,source_eos_token_id=True)),
                   ('sampling',dict(policy,temperature=0.9))]
        for label,bad in malformed:
            candidate=assets if bad is None else dict(assets,stop_policy=bad)
            map_path.write_text(json.dumps(dict(plan,local_text_assets=candidate)))
            self.reject(*args,'--out',self.root/'invalid-stop',code='E-ADAPTER-EXPORT')
            self.assertFalse((self.root/'invalid-stop').exists(),label)
        self.assertEqual(original,{p:sha(p) for p in original})
        print(json.dumps(dict(scope='synthetic reduced Qwen dual-stop policy; controlled emitted tokens',
            versions=dict(torch=torch.__version__,transformers=transformers.__version__,tokenizers=tokenizers.__version__),
            selected_step=3,training_step=6,selected_digest=digest(state['selection']['weights']),
            assets=local,weight_sha256=sha(peer/'model.safetensors'),prompt_ids=encoded.input_ids.tolist()[0],
            cached_and_uncached=results,actual_tied_parameter_identity=True,original_inputs_unchanged=True,
            actual_pretrained_weights=False,device_fit_verified=False,vendor_default=False,
            rejected=[label for label,_ in malformed])))
