"""Reproduce the *metadata-only* pinned Qwen3.5-4B tokenizer qualification.

Pass a directory containing the three exact publisher files. No weights are
read, downloaded, or synthesized; the inventory uses declared shapes and
published index names solely to exercise the local asset staging gate.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from axl.compiler import Reader
from axl.local_text_assets import prepare
from axl.adapter_export import QWEN_TEXT_NAMESPACE
from axl.ir import Fault

REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
PINS = {'tokenizer.json':'5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42',
        'tokenizer_config.json':'316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8',
        'chat_template.jinja':'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'}
CONFIG_PIN = 'ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670'
NAMES = ['<|audio_start|>','<|audio_end|>','<tts_pad>','<tts_text_bos>',
         '<tts_text_eod>','<tts_text_bos_single>','<|audio_pad|>']
FLAGS = dict(special=True,normalized=False,single_word=False,lstrip=False,rstrip=False)
ADDITIONS = dict(format='axl-tokenizer-metadata-additions-1',tokens=[dict(id=248070+i,content=name,**FLAGS)
                                                                   for i,name in enumerate(NAMES)])
DISPATCH = dict(format='axl-qwen-tokenizer-dispatch-1',source_class='Qwen2Tokenizer',
                consumer_class='TokenizersBackend',
                derived_sha256='e8fa872096acb20ba0365db5568c97308ae72d4cb929aaefb435a2f0916ce014')
STOP = dict(format='axl-caller-stop-policy-1',source_eos_token_id=248044,
            tokenizer_eos_token_id=248046,pad_token_id=248044,eos_token_ids=[248046,248044])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(assets, derive=False):
    import tokenizers
    import transformers
    from transformers import AutoTokenizer
    from transformers.tokenization_utils_tokenizers import TokenizersBackend
    assert (transformers.__version__,tokenizers.__version__)==('5.3.0','0.22.2')
    initial={name:sha(assets/name) for name in PINS}
    assert initial==PINS
    example=Path(__file__).resolve().parents[1]/'examples/qwen35-text'
    config=example/'config.json'
    assert sha(config)==CONFIG_PIN
    source=example/'text.axl'
    reader=Reader(source.read_text(),source)
    reader.compile()
    index=json.loads((example/'model.safetensors.index.json').read_text())['weight_map']
    inventory={key:{} for key in index if key.startswith(QWEN_TEXT_NAMESPACE)}
    assert len(inventory)==426
    inventory[QWEN_TEXT_NAMESPACE+'embed_tokens.weight']['shape']=[reader.constants['Vocab'],reader.constants['Width']]
    metadata=json.loads((assets/'tokenizer_config.json').read_text())
    assert metadata['chat_template'].encode('utf-8')==(assets/'chat_template.jinja').read_bytes()
    raw=tokenizers.Tokenizer.from_file(str(assets/'tokenizer.json')).get_vocab(with_added_tokens=True)
    assert len(raw)==248070 and set(raw.values())==set(range(248070))
    expected=dict(raw,**{row['content']:row['id'] for row in ADDITIONS['tokens']})
    pins=dict(source_config_sha256=CONFIG_PIN,stop_policy=STOP,
              **{name:h for name,h in PINS.items() if name.endswith('.json')})
    with TemporaryDirectory() as tmp:
        peer=Path(tmp)/'staged'; peer.mkdir()
        reference=Path(tmp)/'publisher'; reference.mkdir()
        shutil.copyfile(config,reference/'config.json')
        for name in PINS:
            shutil.copyfile(assets/name,reference/name)
        try:
            prepare(peer,pins,reader,assets/'map.json',inventory)
        except Fault as exc:
            assert exc.data['code']=='E-ADAPTER-EXPORT',str(exc)
        else:
            raise AssertionError('Default unexpectedly allowed metadata-only additions')
        assert not list(peer.iterdir())
        report=prepare(peer,dict(pins,tokenizer_metadata_additions=ADDITIONS),reader,assets/'map.json',inventory)
        assert report['raw_tokenizer_vocab_size']==248070 and report['tokenizer_vocab_size']==248077
        assert report['tokenizer_max_id']==248076 and report['model_vocab_size']==248320
        assert report['tokenizer_metadata_additions']==ADDITIONS and report['stop_policy']==STOP
        assert not report['tokenizer_semantic_identity_verified']
        assert all(sha(peer/name)==PINS[name] for name in ('tokenizer.json','tokenizer_config.json'))
        original=AutoTokenizer.from_pretrained(str(reference),local_files_only=True,trust_remote_code=False)
        auto_staged=AutoTokenizer.from_pretrained(str(peer),local_files_only=True,trust_remote_code=False)
        staged=TokenizersBackend.from_pretrained(str(peer),local_files_only=True,trust_remote_code=False)
        assert original.get_vocab()==auto_staged.get_vocab()==staged.get_vocab()==expected
        # Preserve vendor-config dispatch as the comparison baseline, not a
        # directory missing its config.json. The default staged AutoTokenizer
        # takes a different built-in class. Require explicit local backend
        # parity and report the actual default dispatch mismatch, not success.
        original_backend=json.loads(original.backend_tokenizer.to_str())
        auto_backend=json.loads(auto_staged.backend_tokenizer.to_str())
        staged_backend=json.loads(staged.backend_tokenizer.to_str())
        assert original_backend==staged_backend
        backend_digest=hashlib.sha256(json.dumps(staged_backend,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        differences=sorted(key for key in original_backend.keys()|auto_backend.keys()
                           if original_backend.get(key)!=auto_backend.get(key))
        assert differences==['decoder','pre_tokenizer'],differences
        samples=['123 4567 89.01', "I'm testing don't won't.", 'CamelCase XMLHttpRequest HTTP200',
                 '  spaces\tand\r\n punctuation?! ', 'Caf\u00e9 e\u0301lan \u4e2d\u6587 \u0645\u0631\u062d\u0628\u0627', '\U0001f600 \U0001f680',
                 '\u0928\u092e\u0938\u094d\u0924\u0947', '\u0915\u093f\u0924\u093e\u092c', '\u0645\u064f\u062d\u064e\u0645\u064e\u0651\u062f', 'a\u0338b', '\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd']
        auto_mismatches=[]
        for sample in samples:
            ids=original.encode(sample,add_special_tokens=False)
            assert ids==staged.encode(sample,add_special_tokens=False)
            assert original.decode(ids,skip_special_tokens=False)==staged.decode(ids,skip_special_tokens=False)
            auto_ids=auto_staged.encode(sample,add_special_tokens=False)
            if ids!=auto_ids:
                auto_mismatches.append(dict(text=sample,publisher_ids=ids,auto_staged_ids=auto_ids))
        dispatch_receipt=None
        if derive:
            derived_peer=Path(tmp)/'derived'; derived_peer.mkdir()
            dispatch_pins=dict(pins,tokenizer_metadata_additions=ADDITIONS,tokenizer_dispatch=DISPATCH)
            for invalid in (None,dict(DISPATCH,source_class='Qwen2TokenizerFast'),
                            dict(DISPATCH,consumer_class='ArbitraryClass'),dict(DISPATCH,derived_sha256='0'*64),
                            dict(DISPATCH,fix_mistral_regex=True)):
                try:
                    prepare(derived_peer,dict(dispatch_pins,tokenizer_dispatch=invalid),reader,assets/'map.json',inventory)
                except Fault as exc:
                    assert exc.data['code']=='E-ADAPTER-EXPORT',str(exc)
                    assert not list(derived_peer.iterdir())
                else:
                    raise AssertionError('Invalid tokenizer dispatch accepted')
            result=prepare(derived_peer,dispatch_pins,reader,assets/'map.json',inventory)
            assert sha(derived_peer/'tokenizer_config.source.json')==PINS['tokenizer_config.json']
            assert sha(derived_peer/'tokenizer_config.json')==DISPATCH['derived_sha256']
            assert json.loads((derived_peer/'tokenizer_config.source.json').read_text())==metadata
            assert json.loads((derived_peer/'tokenizer_config.json').read_text())==dict(metadata,tokenizer_class='TokenizersBackend')
            assert all(sha(derived_peer/name)==sha(peer/name) for name in ('tokenizer.json','config.json','generation_config.json'))
            derived_auto=AutoTokenizer.from_pretrained(str(derived_peer),local_files_only=True,trust_remote_code=False)
            assert type(derived_auto).__name__=='TokenizersBackend'
            assert json.loads(derived_auto.backend_tokenizer.to_str())==original_backend
            assert derived_auto.get_vocab()==expected
            assert derived_auto.eos_token_id==original.eos_token_id and derived_auto.pad_token_id==original.pad_token_id
            assert derived_auto.chat_template==original.chat_template
            for sample in samples:
                ids=original.encode(sample,add_special_tokens=False)
                assert derived_auto.encode(sample,add_special_tokens=False)==ids
                for skip in (True,False):
                    assert derived_auto.decode(ids,skip_special_tokens=skip)==original.decode(ids,skip_special_tokens=skip)
            dispatch_receipt=dict(staging=result,loader=type(derived_auto).__name__,
                backend_equal=True,backend_sha256=backend_digest,vocab_equal=True,
                explicit_derived_metadata_sha256=DISPATCH['derived_sha256'],
                original_metadata_preserved=True,only_class_changed=True,
                invalid_policy_rejections=5,default_negative_control_mismatches=len(auto_mismatches),
                all_text_probes_equal=True)
        assert original.chat_template==staged.chat_template==metadata['chat_template']
        assert original.eos_token_id==staged.eos_token_id==248046
        assert original.pad_token_id==staged.pad_token_id==248044
        assert json.loads((peer/'config.json').read_text())['eos_token_id']==248044
        assert json.loads((peer/'generation_config.json').read_text())==dict(eos_token_id=[248046,248044],pad_token_id=248044)
        for row in ADDITIONS['tokens']:
            for consumer in (original,staged,derived_auto) if derive else (original,staged):
                added=consumer.added_tokens_decoder[row['id']]
                assert added.content==row['content'] and all(getattr(added,k) is v for k,v in FLAGS.items())
                assert consumer.encode(row['content'],add_special_tokens=False)==[row['id']]
                assert consumer.decode([row['id']],skip_special_tokens=False)==row['content']
                assert consumer.decode([row['id']],skip_special_tokens=True)==''
            for prompt in ('Start '+row['content']+' finish', 'A'+row['content']+'B'):
                ids=original.encode(prompt,add_special_tokens=False)
                assert ids==staged.encode(prompt,add_special_tokens=False) and row['id'] in ids
                for skip in (True,False):
                    assert original.decode(ids,skip_special_tokens=skip)==staged.decode(ids,skip_special_tokens=skip)
                    if derive:
                        assert derived_auto.encode(prompt,add_special_tokens=False)==ids
                        assert original.decode(ids,skip_special_tokens=skip)==derived_auto.decode(ids,skip_special_tokens=skip)
        simple=[{'role':'system','content':'Answer briefly.'},{'role':'user','content':'What is 2 + 2?'}]
        tools=[dict(type='function',function=dict(name='lookup',description='Fixture only',parameters=dict(type='object',properties={'key':{'type':'string'}},required=['key'])))]
        tool_turn=simple+[dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name='lookup',arguments={'key':'fixture'}))]),dict(role='tool',content='4')]
        fixtures=[('ordinary',simple,{}),('thinking_on',simple,{'enable_thinking':True}),
                  ('thinking_off',simple,{'enable_thinking':False}),('tool_turn',tool_turn,{'tools':tools,'enable_thinking':False})]
        renders={}
        for label,messages,kwargs in fixtures:
            a=original.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**kwargs)
            b=staged.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**kwargs)
            ids=original.encode(a,add_special_tokens=False)
            assert a==b and ids==staged.encode(b,add_special_tokens=False)
            if derive:
                c=derived_auto.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**kwargs)
                assert c==a and ids==derived_auto.encode(c,add_special_tokens=False)
            renders[label]=dict(render_sha256=hashlib.sha256(a.encode()).hexdigest(),token_count=len(ids),
                                 token_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest())
        assert initial=={name:sha(assets/name) for name in PINS}
        receipt=dict(scope='pinned published tokenizer metadata only; no model weights or model forward',
                    revision=REVISION,asset_sha256=initial,source_config_sha256=CONFIG_PIN,
                    transformers_version=transformers.__version__,tokenizers_version=tokenizers.__version__,
                    declared_inventory_names=len(inventory),declared_embedding_shape=inventory[QWEN_TEXT_NAMESPACE+'embed_tokens.weight']['shape'],
                    raw_vocabulary_count=len(raw),loaded_vocabulary_count=len(expected),raw_ids_remapped=0,
                    exact_new_ids=ADDITIONS['tokens'],all_raw_and_staged_vocab_ids_equal=True,
                    isolated_and_in_text_encode_decode_equal=True,all_new_decoder_flags_equal=True,
                    sidecar_equals_embedded_bytes=True,chat_template_probes=renders,
                    explicit_backend_definition_equal=True,explicit_backend_sha256=backend_digest,
                    publisher_loader=type(original).__name__,explicit_staged_loader=type(staged).__name__,
                    auto_staged_loader=type(auto_staged).__name__,auto_staged_backend_differences=differences,
                    auto_staged_probe_mismatches=auto_mismatches,auto_staged_semantic_identity=False,
                    multilingual_whitespace_and_regex_probes=len(samples),
                    publisher_config_loaded=True,regex_override_used=False,
                    staged_loader_warning='Transformers generic Mistral regex warning; no regex override applied',
                    default_rejection=True,original_assets_unchanged=True,staged=report,
                    actual_pretrained_weights=False,device_fit_verified=False,vendor_stop_default=False)
        if derive:
            dispatch_receipt.update(exact_added_tokens_and_flags=True,chat_render_probes_equal=True,
                                    stop_and_pad_ids_equal=True)
            receipt['derived_auto_tokenizer']=dispatch_receipt
        return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets',type=Path)
    parser.add_argument('--derive',action='store_true')
    args=parser.parse_args()
    print(json.dumps(run(args.assets.resolve(),derive=args.derive),sort_keys=True,indent=2))
