"""Opt-in local Qwen3.5 text assets; pin bytes, never fetch or execute code."""
import hashlib
import json
import re

from .adapter_export import QWEN_TEXT_NAMESPACE, require
from .assets import unique
from .ir import Fault

MAX_TOKENIZER_BYTES = 32 * 1024 * 1024
MAX_CONFIG_BYTES = 1024 * 1024
TOKENIZER_NAMES = ('tokenizer.json', 'tokenizer_config.json')
ADDITION_FLAGS = dict(special=True, normalized=False, single_word=False, lstrip=False, rstrip=False)
PIN = re.compile(r'[0-9a-f]{64}')
SHAPE_FIELDS = dict(vocab_size='Vocab', hidden_size='Width', intermediate_size='Hidden',
                    num_attention_heads='Heads', num_key_value_heads='KV', head_dim='Head',
                    linear_key_head_dim='Key', linear_value_head_dim='Value',
                    linear_num_key_heads='KH', linear_num_value_heads='VH',
                    linear_conv_kernel_dim='Kernel')


def invalid_constant(value):
    raise ValueError(value)


def unpack(raw):
    try:
        value = json.loads(raw, object_pairs_hook=unique,
                           parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as exc:
        raise Fault('E-ADAPTER-EXPORT','Invalid local text asset JSON.') from exc
    require(isinstance(value,dict),'Local text assets must be JSON objects.')
    return value


def pinned_file(path, expected, bound):
    try:
        require(path.is_file() and not path.is_symlink(),'Expected an ordinary local text asset.',file=path.name)
        with path.open('rb') as stream:
            raw=stream.read(bound+1)
    except OSError as exc:
        raise Fault('E-ADAPTER-EXPORT','Cannot read local text asset.',file=path.name) from exc
    require(len(raw)<=bound and hashlib.sha256(raw).hexdigest()==expected,
            'Local text asset exceeds its bound or differs from its explicit digest.',file=path.name)
    return raw


def effective_vocabulary(raw_vocab, metadata, policy, model_vocab):
    """Allow only an exact, contiguous, special-only metadata extension.

    This computes the expected consumer vocabulary, not proof of a loader's
    semantics. Tokenizer and metadata bytes remain immutable.
    """
    added = metadata.get('added_tokens_decoder', {})
    require(isinstance(added, dict), 'Expected tokenizer added token metadata.')
    new = {}
    ids = set(raw_vocab.values())
    for key, value in added.items():
        require(re.fullmatch(r'0|[1-9][0-9]*', key) and len(key) <= 12
                and isinstance(value, dict) and isinstance(value.get('content'), str),
                'Invalid tokenizer added token metadata.')
        ident, content = int(key), value['content']
        if content in raw_vocab:
            require(raw_vocab[content] == ident, 'Tokenizer metadata remaps an added token.')
        else:
            require(ident not in ids and ident < model_vocab and content and content not in new,
                    'Tokenizer metadata remaps or duplicates an added token.')
            require(set(value) == {'content', *ADDITION_FLAGS}
                    and all(value[k] is v for k,v in ADDITION_FLAGS.items()),
                    'Only exact non-normalized special metadata additions are supported.')
            new[content] = dict(id=ident, **value)
    if policy is None:
        require(not new, 'Tokenizer metadata remaps an added token.')
        return raw_vocab
    require(isinstance(policy, dict) and set(policy) == {'format', 'tokens'}
            and policy['format'] == 'axl-tokenizer-metadata-additions-1'
            and isinstance(policy['tokens'], list) and bool(policy['tokens']),
            'Expected explicit metadata-only tokenizer addition pins.')
    rows = policy['tokens']
    require(len(rows) == len(new) and len(ids) == max(ids)+1,
            'Expected a dense raw vocabulary and exact metadata addition count.')
    seen = set()
    for index, row in enumerate(rows, start=max(ids)+1):
        require(isinstance(row, dict) and set(row) == {'id', 'content', *ADDITION_FLAGS}
                and type(row['id']) is int and row['id'] == index and index < model_vocab
                and isinstance(row['content'], str) and row['content'] not in seen
                and all(row[k] is v for k,v in ADDITION_FLAGS.items())
                and new.get(row['content']) == row,
                'Metadata-only tokenizer additions differ from the explicit contiguous special-token pins.')
        seen.add(row['content'])
    return dict(raw_vocab, **{row['content']: row['id'] for row in rows})


def derive_tokenizer_metadata(outer, definition, metadata, source_raw, policy):
    """Opt-in one-field derivation, with caller-pinned exact consumer bytes.

    The publisher outer Qwen3.5 config and text-only model config select
    different built-in tokenizer classes in Transformers 5.3.0. This is
    a scoped dispatch change, not an assertion of tokenizer equivalence.
    """
    require(isinstance(policy, dict) and set(policy)=={
                'format','source_class','consumer_class','derived_sha256'}
            and policy['format']=='axl-qwen-tokenizer-dispatch-1'
            and policy['source_class']=='Qwen2Tokenizer'
            and policy['consumer_class']=='TokenizersBackend'
            and isinstance(policy['derived_sha256'],str)
            and PIN.fullmatch(policy['derived_sha256']),
            'Expected exact Qwen tokenizer dispatch derivation pins.')
    require(outer.get('model_type')=='qwen3_5'
            and outer.get('architectures')==['Qwen3_5ForConditionalGeneration']
            and definition.get('model',{}).get('type')=='BPE'
            and metadata.get('tokenizer_class')==policy['source_class']
            and unpack(source_raw)==metadata,
            'Tokenizer dispatch derivation is restricted to the pinned outer Qwen3.5 BPE tokenizer.')
    derived=dict(metadata,tokenizer_class=policy['consumer_class'])
    raw=(json.dumps(derived,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode('utf-8')
    require(len(raw)<=MAX_CONFIG_BYTES and hashlib.sha256(raw).hexdigest()==policy['derived_sha256'],
            'Derived tokenizer metadata differs from its explicit digest or byte bound.')
    return raw


def prepare(peer, pins, reader, map_path, inventory):
    """Stage pinned JSON assets within the caller's atomic merged export."""
    pin_names={'source_config_sha256',*TOKENIZER_NAMES}
    require(isinstance(pins,dict) and pin_names <= set(pins)
            and set(pins) <= pin_names|{'stop_policy','tokenizer_metadata_additions','tokenizer_dispatch'}
            and all(isinstance(pins[x],str) and PIN.fullmatch(pins[x]) for x in pin_names),
            'Expected exact local text asset SHA-256 pins.')
    # Configuration must be a consumed, declared hash-pinned AXL asset,
    # not an arbitrary adjacent file with plausible dimensions.
    candidates=[raw for raw in reader.assets.values()
                if len(raw)<=MAX_CONFIG_BYTES and hashlib.sha256(raw).hexdigest()==pins['source_config_sha256']]
    require(len(candidates)==1,'Source config digest is not uniquely bound to the checked AXL source.')
    outer=unpack(candidates[0])
    cfg=outer.get('text_config')
    require(isinstance(cfg,dict) and cfg.get('model_type')=='qwen3_5_text'
            and cfg.get('tie_word_embeddings') is True and 'auto_map' not in cfg
            and 'custom_pipelines' not in cfg and 'quantization_config' not in cfg,
            'Expected a tied, unquantized Qwen3.5 text configuration.')
    # Scope to the architecture used by the AXL Qwen text declaration;
    # a matching pin alone is not proof of general graph equivalence.
    require(all(type(cfg.get(field)) is int and cfg[field]>0 and
                cfg[field]==reader.constants.get(dim) for field,dim in SHAPE_FIELDS.items()),
            'Source text config differs from the checked AXL dimensions.')
    width,vocab=cfg['hidden_size'],cfg['vocab_size']
    require(inventory[QWEN_TEXT_NAMESPACE+'embed_tokens.weight']['shape']==[vocab,width],
            'Text vocabulary/width differs from the physical embedding.')
    layers=cfg.get('layer_types')
    require(type(cfg.get('num_hidden_layers')) is int and cfg['num_hidden_layers']==32
            and layers==['linear_attention','linear_attention','linear_attention','full_attention']*8
            and cfg.get('hidden_act')=='silu' and cfg.get('rms_norm_eps')==1e-6
            and cfg.get('attention_bias') is False and cfg.get('attention_dropout')==0
            and cfg.get('attn_output_gate') is True and cfg.get('mlp_only_layers')==[],
            'Unsupported Qwen text configuration for this declared architecture.')
    rope=cfg.get('rope_parameters')
    require(isinstance(rope,dict) and rope.get('rope_type')=='default'
            and rope.get('rope_theta')==10_000_000 and rope.get('partial_rotary_factor')==0.25
            and reader.constants.get('Rotary')==cfg['head_dim']//4
            and cfg['head_dim']%4==0,
            'Unsupported Qwen text rotary configuration.')
    for i,kind in enumerate(layers):
        prefix=QWEN_TEXT_NAMESPACE+f'layers.{i}.'
        linear=prefix+'linear_attn.in_proj_qkv.weight' in inventory
        full=prefix+'self_attn.q_proj.weight' in inventory
        require((linear,full)==(kind=='linear_attention',kind=='full_attention'),
                'Source layer topology differs from the physical inventory.',layer=i)
    source_eos=cfg.get('eos_token_id')
    require(type(source_eos) is int and 0<=source_eos<vocab,
            'Expected one valid configured EOS ID.')
    sources={name:pinned_file(map_path.parent/name,pins[name],
                              MAX_TOKENIZER_BYTES if name=='tokenizer.json' else MAX_CONFIG_BYTES)
             for name in TOKENIZER_NAMES}
    definition=unpack(sources['tokenizer.json'])
    metadata=unpack(sources['tokenizer_config.json'])
    require('auto_map' not in metadata and 'custom_pipelines' not in metadata
            and not any(key.endswith(('_file','_path')) for key in metadata)
            and metadata.get('backend') in (None,'tokenizers')
            and metadata.get('tokenizer_class') in ('Qwen2Tokenizer','Qwen2TokenizerFast',
                                                     'TokenizersBackend','PreTrainedTokenizerFast'),
            'Unsupported custom tokenizer dispatch metadata.')
    require(isinstance(definition.get('model'),dict)
            and definition['model'].get('type') in ('BPE','WordLevel'),
            'Unsupported local tokenizer model type.')
    try:
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_str(sources['tokenizer.json'].decode('utf-8'))
        actual_vocab=tokenizer.get_vocab(with_added_tokens=True)
    except Exception as exc:
        raise Fault('E-ADAPTER-EXPORT','Cannot parse local tokenizer; install the qwen-reference extra.') from exc
    ids=set(actual_vocab.values())
    require(bool(ids) and len(ids)==len(actual_vocab) and min(ids)>=0 and max(ids)<vocab,
            'Tokenizer IDs must be unique and fit the model vocabulary.')
    # The default remains fail-closed. Explicit policy pins the exact sorted
    # metadata-only rows without touching the source token IDs or source bytes.
    raw_vocab_size=len(actual_vocab)
    additions=pins.get('tokenizer_metadata_additions')
    require('tokenizer_metadata_additions' not in pins or additions is not None,
            'Expected explicit metadata-only tokenizer addition pins.')
    actual_vocab=effective_vocabulary(actual_vocab,metadata,additions,vocab)
    ids=set(actual_vocab.values())
    special=metadata.get('additional_special_tokens',[])
    extra=metadata.get('extra_special_tokens',{})
    require(isinstance(special,list) and isinstance(extra,dict)
            and all(isinstance(value,str) and value in actual_vocab
                    for value in [*special,*extra.values()]),
            'Tokenizer metadata introduces a token absent from the pinned vocabulary.')
    eos=metadata.get('eos_token')
    require(isinstance(eos,str) and eos in actual_vocab,
            'Tokenizer EOS is absent from the pinned vocabulary.')
    tokenizer_eos=actual_vocab[eos]
    if 'stop_policy' not in pins:
        require(tokenizer_eos==source_eos,
                'Tokenizer EOS differs from the checked text configuration.')
    for label in ('bos_token','pad_token','unk_token'):
        value=metadata.get(label)
        require(value is None or (isinstance(value,str) and value in actual_vocab),
                'Tokenizer special token is not in the pinned vocabulary.',token=label)
        if cfg.get(label+'_id') is not None:
            require(actual_vocab.get(value)==cfg[label+'_id'],
                    'Tokenizer special ID differs from the checked configuration.',token=label)
    # An explicit caller policy is separate from both original EOS identities.
    # No inferred vendor defaults, unrelated sampling settings or arbitrary
    # vocabulary IDs are accepted. The two IDs may coincide in other fixtures.
    policy=None
    if 'stop_policy' in pins:
        policy=pins['stop_policy']
        fields={'format','source_eos_token_id','tokenizer_eos_token_id','pad_token_id','eos_token_ids'}
        require(isinstance(policy,dict) and set(policy)==fields
                and policy['format']=='axl-caller-stop-policy-1'
                and all(type(policy[k]) is int for k in
                        ('source_eos_token_id','tokenizer_eos_token_id','pad_token_id')),
                'Expected an exact caller-pinned stop policy.')
        stops=policy['eos_token_ids']
        require(isinstance(stops,list) and 1<=len(stops)<=2
                and all(type(x) is int and x in ids for x in stops)
                and len(set(stops))==len(stops)
                and set(stops)=={source_eos,tokenizer_eos}
                and policy['source_eos_token_id']==source_eos
                and policy['tokenizer_eos_token_id']==tokenizer_eos
                and isinstance(metadata.get('pad_token'),str)
                and policy['pad_token_id']==actual_vocab.get(metadata['pad_token']),
                'Caller stop policy differs from pinned model/tokenizer identities.')
        generation={'eos_token_id':stops,'pad_token_id':policy['pad_token_id']}
        sources['generation_config.json']=(json.dumps(generation,sort_keys=True,indent=2)+'\n').encode('utf-8')
    dispatch=None
    if 'tokenizer_dispatch' in pins:
        dispatch=pins['tokenizer_dispatch']
        original_metadata=sources['tokenizer_config.json']
        sources['tokenizer_config.json']=derive_tokenizer_metadata(
            outer,definition,metadata,original_metadata,dispatch)
        sources['tokenizer_config.source.json']=original_metadata
    # Mixed source storage contains F32 adapted matrices. Publish F32 as
    # the intended local consumer dtype rather than silently rounding them.
    config=dict(cfg,architectures=['Qwen3_5ForCausalLM'],dtype='float32')
    sources['config.json']=(json.dumps(config,sort_keys=True,indent=2)+'\n').encode('utf-8')
    files={}
    for name,raw in sources.items():
        destination=peer/name
        with destination.open('xb') as dest:
            dest.write(raw)
        with destination.open('rb') as stream:
            files[name]=hashlib.file_digest(stream,'sha256').hexdigest()
        require(files[name]==hashlib.sha256(raw).hexdigest(),'Staged text asset differs.',file=name)
    report=dict(source_config_sha256=pins['source_config_sha256'],files=files,
                tokenizer_vocab_size=len(actual_vocab),tokenizer_max_id=max(ids),
                model_vocab_size=vocab,output_dtype='float32',
                tokenizer_semantic_identity_verified=False)
    if policy is not None:
        report['stop_policy']=policy
    if additions is not None:
        report['raw_tokenizer_vocab_size']=raw_vocab_size
        report['tokenizer_metadata_additions']=additions
    if dispatch is not None:
        report['tokenizer_dispatch']=dict(policy=dispatch,
            source_sha256=pins['tokenizer_config.json'],
            consumer_sha256=files['tokenizer_config.json'],
            preserved_source_file='tokenizer_config.source.json')
    return report
