"""Actual metadata-only Qwen3.5-4B GGUF qualification, not model inference.

Requires exact local publisher assets, a separately built pinned llama.cpp CPU
library, and its pinned converter environment. Never fetches weights or source.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

from axl.adapter_export import QWEN_TEXT_NAMESPACE
from axl.compiler import Reader
from axl.local_text_assets import prepare
from verification.qwen_tokenizer_metadata_gate import (
    ADDITIONS, CONFIG_PIN, DISPATCH, PINS, REVISION, STOP, sha)

LLAMA_REVISION='02d8662d58ebc41bbe364f57f7ec19f0e550c790'
LLAMA_TREE='adfe13f377c5b078b790e5aaaf033eb883b95e7b'
UNUSED=2


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def classify_rows(expected, native, capacity, caller_stop):
    if (list(sorted(expected))!=list(range(len(expected))) or len(expected)>capacity
        or len(native)!=capacity or any(i!=k for k,(i,_,_,_) in enumerate(native))):
        raise ValueError('Incomplete, duplicated or unordered native vocabulary')
    mismatches=[dict(id=i,publisher=expected[i],native=t,attr=a)
                for i,a,_,t in native[:len(expected)] if t!=expected[i] or a & UNUSED]
    tail=native[len(expected):]
    invalid=[dict(id=i,text=t,attr=a,eog=e) for i,a,e,t in tail
             if a!=UNUSED or t!=f'[PAD{i}]' or e]
    native_eog=[dict(id=i,text=t,attr=a) for i,a,e,t in native if e]
    eog={r['id'] for r in native_eog}; caller=set(caller_stop)
    return dict(native_capacity=capacity,publisher_count=len(expected),
        genuine_id_mismatch_count=len(mismatches),genuine_id_mismatch_examples=mismatches[:20],
        genuine_id_mismatch_digest=digest(mismatches),unused_tail_count=len(tail)-len(invalid),
        invalid_tail_count=len(invalid),invalid_tail_examples=invalid[:20],
        first_tail=dict(id=tail[0][0],attr=tail[0][1],text=tail[0][3]) if tail else None,
        last_tail=dict(id=tail[-1][0],attr=tail[-1][1],text=tail[-1][3]) if tail else None,
        native_eog=native_eog,caller_stop_ids=caller_stop,native_only_eog_ids=sorted(eog-caller),
        caller_only_stop_ids=sorted(caller-eog),shared_stop_ids=sorted(eog&caller),
        stop_sets_equal=eog==caller)


def compare_token_probes(expected, observed):
    if not expected.keys()<=observed.keys():
        raise ValueError('Missing native token probes')
    return dict(matched=[k for k,v in expected.items() if observed[k]==v],
        mismatches=[dict(label=k,publisher_ids=v,native_ids=observed[k])
                    for k,v in expected.items() if observed[k]!=v],
        controls={k:v for k,v in observed.items() if k not in expected})


def nfc_pair(original, *, add_special, parse_special):
    """Explicit experiment only: retain original bytes and both native flags."""
    normalized = unicodedata.normalize('NFC', original)
    return dict(original=original, normalized=normalized,
                original_sha256=hashlib.sha256(original.encode('utf-8')).hexdigest(),
                normalized_sha256=hashlib.sha256(normalized.encode('utf-8')).hexdigest(),
                flags=dict(add_special=add_special, parse_special=parse_special))


def classify_nfc(pairs, expected, reference_nfc, native_raw, native_nfc):
    """Do not classify a native match as a repair if HF itself changed."""
    if any(pairs.keys()!=table.keys() for table in (expected, reference_nfc, native_raw, native_nfc)):
        raise ValueError('Incomplete NFC comparison')
    changed=[k for k in pairs if reference_nfc[k]!=expected[k]]
    remaining=[k for k in pairs if native_nfc[k]!=expected[k]]
    repairs=[k for k in pairs if k not in changed and native_raw[k]!=expected[k]
             and native_nfc[k]==expected[k]]
    regressions=[k for k in pairs if k not in changed and native_raw[k]==expected[k] and native_nfc[k]!=expected[k]]
    # All synthetic inputs and token sequences are reproducible from the
    # pinned gate; keep compact per-probe digests and explicit witnesses.
    probes={}
    for k,pair in pairs.items():
        ids=dict(publisher_original_ids=expected[k],publisher_normalized_ids=reference_nfc[k],
                 native_original_ids=native_raw[k],native_normalized_ids=native_nfc[k])
        probes[k]=dict(flags=pair['flags'],original_sha256=pair['original_sha256'],
                       normalized_sha256=pair['normalized_sha256'],
                       id_sha256={name:digest(value) for name,value in ids.items()})
        if k in changed or k in remaining or k in ('nfd_accent','composed','compat'):
            probes[k].update(original=pair['original'],normalized=pair['normalized'],**ids)
    return dict(probe_count=len(pairs),reference_changed=changed,repaired=repairs,
                regressions=regressions,remaining_mismatches=remaining,
                all_probes_match=not changed and not remaining,probes=probes)


def compare_stop_decisions(rows, caller_stop):
    """Enumerate decisions, not a native generation loop or sampler."""
    if len(set(caller_stop))!=len(caller_stop) or not set(caller_stop)<={r[0] for r in rows}:
        raise ValueError('Invalid caller stop IDs')
    counts=dict(both_continue=0,both_stop=0,caller_only_stop=0,native_only_stop=0)
    disagreements=[]
    caller=set(caller_stop)
    for i,_,eog,_ in rows:
        stop=i in caller
        key=('both_stop' if stop and eog else 'both_continue' if not stop and not eog
             else 'caller_only_stop' if stop else 'native_only_stop')
        counts[key]+=1
        if stop!=eog:
            disagreements.append(dict(id=i,caller_stop=stop,native_eog=eog))
    return dict(counts=counts,disagreements=disagreements)


def run(assets, llama, build, converter, nfc_experiment=False):
    import tokenizers, transformers
    from transformers import AutoTokenizer
    assert (transformers.__version__,tokenizers.__version__)==('5.3.0','0.22.2')
    assert {name:sha(assets/name) for name in PINS}==PINS
    assert subprocess.check_output(['git','-C',str(llama),'rev-parse','HEAD'],text=True).strip()==LLAMA_REVISION
    assert subprocess.check_output(['git','-C',str(llama),'rev-parse','HEAD^{tree}'],text=True).strip()==LLAMA_TREE
    assert not subprocess.check_output(['git','-C',str(llama),'status','--porcelain','--untracked-files=no'],text=True).strip()
    example=Path(__file__).resolve().parents[1]/'examples/qwen35-text'
    assert sha(example/'config.json')==CONFIG_PIN
    src=example/'text.axl'; reader=Reader(src.read_text(),src); reader.compile()
    inventory={k:{} for k in json.loads((example/'model.safetensors.index.json').read_text())['weight_map']
               if k.startswith(QWEN_TEXT_NAMESPACE)}
    assert len(inventory)==426
    inventory[QWEN_TEXT_NAMESPACE+'embed_tokens.weight']['shape']=[reader.constants['Vocab'],reader.constants['Width']]
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
    deps=json.loads(subprocess.check_output([str(converter),'-c',
        "import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.version.split()[0],**{p:m.version(p) for p in ['torch','transformers','tokenizers','numpy','sentencepiece','protobuf','pyyaml','requests','tqdm','regex','jinja2']}}))"],env=env,text=True))
    assert deps==dict(python='3.12.14',torch='2.11.0+cpu',transformers='4.57.6',
                      tokenizers='0.22.2',numpy='2.2.6',sentencepiece='0.2.3',protobuf='7.37.1',
                      pyyaml='6.0.5',requests='2.34.2',tqdm='4.70.2',regex='2027.1.1',jinja2='3.1.6')
    cache=(build/'CMakeCache.txt').read_text()
    for key,value in {'CMAKE_BUILD_TYPE:STRING':'Release','GGML_CUDA:BOOL':'OFF','GGML_NATIVE:BOOL':'OFF','GGML_OPENMP:BOOL':'OFF','BUILD_SHARED_LIBS:BOOL':'ON'}.items():
        assert f'{key}={value}' in cache.splitlines(),key
    assert f'CMAKE_HOME_DIRECTORY:INTERNAL={llama}' in cache.splitlines()
    lib=build/'bin'
    with TemporaryDirectory() as temporary:
        root=Path(temporary); peer=root/'staged'; publisher=root/'publisher'; peer.mkdir(); publisher.mkdir()
        shutil.copyfile(example/'config.json',publisher/'config.json')
        for name in PINS: shutil.copyfile(assets/name,publisher/name)
        report=prepare(peer,dict(source_config_sha256=CONFIG_PIN,stop_policy=STOP,
                    tokenizer_metadata_additions=ADDITIONS,tokenizer_dispatch=DISPATCH,
                    **{name:pin for name,pin in PINS.items() if name.endswith('.json')}),
                    reader,assets/'map.json',inventory)
        assert report['model_vocab_size']==248320 and report['tokenizer_vocab_size']==248077
        ref=AutoTokenizer.from_pretrained(str(publisher),local_files_only=True,trust_remote_code=False)
        staged=AutoTokenizer.from_pretrained(str(peer),local_files_only=True,trust_remote_code=False)
        assert ref.get_vocab()==staged.get_vocab() and ref.chat_template==staged.chat_template
        assert ref.chat_template.encode()==(assets/'chat_template.jinja').read_bytes()
        expected_vocab={v:k for k,v in ref.get_vocab().items()}
        assert len(expected_vocab)==248077 and sorted(expected_vocab)==list(range(248077))
        assert len(list(peer.iterdir()))==5 and not list(peer.glob('*.safetensors'))
        gguf=root/'vocab.gguf'
        subprocess.run([str(converter),str(llama/'convert_hf_to_gguf.py'),str(peer),'--vocab-only','--outtype','f32','--outfile',str(gguf)],
                       env=env,check=True,stdout=sys.stderr,timeout=240)
        with gguf.open('rb') as f: magic,version,tensors,kv=struct.unpack('<4sIQQ',f.read(24))
        assert magic==b'GGUF' and version==3 and tensors==0
        # The exact pinned library is exercised through its public C API.
        probe=root/'probe'
        subprocess.run(['c++','-std=c++17','-O2',str(Path(__file__).with_name('qwen_gguf_vocab_probe.cpp')),
                      '-I'+str(llama/'include'),'-I'+str(llama/'ggml/include'),'-L'+str(lib),
                        '-Wl,-rpath,'+str(lib),'-lllama','-o',str(probe)],check=True,timeout=60)
        samples=['123 4567 89.01',"I'm testing don't won't.",'CamelCase XMLHttpRequest HTTP200',
                 '  spaces\tand\r\n punctuation?! ','Café élan 中文 مرحبا','😀 🚀',
                 'नमस्ते','किताब','مُحَمَّد','a̸b','שָׁלוֹם']
        lines=[]; expected={}; input_hashes={}; flags={}
        def add(label,s,add_special=False,parse_special=True,compare=True):
            data=s.encode(); lines.append(f'{label}\t{int(add_special)}\t{int(parse_special)}\t{data.hex()}')
            input_hashes[label]=hashlib.sha256(data).hexdigest()
            flags[label]=dict(add_special=add_special,parse_special=parse_special)
            if compare:
                ids=ref.encode(s,add_special_tokens=add_special)
                assert ids==staged.encode(s,add_special_tokens=add_special)
                expected[label]=ids
        for i,s in enumerate(samples): add(f'plain_{i}',s,parse_special=False)
        add('plain_add_special',samples[0],add_special=True,parse_special=False)
        # Separate normalization controls from a mixed-language mismatch.
        for label, sample in [('nfc_accent','é'),('nfd_accent','e\u0301'),
                ('nfc_word',' élan'),('nfd_word',' e\u0301lan')]:
            add(label,sample,parse_special=False)
        add('role_parse','<|im_start|>user\nHello<|im_end|>')
        add('role_literal','<|im_start|>user\nHello<|im_end|>',parse_special=False,compare=False)
        for row in ADDITIONS['tokens']:
            add('special_'+str(row['id']),row['content'])
            add('embedded_'+str(row['id']),'A'+row['content']+'B')
        simple=[{'role':'system','content':'Answer briefly.'},{'role':'user','content':'What is 2 + 2?'}]
        tools=[dict(type='function',function=dict(name='lookup',description='Fixture only',parameters=dict(type='object',properties={'key':{'type':'string'}},required=['key'])))]
        tool_turn=simple+[dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name='lookup',arguments={'key':'fixture'}))]),dict(role='tool',content='4')]
        for label,history,opts in [('ordinary',simple,{}),('thinking_on',simple,{'enable_thinking':True}),
                ('thinking_off',simple,{'enable_thinking':False}),('tool_turn',tool_turn,{'tools':tools,'enable_thinking':False})]:
            a=ref.apply_chat_template(history,tokenize=False,add_generation_prompt=True,**opts)
            b=staged.apply_chat_template(history,tokenize=False,add_generation_prompt=True,**opts)
            assert a==b
            add('hf_render_'+label,a)
        nfc_pairs={}; original_reference={}; normalized_reference={}
        if nfc_experiment:
            # In the native literal-marker mode, the independent Rust backend
            # explicitly encodes special markers as literal text; non-special
            # added tokens retain their original semantics. Compare, not assume.
            backend=tokenizers.Tokenizer.from_str(ref.backend_tokenizer.to_str())
            staged_backend=tokenizers.Tokenizer.from_str(staged.backend_tokenizer.to_str())
            def nfc_add(label,s,parse=True,auto=False):
                pair=nfc_pair(s,add_special=auto,parse_special=parse)
                nfc_pairs[label]=pair
                backend.encode_special_tokens=not parse
                staged_backend.encode_special_tokens=not parse
                originals=backend.encode(s,add_special_tokens=auto).ids
                normalized=backend.encode(pair['normalized'],add_special_tokens=auto).ids
                assert originals==staged_backend.encode(s,add_special_tokens=auto).ids
                assert normalized==staged_backend.encode(pair['normalized'],add_special_tokens=auto).ids
                if parse:
                    assert originals==ref.encode(s,add_special_tokens=auto)
                    assert normalized==ref.encode(pair['normalized'],add_special_tokens=auto)
                original_reference[label]=originals
                normalized_reference[label]=normalized
                add('nfc_raw_'+label,s,auto,parse,compare=False)
                add('nfc_pre_'+label,pair['normalized'],auto,parse,compare=False)
            for label,s in [('nfd_accent','e\u0301'),('mixed',samples[4]),('reordered','a\u0315\u0300'),
                            ('angstrom','A\u030a'),('hangul','\u1100\u1161\u11a8'),
                            ('devanagari','\u0915\u093c'),('arabic','ا\u0654'),
                            ('hebrew',samples[10]),('emoji','👩🏽‍💻️'),('compat','Ａ Ⅳ ﬀ'),
                            ('literal','  e\u0301\t\r\n '),('composed','é')]:
                nfc_add(label,s,False)
            nfc_add('auto','e\u0301',False,True)
            metadata=json.loads((assets/'tokenizer_config.json').read_text())['added_tokens_decoder']
            # This experiment is narrowed to the exact pinned marker metadata.
            assert all(not v['normalized'] and not v['lstrip'] and not v['rstrip']
                       and not v['single_word'] and v['content'].isascii() for v in metadata.values())
            for key,value in sorted(metadata.items(),key=lambda item:int(item[0])):
                marker=value['content']
                for parse in (True,False):
                    nfc_add('marker_'+key+('_parse' if parse else '_literal'),
                            'e\u0301'+marker+'\u0301 A\u030a',parse)
            for label,history,opts in [('ordinary',simple,{}),('thinking_on',simple,{'enable_thinking':True}),
                   ('thinking_off',simple,{'enable_thinking':False}),('tool_turn',tool_turn,{'tools':tools,'enable_thinking':False})]:
                # Same template, same content across consumers. Add decomposed
                # text in the user turn before rendering, not after the fact.
                localized=[dict(x) for x in history]
                localized[1]['content']='Café e\u0301lan; '+localized[1]['content']
                a=ref.apply_chat_template(localized,tokenize=False,add_generation_prompt=True,**opts)
                b=staged.apply_chat_template(localized,tokenize=False,add_generation_prompt=True,**opts)
                assert a==b
                nfc_add('chat_'+label,a)
        source=root/'probes.tsv'; source.write_text('\n'.join(lines)+'\n')
        out=root/'native.tsv'
        with out.open('w') as f:
            subprocess.run([str(probe),str(gguf),str(source)],env=env,stdout=f,check=True,timeout=180)
        rows=[]; observed={}; native_meta=None
        for line in out.read_text().splitlines():
            fields=line.split('\t')
            if fields[0]=='M' and len(fields)==10 and native_meta is None:
                _,n,params,bos,eos,eot,pad,add_bos,add_eos,template=fields
                native_meta=dict(capacity=int(n),n_params=int(params),bos=int(bos),eos=int(eos),eot=int(eot),pad=int(pad),
                                 add_bos=bool(int(add_bos)),add_eos=bool(int(add_eos)),template_sha256=hashlib.sha256(bytes.fromhex(template)).hexdigest())
            elif fields[0]=='V' and len(fields)==5:
                _,i,attr,eog,t=fields
                rows.append((int(i),int(attr),bool(int(eog)),bytes.fromhex(t).decode('utf-8')))
            elif fields[0]=='T' and len(fields)==5:
                _,label,a,p,ids=fields
                assert label not in observed and flags[label]==dict(add_special=bool(int(a)),parse_special=bool(int(p)))
                observed[label]=[int(i) for i in ids.split(',')] if ids else []
            else: raise ValueError('Invalid native probe output')
        assert native_meta and native_meta['capacity']==248320
        assert observed.keys()==flags.keys()
        comparison=classify_rows(expected_vocab,rows,248320,STOP['eos_token_ids'])
        probes=compare_token_probes(expected,observed)
        assert PINS=={name:sha(assets/name) for name in PINS}
        assert report['files']=={name:sha(peer/name) for name in report['files']}
        result=dict(scope='vocab-only GGUF; no weights, no model/context execution',
            publisher_revision=REVISION,asset_sha256=PINS,staged_asset_sha256=report['files'],
            llama_cpp_revision=LLAMA_REVISION,llama_cpp_tree=LLAMA_TREE,converter_dependencies=deps,
            native_library_sha256=sha(lib/'libllama.so'),native_compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
            reference_dependencies=dict(transformers=transformers.__version__,tokenizers=tokenizers.__version__,python=sys.version.split()[0]),
            gguf=dict(version=version,tensors=tensors,metadata_kv=kv,bytes=gguf.stat().st_size,sha256=sha(gguf)),
            native_metadata=native_meta,vocab=comparison,
            metadata_only_special_rows=[dict(id=i,text=t,attr=a,eog=e) for i,a,e,t in rows[248070:248077]],
            normalization_controls={k:dict(publisher_ids=expected[k],native_ids=observed[k]) for k in
                                    ('nfc_accent','nfd_accent','nfc_word','nfd_word')},
            source_normalizer=json.loads((assets/'tokenizer.json').read_text())['normalizer'],
            probe_comparison=probes,probe_input_sha256=input_hashes,
            probe_flags=flags,publisher_probe_ids_sha256=digest(expected),native_probe_ids_sha256=digest(observed),
            native_vocab_rows_sha256=digest(rows),template_bytes_equal=native_meta['template_sha256']==PINS['chat_template.jinja'],
            jinja_render_equivalence_verified=False,original_assets_unchanged=True,
            full_model_inference_verified=False,device_fit_verified=False)
        if nfc_experiment:
            native_raw={k:observed['nfc_raw_'+k] for k in nfc_pairs}
            native_nfc={k:observed['nfc_pre_'+k] for k in nfc_pairs}
            result['nfc_experiment']=dict(
                normalization='explicit Python unicodedata NFC on caller string',
                unicode_version=unicodedata.unidata_version,
                literal_reference_mode='Rust Tokenizer.encode_special_tokens=True',
                **classify_nfc(nfc_pairs,original_reference,normalized_reference,native_raw,native_nfc))
            result['stop_decision_comparison']=compare_stop_decisions(rows,STOP['eos_token_ids'])
            result['production_normalization_enabled']=False
            result['native_generation_stop_behavior_verified']=False
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('assets','llama','build','converter'): p.add_argument(name,type=Path)
    p.add_argument('--nfc-experiment',action='store_true',help='Run the explicit caller NFC/stop decision experiment, without changing runtime behavior')
    args=p.parse_args()
    print(json.dumps(run(args.assets.resolve(),args.llama.resolve(),args.build.resolve(),args.converter.absolute(),args.nfc_experiment),sort_keys=True,indent=2,ensure_ascii=False))
