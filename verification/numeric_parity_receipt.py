"""Inspect matched first-batch receipt directories; comparison only, never hardware proof."""
import argparse
import json
import math
from pathlib import Path

ATOL = 2e-6
RTOL = 2e-5

def _flatten(value, prefix=()):
    if isinstance(value,list):
        if not value:
            raise ValueError("Empty tensor")
        children=[_flatten(child,prefix+(i,)) for i,child in enumerate(value)]
        shape=children[0][0]
        if any(item[0]!=shape for item in children):
            raise ValueError("Nonrectangular tensor")
        return [len(value),*shape], [v for _,vs in children for v in vs]
    if type(value) not in (float,int) or not math.isfinite(value):
        raise ValueError("Expected finite numeric leaves")
    return [], [(prefix,value)]

def compare_tensor(reference,candidate,*,exact=False):
    """Fixed FP32 elementwise bound; all elements are checked, not aggregate means."""
    shape,left=_flatten(reference)
    other,right=_flatten(candidate)
    if shape!=other:
        raise ValueError(f"Tensor shapes differ: {shape} and {other}")
    max_abs=0.
    max_relative=None
    zeros=violations=0
    first=None
    for (idx,a),(_,b) in zip(left,right):
        delta=abs(b-a)
        if not math.isfinite(delta):
            raise ValueError("Nonfinite difference")
        max_abs=max(max_abs,delta)
        if a==0:
            zeros+=1
        else:
            relative=delta/abs(a)
            if not math.isfinite(relative):
                raise ValueError("Nonfinite relative difference")
            max_relative=relative if max_relative is None else max(max_relative,relative)
        if delta > (0 if exact else ATOL+RTOL*abs(a)):
            violations+=1
            if first is None:
                first=list(idx)
    return dict(passed=violations==0,shape=shape,count=len(left),exact=exact,max_abs=max_abs,
                max_relative=max_relative,reference_zero_count=zeros,violations=violations,
                first_violation=first)

def read_control(folder):
    from .cpu_placement_receipt import digest
    folder=Path(folder)
    receipt=json.loads((folder/'receipt.json').read_text())['f32']
    update=json.loads((folder/'f32'/'raw.update.json').read_text())
    if receipt['environment']['dtype']!='f32' or receipt['batch_ids']!=update['ids']:
        raise ValueError("Receipt is not the same FP32 first batch")
    if receipt['loss_before']!=update['loss'] or receipt['loss_after']!=update['after']:
        raise ValueError("Receipt losses differ from raw update")
    for key,field in [('initial_selected_sha256','initial_weights'),('gradient_sha256','gradients'),
                      ('updated_selected_sha256','weights'),('moments_sha256','moments')]:
        if receipt[key]!=digest(update[field]):
            raise ValueError(f"Receipt digest differs: {field}")
    shapes={'p.w1':[4,16],'p.w2':[16,3],'p.b2':[3],'p.b1':[16]}
    trainable=set(shapes)-{'p.b1'}
    frozen='p.b1'
    if (set(update['initial_weights'])!=trainable or set(update['gradients'])!=trainable or
            set(update['weights'])!=trainable|{frozen} or set(update['learning_rates'])!=trainable or
            set(update['moments'])!={'first','second'} or
            any(set(slots)!=trainable for slots in update['moments'].values())):
        raise ValueError("Unexpected trainable or optimizer leaves")
    for key in ('initial_weights','gradients','weights'):
        for name,value in update[key].items():
            if _flatten(value)[0]!=shapes[name]:
                raise ValueError(f"Unexpected tensor shape: {key}.{name}")
    for moment,slots in update['moments'].items():
        for name,value in slots.items():
            if value['shape']!=shapes[name] or _flatten(value['data'])[0]!=[math.prod(shapes[name])]:
                raise ValueError(f"Unexpected moment shape: {moment}.{name}")
    if (len(receipt['batch_ids'])!=16 or len(set(receipt['batch_ids']))!=16 or
            any(_flatten(receipt[key])[0]!=[16,3] for key in ('initial_logits','updated_logits'))):
        raise ValueError("Unexpected batch or logit shape")
    if update['weights'][frozen]!=[0.]*16 or receipt['frozen_b1_unchanged'] is not True:
        raise ValueError("Published zero-bias control failed")
    return receipt,update

def compare_controls(reference,candidate):
    """Compare two existing same-fixture receipts. This verifies numbers, not origin."""
    a,au=read_control(reference)
    b,bu=read_control(candidate)
    for key in ('source_sha256','train_sha256','batch_ids','batch_sha256','labels_sha256'):
        if a[key]!=b[key]:
            raise ValueError(f"Fixture differs: {key}")
    for key in ('torch','python','dtype'):
        if a['environment'][key]!=b['environment'][key]:
            raise ValueError(f"Environment differs: {key}")
    if au['learning_rates']!=bu['learning_rates'] or au['step']!=1 or bu['step']!=1:
        raise ValueError("Optimizer settings or update differ")
    summaries={}
    for key in ('initial_logits','updated_logits','loss_before','loss_after'):
        summaries[key]=compare_tensor(a[key],b[key])
    for key in ('initial_weights','gradients','weights'):
        for name in sorted(au[key]):
            summaries[f"{key}.{name}"]=compare_tensor(au[key][name],bu[key][name],
                                                      exact=key=='initial_weights' or name=='p.b1')
    for moment,slots in sorted(au['moments'].items()):
        for name,value in sorted(slots.items()):
            # AdamW snapshots use explicit tensor shape and flattened data.
            other=bu['moments'][moment][name]
            if value['shape']!=other['shape'] or math.prod(value['shape'])!=len(value['data']):
                raise ValueError(f"Moment shape differs: {moment}.{name}")
            summaries[f"moments.{moment}.{name}"]=compare_tensor(value['data'],other['data'])
    return dict(scope='receipt-comparison-only',actual_cuda_execution_verified=False,
                reference_device=a['environment']['device'],candidate_device=b['environment']['device'],
                atol=ATOL,rtol=RTOL,passed=all(r['passed'] for r in summaries.values()),tensors=summaries)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('candidate',type=Path)
    opt=parser.parse_args()
    try:
        result=compare_controls(opt.reference,opt.candidate)
    except (OSError,ValueError,KeyError,TypeError,OverflowError) as exc:
        result=dict(scope='receipt-comparison-only',passed=False,actual_cuda_execution_verified=False,error=str(exc))
    print(json.dumps(result,sort_keys=True,allow_nan=False,indent=2))
    return 0 if result['passed'] else 1

if __name__=='__main__':
    raise SystemExit(main())
