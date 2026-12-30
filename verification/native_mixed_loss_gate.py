"""Qualify checked mixed CPU prefix and tied loss across all 32 synthetic blocks."""
import argparse
from functools import partial
import json
from pathlib import Path
from axl.mixed_storage import NativeMixedPlan
from verification.mixed_storage_gate import tiny_receipt

EX=Path(__file__).resolve().parents[1]/'examples/qwen35-text'

def receipt(example=EX):
    candidate=partial(NativeMixedPlan,projection_tile=5,gather_rows=3,
                      loss_rows=3,vocab_tile=7,eval_examples=1)
    result=tiny_receipt(example,plan_type=candidate,native_loss=True)
    result.update(native_prefix_dispatch=True,native_loss_verified=True,
                  native_checkpoint_verified=False,public_training_mode=False,
                  scope='Native checked CPU prefix and tiled tied CE, pooled no-grad evaluation, manual replay.')
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    r=receipt()
    opt.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    return 0 if r['passed'] else 1

if __name__=='__main__':
    raise SystemExit(main())
