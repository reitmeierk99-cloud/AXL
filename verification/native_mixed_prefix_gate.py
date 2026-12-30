"""Qualify the internal native mixed packed prefix; no CLI mode or native checkpoint."""
import argparse
from functools import partial
import json
from pathlib import Path

from axl.mixed_storage import NativeMixedPlan
from verification.mixed_storage_gate import tiny_receipt

EX = Path(__file__).resolve().parents[1]/'examples/qwen35-text'


def receipt(example=EX):
    candidate=partial(NativeMixedPlan,projection_tile=5,gather_rows=3)
    result=tiny_receipt(example,plan_type=candidate)
    result.update(native_prefix_dispatch=True, native_checkpoint_verified=False,
                  native_loss_verified=False, public_training_mode=False,
                  scope='Actual native runtime.execute prefix; experimental tiled CE and manual two-update state replay.')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    result=receipt()
    opt.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
