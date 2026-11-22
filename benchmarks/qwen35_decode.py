"""Command-line convenience wrapper for the shipped AXL framework comparison."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from axl.compiler import Reader
from axl.framework import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[8,64])
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    opts = parser.parse_args()
    if opts.tokens < 2 or opts.repeats < 1 or min(opts.prompt_lengths) < 1:
        parser.error("Use positive lengths and repeats and at least two output IDs.")
    path = ROOT/"examples/qwen35-text/performance.axl"
    reader = Reader(path.read_text(),path)
    reader.compile()
    spec = dict(reader.benchmarks["decode"],tokens=opts.tokens,repeats=opts.repeats)
    probes = [[(11*i+7)%43 for i in range(length)] for length in opts.prompt_lengths]
    print(json.dumps(run(path.parent,spec,probes),indent=2))

