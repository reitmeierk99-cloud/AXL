"""Isolate output-head and grouped-KV allocations in fresh CPU processes."""
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def worker(kind, optimized):
    from axl.cli import environment
    from axl.compiler import Reader
    from axl.decode import SequenceCache
    from axl.framework import peak_rss
    from axl.runtime import execute, execution_precision
    torch,_ = environment()
    with torch.inference_mode(), execution_precision("f32"):
        torch.ones(128).sum()
        if kind=="output_head":
            reader = Reader("module mem @v0_2 fn logits[B:dim,T:dim](x:Tensor[B,T,16;f64],w:Tensor[16,16384;f64]) { return x @ w }","probe.axl")
            program = reader.compile()
            args = [torch.ones(1,512,16),torch.ones(16,16384)]
            before = peak_rss()
            scores = execute(program,program["logits"],args,torch,reader,last_only=optimized)
            size = scores.numel()*scores.element_size()
            checksum = float(scores[:,-1].sum())
        else:
            cache = SequenceCache(({},{}))
            # Simulate two KV sites growing from 4096 to 8192 positions.
            x = torch.ones(1,2,4096,64)
            before = peak_rss()
            for position in (0,4096):
                cache.position = position
                for key in ("k","v"):
                    chunk = x if optimized else x.repeat_interleave(4,dim=1)
                    table = cache.append_heads(key,chunk)
            size = cache.kv_bytes()
            checksum = float(table[0,0,-1].sum())
        return dict(mode="optimized" if optimized else "baseline",probe=kind,tensor_bytes=size,
                    process_peak_bytes=peak_rss(),prior_peak_bytes=before,checksum=checksum)


if __name__=="__main__":
    if len(sys.argv)==3:
        print(json.dumps(worker(sys.argv[1],sys.argv[2]=="1")))
    else:
        rows = [json.loads(subprocess.check_output([sys.executable,__file__,kind,str(mode)]))
                for kind in ("output_head","kv") for mode in (0,1)]
        for a,b in (rows[:2],rows[2:]):
            assert a["checksum"]==b["checksum"]
        print(json.dumps(rows,indent=2))

