"""Generate two local checkpoints and measure each import in a fresh CPU process."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def resident():
    if sys.platform.startswith("linux"):
        info = dict(line.split(":",1) for line in Path("/proc/self/status").read_text().splitlines())
        return tuple(int(info[k].split()[0])*1024 for k in ("VmRSS","VmHWM"))
    if sys.platform=="win32":
        from shard_memory import memory
        data = memory()
        return data.working,data.peak
    raise SystemExit("Working-set benchmark requires Linux or Windows.")

def worker(folder):
    from axl.cli import command,environment,options
    torch,_ = environment()
    torch.aminmax(torch.zeros(16,dtype=torch.float32))
    source = folder/"weights.axl"
    args = ["import-weights",str(source),"--budget-mib","16"]
    plan = command(options(args+["--plan"]))
    before,prior_peak = resident()
    run = command(options(args+["--out",str(folder/"base.axlw")]))
    _,peak = resident()
    growth = max(0,peak-before)
    budget = 16<<20
    assert plan["stored_bytes"]>budget>=growth,(before,prior_peak,peak)
    print(json.dumps(dict(payload_bytes=plan["stored_bytes"],buffer_bytes=plan["import_buffer_bytes"],
                          estimated_working_bytes=run["estimated_import_working_bytes"],budget_bytes=budget,
                          warm_resident_bytes=before,prior_peak_bytes=prior_peak,peak_resident_bytes=peak,
                          peak_above_warm_bytes=growth)))

def fixture(folder,mib):
    n = (mib<<20)//4
    (folder/"weights.axl").write_text(f"""module proof.memory @v0_2
model Table {{
    params {{ w:Tensor[{n};f64] }}
    forward(p:Self.params) {{ return sum_all(p.w) }}
}}
weights weights for Table.forward {{
    source "table.safetensors" format safetensors map p.w = "weight"
}}
""")
    header = json.dumps(dict(weight=dict(dtype="F32",shape=[n],data_offsets=[0,n*4]))).encode()
    header += b" "*(-len(header)%8)
    block = struct.pack("<f",0.125)*(1<<18)
    with (folder/"table.safetensors").open("wb") as out:
        out.write(struct.pack("<Q",len(header))+header)
        for _ in range(mib):
            out.write(block)

if __name__=="__main__":
    if len(sys.argv)==2:
        worker(Path(sys.argv[1]))
    else:
        rows = []
        for size in (32,128):
            with tempfile.TemporaryDirectory() as name:
                folder = Path(name)
                fixture(folder,size)
                result = subprocess.check_output([sys.executable,__file__,name],text=True)
                rows.append(json.loads(result))
        print(json.dumps(rows,indent=2))
