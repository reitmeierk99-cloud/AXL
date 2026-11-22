"""Cross-format compatibility, fresh-process SGD/AdamW resume and binary integrity."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from axl.cli import command,options
from axl.dataset import load
from axl.ir import Fault

ROOT = Path(__file__).resolve().parents[1]

def run(*args):
    return command(options(list(map(str,args))))

class StoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copytree(ROOT/"examples/hybrid13",self.root/"assets")
        self.src = self.root/"assets/hybrid.axl"
        self.binary = self.root/"base.axlw"
        self.legacy = self.root/"base.json"

    def test_next_update_and_reloaded_adapter(self):
        s = self.src.read_text()
        recipe = s[s.index("training low_rank {"):s.index("merge standalone")].strip()
        self.src.write_text(s+"\n"+recipe.replace("training low_rank","training legacy").replace(
            "from_weights pretrained",'from_model "../base.json"')+"\n")
        a = run("import-weights",self.src,"--out",self.binary,"--buffer-bytes",64)
        b = run("import-weights",self.src,"--out",self.legacy)
        self.assertEqual(a["tensor_digest"],b["tensor_digest"])
        probe = self.src.parent/"prompt.json"
        def logits(path,*extra):
            return run("predict",self.src,"--entry","Hybrid.forward","--inputs",probe,"--model",path,*extra)["result"]
        initial = logits(self.binary)
        self.assertEqual(initial,logits(self.legacy))
        checkpoint = self.root/"resume.axlc"
        def build(recipe,name,steps,*extra):
            args = ["build",str(self.src),"--recipe",recipe,"--adapter-out",str(self.root/name),"--max-steps",str(steps),*map(str,extra)]
            return args
        def factors(name):
            return load(self.root/name,"axl-adapter-1")["factors"]
        run(*build("low_rank","first.json",1,"--checkpoint",checkpoint))
        run(*build("legacy","old-first.json",1))
        self.assertEqual(factors("first.json"),factors("old-first.json"))
        fresh = build("low_rank","next.json",1,"--resume",checkpoint)
        subprocess.run([sys.executable,"-m","axl",*fresh],capture_output=True,check=True,cwd=ROOT)
        run(*build("low_rank","both.json",2))
        run(*build("legacy","old-both.json",2))
        self.assertNotEqual(factors("first.json"),factors("next.json"))
        self.assertEqual(factors("next.json"),factors("both.json"))
        self.assertEqual(factors("next.json"),factors("old-both.json"))
        cmd = ["predict",str(self.src),"--entry","Hybrid.forward","--inputs",str(probe),"--model",str(self.binary),
               "--adapter",str(self.root/"next.json")]
        fresh = json.loads(subprocess.check_output([sys.executable,"-m","axl",*cmd],cwd=ROOT))["result"]
        self.assertNotEqual(initial,fresh)
        self.assertEqual(logits(self.legacy,"--adapter",self.root/"old-both.json"),fresh)
        merged = self.root/"merged.json"
        run("merge",self.src,"--model",self.binary,"--adapter",self.root/"next.json","--verify-inputs",probe,"--out",merged)
        self.assertEqual(fresh,logits(merged))
        print(json.dumps(dict(next_update="exact",factor_values=sum(len(x["data"]) for x in factors("next.json").values()),
                              fresh_logits=sum(len(row) for batch in fresh for row in batch))))

    def test_corruption_budget_and_ties(self):
        self.src.write_text(self.src.read_text().replace("inventory_sha256","budget_mib 16 buffer_bytes 64\n    inventory_sha256"))
        plan = run("import-weights",self.src,"--plan")
        self.assertEqual((plan["import_budget_mib"],plan["import_buffer_bytes"]),(16,64))
        self.assertLess(plan["packed_payload_bytes"],plan["stored_bytes"])
        self.assertEqual(plan["execution_weight_bytes"],37632)
        run("import-weights",self.src,"--out",self.binary)
        original = self.binary.read_bytes()
        with self.assertRaises(Fault) as error:
            run("import-weights",self.src,"--budget-mib",1,"--out",self.binary)
        self.assertEqual(error.exception.data["code"],"E-MEMORY-BUDGET")
        self.assertEqual(self.binary.read_bytes(),original)
        for offset in (12,-1):
            damaged = bytearray(original)
            damaged[offset]^=1
            self.binary.write_bytes(damaged)
            with self.assertRaises(Fault):
                load(self.binary,"axl-model-2")
        self.binary.write_bytes(original)
        path = self.src.parent/"part-1.safetensors"
        raw = bytearray(path.read_bytes())
        size, = struct.unpack_from("<Q",raw)
        key,row = next((k,r) for k,r in json.loads(raw[8:8+size]).items() if k.startswith("model.layers."))
        pos = 8+size+row["data_offsets"][0]
        raw[pos]^=1
        path.write_bytes(raw)
        with self.assertRaises(Fault) as error:
            run("import-weights",self.src,"--out",self.binary)
        self.assertEqual(error.exception.data["code"],"E-WEIGHTS-PIN")
        self.assertEqual(self.binary.read_bytes(),original)

    def test_export_preserves_all_raw_tensor_hashes(self):
        a = run("import-weights",self.src,"--out",self.binary)
        b = run("export-weights",self.src,"--model",self.binary,"--out",self.root/"export")
        self.assertEqual(a["tensor_digest"],b["tensor_digest"])
        self.assertEqual(b["tensors"],56)

    def test_all_storage_dtypes_empty_and_transposed(self):
        from axl.safeweights import write_shard
        path = self.root/"mixed.axl"
        path.write_text("""module proof.mixed @v0_2
runtime cpu f32
model Mixed {
    params { h:Tensor[1;f64], wide:Tensor[3,2;f64], b:Tensor[1;f64], empty:Tensor[0;f64], one:Tensor[;f64] }
    forward(p:Self.params) { return p.wide }
}
weights mixed for Mixed.forward {
    source "mixed.safetensors" format safetensors
    map p.h = "half" map p.wide = "double" transpose map p.b = "bf"
    map p.empty = "empty" map p.one = "scalar"
}
""")
        rows = {"half":([1],"F16",struct.pack("<e",1.5)),
                "double":([2,3],"F64",struct.pack("<6d",0.1,2,3,4,5,6)),
                "bf":([1],"BF16",bytes.fromhex("803f")),
                "empty":([0],"F32",b""),"scalar":([],"F64",struct.pack("<d",2.))}
        write_shard(self.root/"mixed.safetensors",rows)
        base = self.root/"mix.axlw"
        info = run("import-weights",path,"--out",base,"--buffer-bytes",8)
        payload = load(base,"axl-model-2")
        from axl.cli import environment
        torch,_ = environment()
        leaves = payload["parameters"]["p"]
        self.assertEqual(leaves["b"].eager(torch,torch.float32).item(),1)
        self.assertEqual(leaves["h"].eager(torch,torch.float32).item(),1.5)
        self.assertEqual(leaves["one"].eager(torch,torch.float32).item(),2)
        self.assertEqual(leaves["empty"].eager(torch,torch.float32).tolist(),[])
        wide = leaves["wide"].eager(torch,torch.float32)
        self.assertEqual(wide.tolist(),torch.tensor([[.1,4],[2,5],[3,6]],dtype=torch.float32).tolist())
        before = base.read_bytes()
        wide.zero_()
        self.assertEqual(base.read_bytes(),before)
        out = run("export-weights",path,"--model",base,"--out",self.root/"export")
        self.assertEqual(out["tensor_digest"],info["tensor_digest"])
        rows["half"] = ([1],"F16",struct.pack("<e",float("nan")))
        write_shard(self.root/"mixed.safetensors",rows)
        with self.assertRaises(Fault) as failed:
            run("import-weights",path,"--out",base)
        self.assertEqual(failed.exception.data["code"],"E-WEIGHTS-VALUE")
        self.assertEqual(base.read_bytes(),before)

    def test_budget_rejects_index_before_decoding(self):
        index = self.src.parent/"model.safetensors.index.json"
        with index.open("wb") as f:
            f.truncate(3<<20)
        with self.assertRaises(Fault) as err:
            run("import-weights",self.src,"--plan","--budget-mib",16)
        self.assertEqual(err.exception.data["code"],"E-MEMORY-BUDGET")
