"""File-format goldens and an independent equation-level hybrid decoder oracle."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from axl.cli import command,environment,options
from axl.compiler import Reader
from axl.dataset import bind_model_payload,load
from axl.ir import Fault
from axl.runtime import execute


ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"/"hybrid13"


def run(*args):
    return command(options(list(map(str,args))))


def external(directory,torch,dtype):
    """Separate decoder for the oracle; keys and shapes come from external headers."""
    tensors,hashes = {},{}
    for path in sorted(directory.glob("*.safetensors")):
        raw = path.read_bytes()
        size, = struct.unpack_from("<Q",raw)
        for key,desc in json.loads(raw[8:8+size]).items():
            start,stop = desc["data_offsets"]
            payload = raw[8+size+start:8+size+stop]
            code = {"F16":"e","F32":"f","F64":"d"}[desc["dtype"]]
            values = struct.unpack("<"+code*math.prod(desc["shape"]),payload)
            tensors[key] = torch.tensor(values,dtype=dtype).reshape(desc["shape"]).requires_grad_()
            hashes[key] = hashlib.sha256(payload).hexdigest()
    return tensors,hashes


def reference(tokens,w,torch):
    """Text-only prefill, zero initial state. Local linear layers use an affine matrix recurrence."""
    F = torch.nn.functional
    emb = w["model.embed_tokens.weight"]
    x = F.embedding(tokens,emb)
    states = []
    def norm(x,weight,offset=True):
        return F.rms_norm(x,(x.size(-1),),weight+1 if offset else weight,eps=1e-6)
    def heads(x,h):
        return x.unflatten(-1,(h,-1)).transpose(1,2)
    for i in range(4):
        root = f"model.layers.{i}."
        def linear(t,name):
            return F.linear(t,w[root+name+".weight"])
        n = norm(x,w[root+"input_layernorm.weight"])
        if i<3:
            p = "linear_attn."
            projected = linear(n,p+"in_proj_qkv")
            kernel = w[root+p+"conv1d.weight"][:,0]
            # Temporal shifts form an independently evaluated causal FIR filter.
            pad = F.pad(projected,(0,0,kernel.size(1)-1,0))
            mixed = F.silu((pad.unfold(1,kernel.size(1),1)*kernel).sum(-1))
            q,k,v = mixed.split((4,4,8),dim=-1)
            q,k = [heads(a,1).expand(-1,2,-1,-1) for a in (q,k)]
            q,k = [a/(1e-6+a.square().sum(-1,keepdim=True)).sqrt() for a in (q,k)]
            v = heads(v,2)
            decay = torch.exp(-w[root+p+"A_log"].exp()*F.softplus(linear(n,p+"in_proj_a")+w[root+p+"dt_bias"]))
            beta = linear(n,p+"in_proj_b").sigmoid()
            state = n.new_zeros(n.size(0),2,4,4)
            eye = torch.eye(4,dtype=n.dtype)
            sequence = []
            for t in range(n.size(1)):
                col,row = k[:,:,t,:,None],v[:,:,t,None,:]
                b = beta[:,t,:,None,None]
                transition = decay[:,t,:,None,None]*(eye-b*(col@col.transpose(-1,-2)))
                state = transition@state+b*(col@row)
                sequence.append(((q[:,:,t,None,:]@state)/2).squeeze(-2))
            y = norm(torch.stack(sequence,2),w[root+p+"norm.weight"],False)
            y = y*F.silu(heads(linear(n,p+"in_proj_z"),2))
            y = linear(y.transpose(1,2).flatten(2),p+"out_proj")
        else:
            p = "self_attn."
            q,gate = heads(linear(n,p+"q_proj"),2).chunk(2,-1)
            k,v = [heads(linear(n,p+name),1) for name in ("k_proj","v_proj")]
            q,k = [norm(a,w[root+p+name+".weight"]) for a,name in ((q,"q_norm"),(k,"k_norm"))]
            def rotate(a):
                # With a 2-wide rotary prefix this is exactly complex rotation by position.
                z = torch.complex(a[...,0],a[...,1])
                angles = torch.arange(a.size(2),dtype=a.dtype)
                z = z*torch.polar(torch.ones_like(angles),angles)
                return torch.cat((torch.view_as_real(z),a[...,2:]),-1)
            y = F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True,enable_gqa=True)
            y = linear((y*gate.sigmoid()).transpose(1,2).flatten(2),p+"o_proj")
        skip = x+y
        n = norm(skip,w[root+"post_attention_layernorm.weight"])
        x = skip+linear(F.silu(linear(n,"mlp.gate_proj"))*linear(n,"mlp.up_proj"),"mlp.down_proj")
        states.append(x)
    return states,F.linear(norm(x,w["model.norm.weight"]),emb)


class PortableHybrid(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.assets = self.root/"source"
        shutil.copytree(EX,self.assets)
        self.src = self.assets/"hybrid.axl"
        self.model = self.root/"native.json"

    def test_golden_ids_boundaries_and_asset_pin(self):
        cases = [("",[]),("hello",[262]),(" hello",[264]),("hé🙂",[107,265,243,162,156,133]),
                 ("hihi",[263,263]),("hel lo",[260,35,111,114]),("<s>hi</s>",[0,263,1]),
                 ("<turn><pad>",[266,2]),("e\u0301",[104,207,132])]
        for text,ids in cases:
            with self.subTest(text=text):
                result = run("tokenize",self.src,"--text",text,"--special")
                self.assertEqual(result["ids"],ids)
                self.assertEqual(result["utf8_hex"],text.encode().hex())
        self.assertEqual(run("tokenize",self.src,"--text","<s>")["ids"],[63,118,65])
        self.assertEqual(run("preview",self.src,"--recipe","adapt","--limit","1")["specials"],{"BOS":0,"EOS":1,"PAD":2})
        path = self.assets/"tokenizer.json"
        path.write_bytes(path.read_bytes()+b" ")
        with self.assertRaises(Fault) as error:
            run("check",self.src)
        self.assertEqual(error.exception.data["code"],"E-ASSET-PIN")

    def test_round_trip_all_shards_and_ties(self):
        t,_ = environment()
        plan = run("import-weights",self.src,"--plan")
        self.assertEqual((plan["external_keys"],plan["independent_leaves"],plan["shards"]),(56,55,2))
        run("import-weights",self.src,"--out",self.model)
        out = self.root/"export"
        run("export-weights",self.src,"--model",self.model,"--out",out)
        self.assertEqual(external(self.assets,t,t.float64)[1],external(out,t,t.float64)[1])
        index = self.assets/"model.safetensors.index.json"
        mapping = json.loads(index.read_bytes())["weight_map"]
        shard = self.assets/mapping["lm_head.weight"]
        raw = bytearray(shard.read_bytes())
        size = int.from_bytes(raw[:8],"little")
        header = json.loads(raw[8:8+size])
        raw[8+size+header["lm_head.weight"]["data_offsets"][0]] ^= 1
        shard.write_bytes(raw)
        before = self.model.read_bytes()
        with self.assertRaises(Fault) as error:
            run("import-weights",self.src,"--out",self.model)
        self.assertEqual(error.exception.data["code"],"E-WEIGHTS-ALIAS")
        self.assertEqual(self.model.read_bytes(),before)

    def test_wrong_orientation_missing_extra_and_shard_assignment(self):
        original = self.src.read_text()
        self.src.write_text(original.replace('gate_proj.weight" transpose','gate_proj.weight"'))
        with self.assertRaises(Fault) as error:
            run("import-weights",self.src,"--plan")
        self.assertEqual(error.exception.data["code"],"E-WEIGHTS-SHAPE")
        self.src.write_text(original)
        path = self.assets/"model.safetensors.index.json"
        keys = json.loads(path.read_bytes())["weight_map"]
        for bad in (dict(list(keys.items())[1:]),dict(keys,extra="part-1.safetensors"),
                    dict(keys,**{"model.norm.weight":"../outside.safetensors"})):
            path.write_text(json.dumps({"weight_map":bad}))
            with self.assertRaises(Fault):
                run("import-weights",self.src,"--plan")

    def test_hybrid_layers_logits_greedy_and_gradients(self):
        torch,env = environment()
        run("import-weights",self.src,"--out",self.model)
        reader = Reader(self.src.read_text(),self.src)
        fn = reader.compile()["Hybrid.forward"]
        w,_ = external(self.assets,torch,torch.float64)
        ids = [[0,262,265,243,162],[0,264,263,107,1]]
        args,leaves,_ = bind_model_payload(load(self.model,"axl-model-2"),{"tokens":ids},reader,fn,torch,env)
        pairs = [("p.embed","model.embed_tokens.weight",False),("p.l0.qkv","model.layers.0.linear_attn.in_proj_qkv.weight",True),
                 ("p.l1.log_a","model.layers.1.linear_attn.A_log",False),("p.l3.q","model.layers.3.self_attn.q_proj.weight",True)]
        for name,_,_ in pairs:
            leaves[name].requires_grad_()
        actual = []
        def trace(f,slot,ins,value):
            if f is fn and ins.op in ("FullBlock.forward","LinearBlock.forward"):
                actual.append(value)
        logits = execute(reader.functions,fn,args,torch,reader,trace=trace)
        gold,expected = reference(args[1],w,torch)
        self.assertEqual(len(actual),4)
        errors = [(a-b).abs().max().item() for a,b in zip(actual+[logits],gold+[expected])]
        self.assertLess(max(errors),1e-10)
        g1 = torch.autograd.grad(logits.square().mean(),[leaves[n] for n,_,_ in pairs])
        g2 = torch.autograd.grad(expected.square().mean(),[w[n] for _,n,_ in pairs])
        grads = [(a-(b.T if transpose else b)).abs().max().item() for a,b,(_,_,transpose) in zip(g1,g2,pairs)]
        self.assertLess(max(grads),1e-10)
        result = run("generate",self.src,"--model",self.model,"--prompt","hello")
        tokens,chosen = [0,262],[]
        with torch.no_grad():
            for _ in range(3):
                _,scores = reference(torch.tensor([tokens]),w,torch)
                scores[0,-1,[0,2,266]] = -math.inf
                choice = scores[0,-1].argmax().item()
                chosen.append(choice)
                if choice==1:
                    break
                tokens.append(choice)
        self.assertEqual(result["generated_ids"],chosen)
        print(json.dumps(dict(layer_errors=errors[:4],logit_error=errors[-1],logits=logits.numel(),gradient_errors=grads,greedy=chosen)))

    def test_run_from_external_weights_and_sealed_assets(self):
        report = run("workflow",self.src,"--runs-dir",self.root/"runs")
        trained = report["stages"]["trained"]
        self.assertTrue(report["passed"])
        self.assertLess(trained["last_epoch"]["validation_loss"],trained["first_epoch"]["validation_loss"])
        saved = load(Path(trained["output"]["path"]),"axl-model-2")
        self.assertEqual(saved["text_contract"]["format"],"axl-text-2")
        path = report["stages"]["released"]["output"]["path"]
        self.assets.rename(self.root/"removed")
        inputs = self.root/"request.json"
        inputs.write_text('{"tokens":[[0,262]]}')
        proc = subprocess.run([sys.executable,"-m","axl","infer",path,"--inputs",str(inputs)],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual(len(json.loads(proc.stdout)["result"][0][0]),267)


    def test_explicit_precision_fallback_and_isolation(self):
        from axl.runtime import precision
        baseline = self.src.read_text()
        def declare(profile):
            self.src.write_text(baseline.replace("@v0_2","@v0_2\nruntime "+profile,1))
        declare("cuda f32")
        with self.assertRaises(Fault) as failed:
            run("check",self.src)
        self.assertEqual(failed.exception.data["code"],"E-DEVICE")
        declare("cuda f32 fallback cpu")
        plan = run("check",self.src,"--brief")
        self.assertEqual(plan["execution"],dict(requested_device="cuda",device="cpu",precision="f32"))
        report = run("workflow",self.src,"--runs-dir",self.root/"f32")
        self.assertTrue(report["passed"])
        self.assertEqual(report["environment"]["dtype"],"f32")
        self.assertEqual(precision.get(),"f64")
        bundle = report["stages"]["released"]["output"]["path"]
        out = run("infer",bundle,"--inputs",self.assets/"prompt.json")
        self.assertEqual(out["environment"]["dtype"],"f32")
        self.assertEqual(len(out["result"][0][0]),267)
        declare("cpu f64")
        self.assertEqual(run("check",self.src,"--brief")["execution"]["precision"],"f64")

    def test_mapped_lora_and_reloaded_merge(self):
        run("import-weights",self.src,"--out",self.model)
        adapter = self.root/"adapter.json"
        result = run("build",self.src,"--recipe","low_rank","--adapter-out",adapter)
        self.assertEqual(result["step"],6)
        merged = self.root/"merged.json"
        run("merge",self.src,"--model",self.model,"--adapter",adapter,"--out",merged)
        def predict(path,*extra):
            return run("predict",self.src,"--entry","Hybrid.forward","--inputs",self.assets/"prompt.json",
                       "--model",path,*extra)["result"]
        base = predict(self.model)
        attached = predict(self.model,"--adapter",adapter)
        self.assertNotEqual(base,attached)
        self.assertEqual(attached,predict(merged))
        print(json.dumps(dict(lora_steps=result["step"],lora_validation=[m["validation_loss"] for m in result["metrics"]],
                              probe_logits=len(attached[0])*len(attached[0][0]))))


    def test_native_directional_verifier(self):
        run("import-weights",self.src,"--out",self.model)
        report = run("verify",self.src,"--model",self.model,"--entry","loss",
                     "--inputs",self.assets/"loss-inputs.json","--direction",self.assets/"direction.json")
        self.assertEqual(report["status"],"passed")
        print(json.dumps({"native_verification":report["status"],"intermediates":report["checked_intermediates"]}))

    def test_payload_pin_before_training(self):
        path = self.assets/"part-1.safetensors"
        raw = bytearray(path.read_bytes())
        size = int.from_bytes(raw[:8],"little")
        header = json.loads(raw[8:8+size])
        key = next(k for k in header if k.startswith("model.layers."))
        raw[8+size+header[key]["data_offsets"][0]] ^= 1
        path.write_bytes(raw)
        self.assertEqual(run("import-weights",self.src,"--plan")["status"],"headers_checked")
        with self.assertRaises(Fault) as error:
            run("build",self.src,"--recipe","adapt","--model-out",self.model)
        self.assertEqual(error.exception.data["code"],"E-WEIGHTS-PIN")
        self.assertFalse(self.model.exists())
