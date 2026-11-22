import json
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, options
from axl.compiler import Reader
from axl.corpus import BOS, EOS, PAD
from axl.dataset import export_model
from axl.ir import Fault
from axl.runtime import load_torch

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"
ORDERS = EX/"orders.axl"


def call(*args):
    return command(options(list(map(str,args))))


def direct_forward(torch, params, ids):
    """Independent PyTorch decoder using SDPA, functional RMS norm and linear layers."""
    f = torch.nn.functional
    x = f.embedding(torch.tensor([ids]),params["embed"])+params["pos"][:len(ids)]
    width = x.shape[-1]
    for name in ("first","second"):
        p = params[name]
        n = f.rms_norm(x,(width,),p["attn_scale"],1e-5)
        heads = [f.linear(n,p[key].T).unflatten(-1,(2,width//2)).transpose(1,2) for key in ("q","k","v")]
        a = f.scaled_dot_product_attention(*heads,is_causal=True).transpose(1,2).flatten(2)
        x = x+f.linear(a,p["out"].T)
        h = f.relu(f.linear(f.rms_norm(x,(width,),p["ff_scale"],1e-5),p["up"].T))
        x = x+f.linear(h,p["down"].T)
    return f.linear(x,params["head"].T)[0,-1]


BIGRAM = '''module check.generation @v0_2
model ByteModel {
    params { table:Tensor[259,259;f64] }
    forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
        return embedding(tokens,p.table)
    }
}
fn loss[B:dim,T:dim](p:ByteModel.params,tokens:Tensor[B,T;i64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64]) {
    return masked_cross_entropy(ByteModel.forward(p,tokens),targets,mask)
}
training tiny {
    corpus "train.txt" validation "validation.txt" parameters "init.json"
    tokenizer utf8_bytes documents lines padding right context 4
    loss loss trainable [p.*] lr 0.1 epochs 1 batch_size 1
}
generation bytes for ByteModel.forward {
    recipe tiny model "bytes.model" max_new_tokens 8
}
'''


class GenerationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.src = self.folder/"bytes.axl"
        self.src.write_text(BIGRAM)

    def make_model(self):
        torch = load_torch()
        reader = Reader(BIGRAM,self.src)
        forward = reader.compile()["ByteModel.forward"]
        table = torch.full((259,259),-1.,dtype=torch.float64)
        table[:,EOS] = 1
        table[:,BOS] = 20
        table[:,PAD] = 30
        # A emits UTF-8 C3 A9; X loops; Y emits an invalid byte; Z ties A and B.
        for previous,chosen in [(65,195),(195,169),(88,88),(89,255),(90,65),(90,66)]:
            table[previous,chosen] = 5
        env = dict(torch=str(torch.__version__),python=platform.python_version(),device="cpu",dtype="f64")
        export_model(self.folder/"bytes.model",reader,forward,{"p":{"table":table}},env,0)

    def test_pytorch_comparison_on_every_heldout_generation_step(self):
        torch = load_torch()
        report = call("generate",ORDERS,"--evaluate","validation","--after"," -> ","--trace")
        self.assertEqual((report["correct"],report["total"]),(16,16))
        raw = json.loads((EX/"orders.model.json").read_bytes())["payload"]["parameters"]["p"]
        def tensor_tree(record):
            if "shape" in record:
                return torch.tensor(record["data"],dtype=torch.float64).reshape(record["shape"])
            return {k:tensor_tree(v) for k,v in record.items()}
        p = tensor_tree(raw)
        maximum = 0.
        decisions = 0
        for row in report["rows"]:
            ids = [BOS,*row["prompt"].encode()]
            expected = [*row["expected"].encode(),EOS]
            self.assertEqual(row["generated_ids"],expected)
            self.assertEqual(row["stop_reason"],"eos")
            for step,gold in zip(row["trace"],expected,strict=True):
                logits = direct_forward(torch,p,ids)
                logits[[BOS,PAD]] = -float("inf")
                token = logits.argmax().item()
                self.assertEqual((step["input_length"],step["token"]),(len(ids),token))
                self.assertEqual(token,gold)
                maximum = max(maximum,abs(logits[token].item()-step["logit"]))
                ids.append(token)
                decisions += 1
        self.assertLess(maximum,1e-12)
        print(json.dumps(dict(heldout_exact=16,decisions=decisions,max_selected_logit_error=maximum)))

    def test_limits_unicode_specials_and_ties(self):
        self.make_model()
        def verify(prompt,budget,ids,reason,valid=True):
            row = call("generate",self.src,"--prompt",prompt,"--max-new-tokens",budget)
            self.assertEqual((row["generated_ids"],row["stop_reason"],row["utf8_valid"]),(ids,reason,valid))
            return row["continuation"]
        self.assertEqual(verify("A",8,[195,169,EOS],"eos"),"\u00e9")
        self.assertEqual(verify("A",1,[195],"max_new_tokens",False),"\ufffd")
        verify("Y",8,[255,EOS],"eos",False)
        verify("Z",1,[65],"max_new_tokens")
        verify("XXX",8,[88],"context_limit")
        verify("XX",1,[88],"max_new_tokens")
        verify("",8,[EOS],"eos")
        verify("",0,[],"max_new_tokens")
        for prompt in ("XXXX","\U0001f600"):
            with self.assertRaises(Fault) as err:
                call("generate",self.src,"--prompt",prompt)
            self.assertEqual(err.exception.data["code"],"E-CONTEXT")
        path = self.folder/"prompt.txt"
        path.write_bytes(b"A\r\n")
        self.assertEqual(call("generate",self.src,"--prompt-file",path)["continuation"],"\u00e9")

    def test_sample_seed_replays_in_fresh_process_and_top_one_matches_greedy(self):
        self.make_model()
        args = ["generate",str(self.src),"--prompt","Z","--strategy","sample","--top-k","2",
                "--temperature","0.7","--max-new-tokens","1","--seed","91","--trace"]
        def launch():
            return subprocess.check_output([sys.executable,"-m","axl",*args],cwd=ROOT,text=True)
        a,b = launch(),launch()
        self.assertEqual(a,b)
        self.assertIn(json.loads(a)["generated_ids"],([65],[66]))
        torch = load_torch()
        before = torch.random.get_rng_state()
        selected = {call(*args,"--seed",seed)["generated_ids"][0] for seed in range(8)}
        self.assertEqual(selected,{65,66})
        sample = call(*args,"--top-k",1)
        self.assertEqual(sample["generated_ids"],[65])
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))

    def test_reference_answers_do_not_enter_generation(self):
        self.make_model()
        (self.folder/"train.txt").write_text("x")
        valid = self.folder/"validation.txt"
        def assess(answer):
            valid.write_text("A"+answer,encoding="utf-8")
            return call("generate",self.src,"--evaluate","validation","--after","A","--trace")
        good,bad = assess("\u00e9"),assess("different gold")
        self.assertEqual((good["correct"],bad["correct"]),(1,0))
        self.assertEqual(good["rows"][0]["trace"],bad["rows"][0]["trace"])
        self.assertEqual(good["rows"][0]["generated_ids"],bad["rows"][0]["generated_ids"])
        capped = call("generate",ORDERS,"--evaluate","validation","--after"," -> ","--max-new-tokens",4)
        self.assertEqual(capped["correct"],0)  # Four correct bytes alone do not count as EAST + EOS.

    def test_native_assertions_and_diagnostics(self):
        self.make_model()
        case = '\ntest unicode for generation bytes { prompt "A" expect "\\u00e9" }'
        self.src.write_text(BIGRAM+case)
        self.assertTrue(call("test",self.src)["passed"])
        self.src.write_text(BIGRAM+case.replace("A","X"))
        self.assertFalse(call("test",self.src)["passed"])
        self.src.write_text(BIGRAM)
        for options_,code in [
            (["--seed",4],"E-GENERATION"),(["--strategy","sample","--temperature","nan"],"E-GENERATION"),
            (["--strategy","sample","--top-k",258],"E-GENERATION"),(["--max-new-tokens",-1],"E-GENERATION"),
            (["--generation","missing"],"E-GENERATION"),(["--after","x"],"E-USAGE"),
            (["--model",EX/"kv.model.json"],"E-MODEL")]:
            with self.subTest(options=options_),self.assertRaises(Fault) as err:
                call("generate",self.src,"--prompt","",*options_)
            self.assertEqual(err.exception.data["code"],code)
        for old,new in [("for ByteModel.forward","for loss"),("recipe tiny","recipe missing"),
                        ("max_new_tokens 8","max_new_tokens 8 max_new_tokens 3")]:
            self.src.write_text(BIGRAM.replace(old,new))
            with self.assertRaises(Fault) as err:
                call("check",self.src)
            self.assertEqual(err.exception.data["code"],"E-GENERATION")
