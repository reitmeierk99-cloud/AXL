import json
from pathlib import Path
import shutil
import tempfile
import unittest

from axl.authoring import resolved_initializers
from axl.cli import command,options
from axl.compiler import Reader
from axl.corpus import read_corpora
from axl.dataset import load
from axl.ir import Fault
from axl.runtime import bind,load_torch,tensor


ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


def run(*args):
    return command(options(list(map(str,args))))


class SharedLayers(unittest.TestCase):
    def test_tied_decoder_matches_independent_pytorch_step(self):
        torch = load_torch()
        F = torch.nn.functional
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("order_model.axl","orders.train.txt","orders.validation.txt"):
                shutil.copy(EX/name,root/name)
            path = root/"shared.axl"
            source = (EX/"shared_decoder.axl").read_text().replace("seed 19","shuffle false")
            path.write_text(source)
            r = Reader(source,path)
            fn = r.compile()["objective"]
            recipe = r.recipes["share"]
            train,_,_ = read_corpora(path,recipe)
            batch = {k:v[:8] for k,v in train["inputs"].items()}
            (p,tokens,targets,mask),leaves = bind(fn,resolved_initializers(r,fn)|batch,torch)
            leaves = {k:v.requires_grad_() for k,v in leaves.items() if k.startswith("p.")}
            x = F.embedding(tokens,p["embed"])+p["pos"][:tokens.shape[1]]
            b = p["block"]
            for _ in range(2):
                y = F.rms_norm(x,(24,),weight=b["attn_scale"],eps=1e-5)
                q,k,v = [(y@b[n]).reshape(*tokens.shape,h,12).transpose(1,2) for n,h in (("q",2),("k",1),("v",1))]
                a = F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True).transpose(1,2).reshape_as(x)
                x = x+a@b["out"]
                y = F.rms_norm(x,(24,),weight=b["ff_scale"],eps=1e-5)
                x = x+F.silu(y@b["up"])@b["down"]
            logits = F.linear(x,p["embed"])
            loss = F.cross_entropy(logits[mask.bool()],targets[mask.bool()])
            grads = torch.autograd.grad(loss,list(leaves.values()))
            model = root/"result.json"
            run("build",path,"--max-steps","1","--model-out",model)
            saved = load(model,"axl-model-2")["parameters"]
            self.assertEqual(set(saved["p"]),{"embed","pos","block"})
            for (name,initial),grad in zip(leaves.items(),grads):
                raw = saved
                for field in name.split("."):
                    raw = raw[field]
                expected = initial.detach()-grad*(0.0125 if name=="p.embed" else 0.025)
                torch.testing.assert_close(tensor(raw,torch),expected,rtol=1e-12,atol=1e-12)

    def test_xor_selection_and_group_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = EX/"xor_classifier.axl"
            result = run("build",src,"--model-out",root/"xor.json")
            self.assertEqual(result["selection"]["best"]["value"],1.)
            for old,new in [("group output","group first [p.head] lr_scale 1\n    group output"),
                            ("group output [p.head]","group output [p.missing]")]:
                path = root/"invalid.axl"
                path.write_text(src.read_text().replace(old,new))
                with self.assertRaises(Fault) as err:
                    run("check",path)
                self.assertEqual(err.exception.data["code"],"E-GROUP")

    def test_repeat_preserves_state(self):
        text = """module test.repeat_shape @v0_2
fn swap(x:Tensor[2,3;f64]) { return transpose(x,[1,0]) }
fn bad(x:Tensor[2,3;f64]) { return repeat(2,swap,x) }
"""
        with self.assertRaises(Fault) as err:
            Reader(text,"shape.axl").compile()
        self.assertEqual(err.exception.data["code"],"E-REPEAT")
        self.assertEqual(err.exception.data["axis"],0)

    def test_grouped_heads_activation_reference_and_shape_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path,inputs = root/"group.axl",root/"inputs.json"
            text = """module test.groups @v0_2
fn f(x:Tensor[1,2,1,2;f64]) { return sum_all(silu(expand_kv_heads(x,4))) }
"""
            path.write_text(text)
            inputs.write_text(json.dumps({"x":[[[[-2,0]],[[1,2]]]]}))
            result = run("verify",path,"--entry","f","--inputs",inputs)
            torch = load_torch()
            expected = torch.nn.functional.silu(torch.tensor([-2.,0.,1.,2.],dtype=torch.float64)).sum().item()*2
            self.assertAlmostEqual(result["result"],expected,places=12)
            path.write_text(text.replace("heads(x,4)","heads(x,3)"))
            with self.assertRaises(Fault) as err:
                run("check",path)
            self.assertEqual(err.exception.data["code"],"E-HEADS")
