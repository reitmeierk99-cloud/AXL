"""Milestone 7A. Run against the public command path and a separate PyTorch model."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from axl.cli import command, options
from axl.corpus import BOS, EOS, PAD, decode, documents, encode, windows
from axl.ir import Fault
from axl.runtime import load_torch

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
SOURCE = EX / "orders.axl"


def call(*args):
    return command(options(list(map(str,args))))


class TextTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.src = self.folder / "orders.axl"
        # Keep the standalone-source regression and its editable model constants.
        inline = SOURCE.read_text().replace('import "order_model.axl"', (EX/"order_model.axl").read_text().split("\n",1)[1])
        self.src.write_text(inline.replace("parameters native",'parameters "orders.params.json"')
                            .replace("dim Context = 32","dim Context = 4")
                            .replace("dim Width = 24","dim Width = 8").replace("batch_size 8","batch_size 1"))
        self.train = self.folder / "orders.train.txt"
        self.valid = self.folder / "orders.validation.txt"
        self.train.write_bytes(b"ABC\r\nX\n")
        self.valid.write_bytes(b"Z\n")
        (self.folder/"orders.params.json").write_bytes((EX/"orders.params.json").read_bytes())

    def inputs(self,**args):
        path = self.folder / "inputs.json"
        path.write_text(json.dumps(args))
        return path

    def test_alignment_and_document_boundaries(self):
        preview = call("preview",self.src)
        self.assertEqual(preview["rows"],[
            dict(line=1,byte_offset=0,tokens=[256,65,66,67],targets=[65,66,67,257],mask=[1,1,1,1]),
            dict(line=2,byte_offset=0,tokens=[256,88,258,258],targets=[88,257,258,258],mask=[1,1,0,0])])
        human = subprocess.check_output([sys.executable,"-m","axl","preview",str(self.src),"--text"],cwd=ROOT,text=True)
        self.assertIn('BOS -> "A", "A" -> "B", "B" -> "C", "C" -> EOS',human)
        self.assertIn("2 padded positions excluded",human)
        split = windows(["ABC",""],2)["inputs"]
        self.assertEqual(split,dict(tokens=[[256,65],[66,67],[256,258]],
                                    targets=[[65,66],[67,257],[257,258]],mask=[[1,1],[1,1],[1,0]]))
        print(json.dumps(dict(alignment=preview["rows"])))

    def test_utf8_empty_lines_and_split_errors(self):
        original = " e\u0301\U0001f600 "
        self.assertEqual(decode(iter(encode(original))),original)
        self.train.write_bytes((original+"\r\n\n").encode("utf-8"))
        self.assertEqual(documents(self.train),[original,""])
        for data,code in [(b"","E-CORPUS"),(b"\xff","E-UTF8"),(b"Z\r\n","E-SPLIT")]:
            self.train.write_bytes(data)
            with self.subTest(data=data), self.assertRaises(Fault) as err:
                call("preview",self.src)
            self.assertEqual(err.exception.data["code"],code)

    def test_invalid_recipe_and_protected_inputs(self):
        source = self.src.read_text()
        for old,new in [("padding right","padding left"),("documents lines",""),("context Context","context 0"),
                        ("tokenizer utf8_bytes",'dataset "jobs.json"')]:
            self.src.write_text(source.replace(old,new))
            with self.subTest(new=new), self.assertRaises(Fault) as err:
                call("check",self.src)
            self.assertEqual(err.exception.data["code"],"E-RECIPE")
        self.src.write_text(source)
        for path in (self.train,self.valid,self.folder/"orders.params.json"):
            original = path.read_bytes()
            with self.assertRaises(Fault):
                call("build",self.src,"--max-steps",1,"--model-out",path)
            self.assertEqual(path.read_bytes(),original)
        (self.folder/"orders.params.json").write_text("[]")
        with self.assertRaises(Fault) as err:
            call("build",self.src,"--max-steps",1,"--model-out",self.folder/"out.model")
        self.assertEqual(err.exception.data["code"],"E-DATASET")

    def test_padding_has_zero_gradient(self):
        source = self.folder / "loss.axl"
        signature = "[B:dim,T:dim,V:dim](x:Tensor[B,T,V;f64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64])"
        source.write_text("module tiny @v0_2\n"+f"fn loss{signature}{{return masked_cross_entropy(x,targets,mask)}}\n"
                          +f"fn score{signature}{{return masked_accuracy(x,targets,mask)}}\n")
        direction = self.folder / "direction.json"
        direction.write_text('{"x":[[[0,1],[1,0],[1,0]]]}')
        def run(logits,labels,mask):
            return self.inputs(x=[logits],targets=[labels],mask=[mask])
        results = []
        for padded,label in [([9000,-1000],-42),([-300,5000],999)]:
            inp = run([[500,501],[-501,-500],padded],[1,0,label],[1,1,0])
            scores = call("verify",source,"--entry","score","--inputs",inp)
            self.assertEqual(scores["result"],0.5)
            verified = call("verify",source,"--entry","loss","--inputs",inp,"--direction",direction)
            step = call("train",source,"--entry","loss","--inputs",inp,"--trainable","x","--lr",".1")
            grads = step["steps"][0]["gradients"]["x"][0]
            self.assertEqual(grads[2],[0,0])
            self.assertEqual(step["values"]["x"][0][2],padded)
            results.append((verified["result"],grads))
        self.assertEqual(results[0],results[1])
        for mask,targets,code in [([0,0],[1,1],"E-EMPTY"),([1,2],[0,1],"E-MASK"),([1,1],[0,2],"E-INDEX")]:
            with self.subTest(code=code), self.assertRaises(Fault) as err:
                call("run",source,"--entry","loss","--inputs",run([[0,1],[2,3]],targets,mask))
            self.assertEqual(err.exception.data["code"],code)

    def test_independent_unpadded_pytorch_decoder_and_sgd(self):
        torch = load_torch()
        F = torch.nn.functional
        rng = torch.Generator().manual_seed(731)
        def param(*shape,scale=False):
            return (torch.randn(shape,generator=rng,dtype=torch.float64)*.15+int(scale)).requires_grad_()
        def block_params():
            return dict(attn_scale=param(8,scale=True),q=param(8,8),k=param(8,8),v=param(8,8),out=param(8,8),
                        ff_scale=param(8,scale=True),up=param(8,16),down=param(16,8))
        p = dict(embed=param(259,8),pos=param(4,8),first=block_params(),second=block_params(),head=param(8,259))
        def forward(ids):
            x = F.embedding(ids,p["embed"])+p["pos"][:ids.shape[1]]
            for block in (p["first"],p["second"]):
                n = F.rms_norm(x,(8,),block["attn_scale"],1e-5)
                heads = [F.linear(n,block[k].T).unflatten(-1,(2,4)).transpose(1,2) for k in ("q","k","v")]
                context = F.scaled_dot_product_attention(*heads,is_causal=True).transpose(1,2).flatten(2)
                x = x + F.linear(context,block["out"].T)
                hidden = F.linear(F.rms_norm(x,(8,),block["ff_scale"],1e-5),block["up"].T)
                x = x + F.linear(F.relu(hidden),block["down"].T)
            return F.linear(x,p["head"].T)
        def lists(tree):
            return {k:lists(v) for k,v in tree.items()} if isinstance(tree,dict) else tree.detach().tolist()
        def close(raw,expected):
            value = torch.tensor(raw,dtype=torch.float64)
            torch.testing.assert_close(value,expected.detach(),rtol=1e-12,atol=1e-12)
            return (value-expected.detach()).abs().max().item()
        rows = call("preview",self.src)["rows"]
        data = {k:[r[k] for r in rows] for k in ("tokens","targets","mask")}
        raw = lists(p)
        actual = call("run",self.src,"--entry","OrderLM.forward","--inputs",self.inputs(p=raw,tokens=data["tokens"]))
        logits_error = close(actual["result"],forward(torch.tensor(data["tokens"])))
        # Separate unpadded calls avoid sharing AXL's shifting or padding implementation.
        reference = torch.cat([forward(torch.tensor([[BOS,65,66,67]]))[0],forward(torch.tensor([[BOS,88]]))[0]])
        gold = F.cross_entropy(reference,torch.tensor([65,66,67,EOS,88,EOS]))
        actual = call("train",self.src,"--entry","loss","--inputs",self.inputs(p=raw,**data),
                      "--trainable","p.*","--lr",".025")
        step = actual["steps"][0]
        self.assertAlmostEqual(step["loss"],gold.item(),places=12)
        leaves = {"p."+k:t for k,t in p.items() if not isinstance(t,dict)}
        leaves.update({"p."+b+"."+k:t for b in ("first","second") for k,t in p[b].items()})
        optimizer = torch.optim.SGD(leaves.values(),lr=.025)
        gold.backward()
        self.assertEqual(set(step["gradients"]),set(leaves))
        grad_error = max(close(step["gradients"][k],t.grad) for k,t in leaves.items())
        self.assertEqual(step["gradients"]["p.embed"][PAD],[0.]*8)
        optimizer.step()
        update_error = max(close(actual["values"][k],t) for k,t in leaves.items())
        print(json.dumps(dict(parameters=len(leaves),loss=gold.item(),max_logit_delta=logits_error,
                              max_gradient_delta=grad_error,max_updated_weight_delta=update_error)))

    def test_fresh_process_resume_and_changed_corpus(self):
        def build(name,*args,fail=False):
            proc = subprocess.run([sys.executable,"-m","axl","build",str(self.src),"--checkpoint",
                                   str(self.folder/(name+".ckpt")),"--model-out",str(self.folder/(name+".model")),
                                   *map(str,args)],cwd=ROOT,capture_output=True,text=True)
            if fail:
                self.assertNotEqual(proc.returncode,0)
                return json.loads(proc.stderr)["code"]
            self.assertEqual(proc.returncode,0,proc.stderr)
        build("initial","--max-steps",1)
        resume = ["--resume",self.folder/"initial.ckpt","--max-steps",1]
        build("resumed",*resume)
        build("direct","--max-steps",2)
        for ext in ("model","ckpt"):
            self.assertEqual((self.folder/("resumed."+ext)).read_bytes(),(self.folder/("direct."+ext)).read_bytes())
        self.train.write_bytes(b"ABD\nX\n")
        self.assertEqual(build("changed",*resume,fail=True),"E-CHECKPOINT")

    def test_heldout_orders_against_train_only_bigram(self):
        torch = load_torch()
        train = documents(EX/"orders.train.txt")
        valid = documents(EX/"orders.validation.txt")
        self.assertEqual((len(set(train)),len(set(valid)),len(set(train+valid))),(48,16,64))
        counts = defaultdict(Counter)
        for line in train:
            seq = [BOS,*line.encode("utf-8"),EOS]
            for a,b in zip(seq,seq[1:]):
                counts[a][b] += 1
        preview = call("preview",SOURCE,"--split","validation","--limit",100)
        rows = preview["rows"]
        self.assertEqual(len(rows),len(valid))
        inp = self.inputs(tokens=[row["tokens"] for row in rows])
        result = call("predict",SOURCE,"--entry","OrderLM.forward","--model",EX/"orders.model.json","--inputs",inp)
        logp = torch.tensor(result["result"],dtype=torch.float64).log_softmax(-1)
        metrics = {k:dict(loss=0.,correct=0,destinations=0) for k in ("bigram","decoder")}
        total = 0
        for row,line,probs in zip(rows,valid,logp,strict=True):
            ids = [BOS,*line.encode("utf-8"),EOS]
            n = len(ids)-1
            self.assertEqual(row["tokens"][:n],ids[:-1])
            self.assertEqual(row["targets"][:n],ids[1:])
            self.assertEqual(sum(row["mask"]),n)
            cutoff = len((line.split(" -> ")[0]+" -> ").encode("utf-8"))
            hits = {k:[] for k in metrics}
            for t,(previous,label) in enumerate(zip(ids,ids[1:])):
                hist = counts[previous]
                pred = max(range(259),key=lambda i:hist[i])
                hits["bigram"].append(pred==label)
                metrics["bigram"]["loss"] -= math.log((hist[label]+.01)/(hist.total()+259*.01))
                hits["decoder"].append(probs[t].argmax().item()==label)
                metrics["decoder"]["loss"] -= probs[t,label].item()
            for k,correct in hits.items():
                metrics[k]["correct"] += sum(correct)
                metrics[k]["destinations"] += int(all(correct[cutoff:]))
            total += n
        for measurement in metrics.values():
            measurement["loss"] /= total
        self.assertLess(metrics["decoder"]["loss"],metrics["bigram"]["loss"])
        self.assertGreater(metrics["decoder"]["destinations"],metrics["bigram"]["destinations"])
        print(json.dumps(dict(tokens=total,documents=len(valid),**metrics)))
