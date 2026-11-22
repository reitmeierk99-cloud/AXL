import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import load_torch

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"
SRC = EX/"recall.axl"
MODEL = EX/"recall.model.json"


def invoke(*args):
    return command(options(list(map(str,args))))


class SequenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.torch = load_torch()
        self.torch.set_num_threads(1)

    def fixture(self, value):
        path = self.tmp/"inputs.json"
        path.write_text(json.dumps(value))
        return path

    def test_direct_pytorch_logits_loss_gradients_and_update(self):
        torch = self.torch
        embed = ((torch.arange(72,dtype=torch.float64)%13-6)/16).reshape(9,8).requires_grad_()
        head = ((torch.arange(32,dtype=torch.float64)%11-5)/8).reshape(8,4).requires_grad_()
        ids = torch.tensor([[0,4,4,8],[3,7,6,8]],dtype=torch.int64)
        labels = torch.tensor([0,3])
        data = dict(p=dict(embed=embed.tolist(),head=head.tolist()),tokens=ids.tolist())
        out = invoke("run",SRC,"--entry","Recall.forward","--inputs",self.fixture(data))
        # A triangular matrix applied to one-hot embeddings is an independent prefix implementation.
        vectors = torch.nn.functional.one_hot(ids,num_classes=9).to(embed.dtype) @ embed
        prefix = torch.tril(torch.ones((4,4),dtype=embed.dtype)) @ vectors
        logits = torch.nn.functional.linear(prefix,head.T)
        def compare(value,expected):
            torch.testing.assert_close(torch.tensor(value,dtype=expected.dtype),expected.detach(),rtol=1e-12,atol=1e-12)
        compare(out["result"],logits)
        chosen = logits[:,-1,:]
        loss = (torch.logsumexp(chosen,dim=1)-chosen.gather(1,labels[:,None]).squeeze(1)).mean()
        opt = torch.optim.SGD([embed,head],lr=.125)
        loss.backward()
        train = invoke("train",SRC,"--entry","loss","--inputs",self.fixture(dict(data,labels=labels.tolist())),
                       "--trainable","p.embed","p.head","--lr",".125","--steps","1")
        step = train["steps"][0]
        self.assertAlmostEqual(step["loss"],loss.item(),places=13)
        compare(step["gradients"]["p.embed"],embed.grad)
        compare(step["gradients"]["p.head"],head.grad)
        opt.step()
        compare(train["values"]["p.embed"],embed)
        compare(train["values"]["p.head"],head)

    def test_heldout_split_structure_balanced_pairs_and_native_checks(self):
        train, valid = [json.loads((EX/f"recall.{name}.json").read_text()) for name in ("train","validation")]
        def contexts(split):
            return {tuple(sorted(row[1:-1])) for row in split["inputs"]["tokens"]}
        self.assertTrue(contexts(train).isdisjoint(contexts(valid)))
        self.assertTrue(set(train["ids"]).isdisjoint(valid["ids"]))
        rows, labels = valid["inputs"]["tokens"], valid["inputs"]["labels"]
        self.assertEqual([labels.count(k) for k in range(4)],[8]*4)
        groups = {}
        for i,row_id in enumerate(valid["ids"]):
            groups.setdefault(valid["pair_ids"][row_id],[]).append(i)
        for first,second in groups.values():
            self.assertEqual(rows[first][1:],rows[second][1:])
            self.assertNotEqual(labels[first],labels[second])
        logits = invoke("predict",SRC,"--entry","classify","--model",MODEL,
                        "--inputs",self.fixture(dict(tokens=rows)))["result"]
        predictions = [row.index(max(row)) for row in logits]
        self.assertEqual(predictions,labels)
        native = invoke("test",SRC)
        self.assertTrue(native["passed"],native)
        derivatives = next(t for t in native["tests"] if t["name"]=="learned_derivatives")
        self.assertEqual([c["checked"] for c in derivatives["assertions"]],[72,32])

    def test_all_prefixes_independent_of_future_for_multiple_lengths(self):
        for length in (2,4,6):
            base = [0,4,5,6,7,8][:length]
            cases = [base]+[base[:t+1]+[(v+1)%9 for v in base[t+1:]] for t in range(length-1)]
            logits = invoke("predict",SRC,"--entry","Recall.forward","--model",MODEL,
                            "--inputs",self.fixture(dict(tokens=cases)))["result"]
            for t,altered in enumerate(logits[1:]):
                self.assertEqual(altered[:t+1],logits[0][:t+1])

    def test_retraining_without_context_hits_balanced_baseline(self):
        ablated = self.tmp/"recall.axl"
        source = SRC.read_text().replace("cumsum(vectors, axis=T)","vectors")
        ablated.write_text(source)
        for name in ("recall.dataset.json","recall.train.json","recall.validation.json"):
            shutil.copyfile(EX/name,self.tmp/name)
        result = invoke("build",ablated,"--model-out",self.tmp/"no-context.model.json")
        self.assertEqual(result["step"],128)
        self.assertEqual(result["metrics"][-1]["validation_score"],.25)

    def test_independent_repeatable_minibatch_after_fresh_process_resume(self):
        def fresh(*args):
            proc = subprocess.run([sys.executable,"-m","axl",*map(str,args)],cwd=ROOT,
                                  capture_output=True,text=True,check=True)
            return json.loads(proc.stdout)
        base = ("fit",SRC,"--entry","loss","--dataset",EX/"recall.dataset.json","--epochs","32",
                "--batch-size","8","--lr",".18","--momentum",".5","--seed","19","--trainable","p.embed","p.head")
        mid, resumed, direct = [self.tmp/(n+".ckpt") for n in ("mid","resumed","direct")]
        fresh(*base,"--max-steps","5","--checkpoint",mid)
        split = fresh(*base,"--resume",mid,"--max-steps","1","--checkpoint",resumed)
        whole = fresh(*base,"--max-steps","6","--checkpoint",direct)
        self.assertEqual(split["steps"],whole["steps"][5:])
        self.assertEqual(resumed.read_bytes(),direct.read_bytes())

    def test_stable_loss_ties_invalid_ids_and_integer_gradients(self):
        src = self.tmp/"edges.axl"
        src.write_text("""module edges @v0_2
fn f[B:dim,C:dim](x:Tensor[B,C;f64],y:Tensor[B;i64]) {return cross_entropy(x,y)}
fn score[B:dim,C:dim](x:Tensor[B,C;f64],y:Tensor[B;i64]) {return accuracy(x,y)}
fn pairs[B:dim,C:dim](x:Tensor[B,C;f64],y:Tensor[B;i64]) {return paired_accuracy(x,y)}
""")
        def run(entry,x,y):
            return invoke("verify",src,"--entry",entry,"--inputs",self.fixture(dict(x=x,y=y)))["result"]
        self.assertEqual(run("f",[[1000,-1000]],[1]),2000.)
        self.assertEqual(run("score",[[1,1],[2,2]],[0,1]),.5)
        self.assertEqual(run("pairs",[[9,0],[9,0],[9,0],[0,9]],[0,1,0,1]),.5)
        for entry,y,code in [("f",[.5],"E-DTYPE"),("f",[True],"E-DTYPE"),("f",[-1],"E-INDEX"),
                             ("f",[2],"E-INDEX"),("pairs",[0],"E-PAIR")]:
            with self.subTest(y=y,entry=entry), self.assertRaises(Fault) as error:
                run(entry,[[1,2]],y)
            self.assertEqual(error.exception.data["code"],code)
        for token in (-1,9):
            with self.assertRaises(Fault) as err:
                invoke("predict",SRC,"--entry","classify","--model",MODEL,
                       "--inputs",self.fixture({"tokens":[[token]]}))
            self.assertEqual(err.exception.data["code"],"E-INDEX")
        with self.assertRaises(Fault) as err:
            Reader(src.read_text()+"test bad for f { given x=[[1,2]] given y=[1] verify grad(y[0]) }","bad").compile()
        self.assertEqual(err.exception.data["code"],"E-GRAD-DTYPE")

    def test_embedding_zero_time_and_f64_ids_rejected(self):
        out = invoke("predict",SRC,"--entry","Recall.forward","--model",MODEL,
                     "--inputs",self.fixture({"tokens":[[]]}))
        self.assertEqual(out["result"],[[]])
        with self.assertRaises(Fault):
            invoke("predict",SRC,"--entry","classify","--model",MODEL,"--inputs",self.fixture({"tokens":[[]]}))
        with self.assertRaises(Fault):
            Reader("module bad @v0_2 fn f(x:Tensor[1,2;f64],w:Tensor[3,4;f64]){return embedding(x,w)}",
                   "bad").compile()
