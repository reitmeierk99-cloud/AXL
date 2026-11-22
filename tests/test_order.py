import json
import shutil
import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault, OPS
from axl.runtime import load_torch


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SOURCE = EXAMPLES / "order_recall.axl"
MODEL = EXAMPLES / "order_recall.model.json"


def invoke(*args):
    return command(options([str(arg) for arg in args]))


class OrderRecallTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.torch = load_torch()
        self.torch.set_num_threads(1)

    def inputs(self, **values):
        path = self.temp / "inputs.json"
        path.write_text(json.dumps(values))
        return path

    def test_independent_attention_logits_loss_all_gradients_and_sgd(self):
        torch = self.torch
        F = torch.nn.functional
        generator = torch.Generator().manual_seed(138)
        shapes = dict(embed=(10,12), pos=(5,12), query=(12,12), key=(12,12),
                      value=(12,12), head=(12,4))
        p = {name: (torch.randn(shape, generator=generator, dtype=torch.float64) / 4).requires_grad_()
             for name, shape in shapes.items()}
        ids = torch.tensor([[3,4,4,0,8], [7,2,0,6,9]])
        labels = torch.tensor([3,0])
        data = dict(p={k:v.tolist() for k,v in p.items()}, tokens=ids.tolist())
        x = F.embedding(ids,p["embed"]) + F.embedding(torch.arange(ids.shape[1]),p["pos"])
        q,k,v = [F.linear(x,p[name].T).unsqueeze(1) for name in ("query","key","value")]
        context = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        logits = F.linear(context.squeeze(1),p["head"].T)
        loss = F.cross_entropy(logits[:,-1],labels)
        optimizer = torch.optim.SGD(p.values(),lr=.125)
        loss.backward()

        def compare(actual, expected):
            torch.testing.assert_close(torch.tensor(actual,dtype=expected.dtype),expected.detach(),
                                       rtol=1e-12,atol=1e-12)

        forward = invoke("run",SOURCE,"--entry","OrderRecall.forward","--inputs",self.inputs(**data))
        compare(forward["result"],logits)
        names = ["p."+name for name in p]
        train = invoke("train",SOURCE,"--entry","loss","--inputs",self.inputs(**data,labels=labels.tolist()),
                       "--trainable",*names,"--lr",".125","--steps",1)
        step = train["steps"][0]
        compare(step["loss"],loss)
        for name, weight in p.items():
            self.assertGreater(weight.grad.abs().max().item(),1e-8)
            compare(step["gradients"]["p."+name],weight.grad)
        optimizer.step()
        for name, weight in p.items():
            compare(train["values"]["p."+name],weight)

    def test_heldout_split_and_counterfactual_pairs(self):
        splits = [json.loads((EXAMPLES / f"order.{name}.json").read_text()) for name in ("train","validation")]
        contexts = []
        for split in splits:
            rows = split["inputs"]["tokens"]
            labels = split["inputs"]["labels"]
            self.assertEqual(len(set(map(tuple,rows))),1152)
            self.assertEqual(len(split["ids"]),len(rows))
            combinations = Counter()
            distractors = set()
            for row,label in zip(rows,labels,strict=True):
                colors = [v for v in row[:-1] if v<4]
                slots = tuple(i for i,v in enumerate(row[:-1]) if v<4)
                noise = tuple(v for v in row[:-1] if v>=4)
                self.assertEqual((len(row),len(set(colors)),len(noise)),(5,2,2))
                self.assertIn(row[-1],(8,9))
                self.assertEqual(label,colors[0 if row[-1]==8 else 1])
                distractors.add(tuple(sorted(noise)))
                combinations[(*colors,slots,row[-1])] += 1
            self.assertEqual((len(combinations),set(combinations.values())),(144,{8}))
            contexts.append(distractors)
        self.assertTrue(contexts[0].isdisjoint(contexts[1]))
        train,valid = splits
        self.assertTrue(set(train["ids"]).isdisjoint(valid["ids"]))
        pairs = defaultdict(list)
        for row_id,row in zip(valid["ids"],valid["inputs"]["tokens"],strict=True):
            pairs[valid["pair_ids"][row_id]].append(row)
        self.assertEqual(len(pairs),576)
        for first,second in pairs.values():
            a,b = (i for i,v in enumerate(first[:-1]) if v<4)
            swapped = first.copy()
            swapped[a],swapped[b] = swapped[b],swapped[a]
            self.assertEqual(second,swapped)

    def test_trained_attention_and_future_token_intervention(self):
        torch = self.torch
        queries = EXAMPLES / "order.queries.json"
        def predict(entry):
            result = invoke("predict",SOURCE,"--model",MODEL,"--entry",entry,"--inputs",queries)
            return torch.tensor(result["result"],dtype=torch.float64)
        weights = predict("attention")
        self.assertTrue((weights >= 0).all())
        self.assertEqual(torch.count_nonzero(weights.triu(1)).item(),0)
        torch.testing.assert_close(weights.sum(dim=-1),torch.ones_like(weights[:,:,0]),atol=1e-14,rtol=0)
        self.assertEqual(weights[:,-1].tolist(),predict("query_attention").tolist())
        self.assertEqual(predict("classify").argmax(dim=-1).tolist(),[0,1,1])
        self.assertTrue(invoke("test",SOURCE)["passed"])
        def unmasked(q,k):
            return ((q @ k.transpose(1,2)) / q.shape[-1]**.5).softmax(dim=-1)
        with patch.dict(OPS,causal_weights=replace(OPS["causal_weights"],eager=unmasked)):
            failure = invoke("test",SOURCE,"--case","causal_logits")
        self.assertFalse(failure["passed"])
        self.assertEqual(failure["tests"][0]["assertions"][0]["position"],0)

    def test_shapes_capacity_and_stable_mask(self):
        for params,expr in [
            ("q:Tensor[1,2,2;f64],k:Tensor[1,3,2;f64]","causal_weights(q,k)"),
            ("q:Tensor[1,2,0;f64]","causal_weights(q,q)"),
            ("a:Tensor[1,2,3;f64],b:Tensor[1,2,4;f64]","batch_matmul(a,b)"),
            ("a:Tensor[1,2,3;f64],b:Tensor[2,3,4;f64]","batch_matmul(a,b)"),
            ("x:Tensor[1,2,3;f64],p:Tensor[4,2;f64]","add_positions(x,p)"),
        ]:
            with self.subTest(expr=expr,params=params), self.assertRaises(Fault):
                Reader(f"module invalid @v0_2 fn f({params}){{return {expr}}}","invalid").compile()
        with self.assertRaises(Fault) as err:
            invoke("predict",SOURCE,"--model",MODEL,"--entry","classify","--inputs",
                   self.inputs(tokens=[[0,1,4,5,6,8]]))
        self.assertEqual(err.exception.data["code"],"E-POSITION")
        result = invoke("verify",SOURCE,"--entry","uniform_mask","--inputs",
                        self.inputs(q=[[[1000,0]]*3],k=[[[1000,0],[-1000,0],[1000,0]]]))
        self.assertEqual(result["result"],[[[1,0,0],[1,0,0],[.5,0,.5]]])

    def test_retrain_matched_ablations(self):
        source = SOURCE.read_text()
        forward = """        let x = positioned(tokens,p.embed,p.pos)
        let weights = attention_map(x,p.query,p.key)
        let v = x @ p.value
        return batch_matmul(weights,v) @ p.head"""
        variants = {
            "cumulative_sum": (forward,"        return cumsum(embedding(tokens,p.embed),axis=T) @ p.head"),
            "no_positions": ("add_positions(embedding(tokens,embed),pos)","embedding(tokens,embed)"),
        }
        for name in ("order.dataset.json","order.train.json","order.validation.json"):
            shutil.copyfile(EXAMPLES / name,self.temp / name)
        for name,(old,new) in variants.items():
            with self.subTest(variant=name):
                self.assertEqual(source.count(old),1)
                src = self.temp / SOURCE.name
                src.write_text(source.replace(old,new))
                built = invoke("build",src,"--model-out",self.temp / MODEL.name)
                self.assertEqual(built["step"],600)
                observed = dict(variant=name,steps=built["step"])
                for case, correct, total in (("held_out",576,1152),("swapped_pairs",0,576)):
                    report = invoke("test",src,"--case",case)
                    counts = report["tests"][0]["scores"][0]
                    observed[case] = counts
                    self.assertEqual((counts["correct"],counts["total"]),(correct,total))
                    self.assertFalse(report["passed"])
                print(json.dumps(observed))
