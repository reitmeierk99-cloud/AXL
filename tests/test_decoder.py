import json
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import load_torch


EX = Path(__file__).resolve().parents[1] / "examples"
SRC = EX / "decoder.axl"


def invoke(*args):
    return command(options([str(arg) for arg in args]))


class DecoderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.torch = load_torch()
        self.torch.set_num_threads(1)

    def data(self, **args):
        path = self.tmp / "inputs.json"
        path.write_text(json.dumps(args))
        return path

    def source(self, text):
        path = self.tmp / "variant.axl"
        path.write_text(text)
        return path

    def close(self, actual, expected):
        torch = self.torch
        torch.testing.assert_close(torch.as_tensor(actual,dtype=torch.float64),expected.detach(),rtol=1e-12,atol=1e-12)

    def test_full_block_forward_all_gradients_and_update(self):
        torch = self.torch
        F = torch.nn.functional
        rng = torch.Generator().manual_seed(82)
        def draw(shape):
            return (torch.randn(shape,dtype=torch.float64,generator=rng)*.25).requires_grad_()
        shapes = dict(attn_scale=(12,),q=(12,12),k=(12,12),v=(12,12),out=(12,12),
                      ff_scale=(12,),up=(12,24),down=(24,12))
        initial = {name:draw(shape).detach() for name,shape in shapes.items()}
        x = draw((2,5,12))
        fixture = self.data(p={s:w.tolist() for s,w in initial.items()},x=x.tolist())
        for heads in (1,2):
            with self.subTest(heads=heads):
                p = {name:w.clone().requires_grad_() for name,w in initial.items()}
                src = self.source(SRC.read_text().replace("dim Heads = 2",f"dim Heads = {heads}"))
                optimizer = torch.optim.SGD(p.values(),lr=.001)
                x.grad = None
                n = F.rms_norm(x,(12,),weight=p["attn_scale"],eps=1e-5)
                q,k,v = [F.linear(n,p[name].T).reshape(2,5,heads,12//heads).transpose(1,2)
                         for name in ("q","k","v")]
                mix = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
                residual = x + F.linear(mix.transpose(1,2).reshape_as(x),p["out"].T)
                normalized = F.rms_norm(residual,(12,),weight=p["ff_scale"],eps=1e-5)
                y = residual + F.linear(F.relu(F.linear(normalized,p["up"].T)),p["down"].T)
                self.close(invoke("run",src,"--entry","DecoderBlock.forward","--inputs",fixture)["result"],y)
                loss = y.square().sum()
                loss.backward()
                run = invoke("train",src,"--entry","loss","--inputs",fixture,"--lr",".001",
                             "--trainable",*["p."+s for s in p],"--observe-grad","x")
                step = run["steps"][0]
                self.close(step["loss"],loss)
                self.close(step["gradients"]["x"],x.grad)
                for name,w in p.items():
                    self.assertGreater(w.grad.abs().max().item(),1e-9)
                    self.close(step["gradients"]["p."+name],w.grad)
                optimizer.step()
                for name,w in p.items():
                    self.close(run["values"]["p."+name],w)

    def test_copied_milestone_five_weights(self):
        torch = self.torch
        model = EX / "order_recall.model.json"
        legacy = EX / "order_recall.axl"
        inputs = EX / "order.queries.json"
        params = json.loads(model.read_text())["payload"]["parameters"]["p"]
        def weight(name):
            raw = params[name]
            return torch.tensor(raw["data"],dtype=torch.float64).reshape(raw["shape"])
        ids = torch.tensor(json.loads(inputs.read_text())["tokens"])
        x = weight("embed")[ids]+weight("pos")[:ids.shape[1]]
        src = self.source(SRC.read_text().replace("dim Heads = 2","dim Heads = 1"))
        args = dict(x=x.tolist(),q=params["query"],k=params["key"])
        maps = invoke("run",src,"--entry","weights","--inputs",self.data(**args))["result"]
        def old(entry):
            raw = invoke("predict",legacy,"--entry",entry,"--inputs",inputs,"--model",model)["result"]
            return torch.tensor(raw,dtype=torch.float64)
        self.close([batch[0] for batch in maps],old("attention"))
        mix = invoke("run",src,"--entry","context","--inputs",self.data(**args,v=params["value"]))["result"]
        self.close(torch.tensor(mix,dtype=torch.float64) @ weight("head"),old("OrderRecall.forward"))

    def test_head_inspection_and_interventions(self):
        torch = self.torch
        path = EX / "decoder.json"
        maps = []
        for h in (0,1):
            view = invoke("inspect",SRC,"--entry","attention","--inputs",path,"--head",h)
            head = view["definitions"]["attention"]["selected_head"]
            self.assertEqual(head["shape"],[1,3,3])
            a = torch.tensor(head["values"],dtype=torch.float64)
            self.assertFalse(a.triu(1).any().item())
            self.close(a.sum(dim=-1),torch.ones_like(a[:,:,0]))
            maps.append(a)
        self.assertFalse(torch.equal(*maps))
        payload = json.loads(path.read_text())
        def forward():
            return invoke("run",SRC,"--entry","DecoderBlock.forward","--inputs",self.data(**payload))["result"][0]
        baseline = forward()
        for pos in (2,1):
            payload["x"][0][pos] = [13.]*12
            changed = forward()
            self.assertEqual(changed[:pos],baseline[:pos])
            self.assertNotEqual(changed[pos],baseline[pos])
        self.assertTrue(invoke("test",SRC)["passed"])
        with self.assertRaises(Fault):
            invoke("inspect",SRC,"--entry","attention","--inputs",path,"--head",2)

    def test_static_shape_errors_and_nonlast_rms_axis(self):
        src = SRC.read_text()
        for old,new,code in [("dim Heads = 2","dim Heads = 5","E-HEADS"),("dim Heads = 2","dim Heads = 0","E-HEADS"),
                             ("eps=1e-5","eps=0","E-EPSILON"),("axis=Width","axis=Missing","E-AXIS"),
                             ("scale:Tensor[Width;f64]","scale:Tensor[T;f64]","E-SHAPE")]:
            with self.subTest(new=new), self.assertRaises(Fault) as exc:
                Reader(src.replace(old,new),"invalid.axl").compile()
            self.assertEqual(exc.exception.data["code"],code)
        src = self.source("module normtest @v0_2 fn f[D:dim,T:dim](x:Tensor[D,T;f64],s:Tensor[D;f64])"
                          "{return rms_norm(x,s,axis=D,eps=1e-4)}")
        torch = self.torch
        x = torch.tensor([[0,1e200,4],[0,-1e200,3]],dtype=torch.float64)
        out = invoke("verify",src,"--entry","f","--inputs",self.data(x=x.tolist(),s=[1,2]))
        divisor = ((16+9)/2+.0001)**.5
        self.close(out["result"],torch.tensor([[0,1,4/divisor],[0,-2,6/divisor]],dtype=torch.float64))
        with self.assertRaises(Fault):
            invoke("run",src,"--entry","f","--inputs",self.data(x={"shape":[0,3],"data":[]},s=[]))

    def test_layout_axis_order_empty_sequences_and_strict_batches(self):
        src = self.source("""module layout @v0_2
fn layout[B:dim,T:dim](x:Tensor[B,T,6;f64]) {return split_heads(x,3)}
fn restore[B:dim,T:dim](x:Tensor[B,T,6;f64]) {return merge_heads(layout(x))}
""")
        torch = self.torch
        x = torch.arange(2*4*6,dtype=torch.float64).reshape(2,4,6)
        for entry,expected in (("layout",x.reshape(2,4,3,2).transpose(1,2)),("restore",x)):
            result = invoke("verify",src,"--entry",entry,"--inputs",self.data(x=x.tolist()))
            self.close(result["result"],expected)
        for batch,time in ((2,0),(0,3)):
            path = self.data(x={"shape":[batch,time,6],"data":[]})
            view = invoke("inspect",src,"--entry","restore","--inputs",path)["definitions"]["restore"]
            self.assertEqual(view["observed_result"]["shape"],[batch,time,6])
        for expression in ("batch_matmul(a,b)","causal_weights(a,b)"):
            code = ("module invalid @v0_2 fn f(a:Tensor[2,1,3,3;f64],b:Tensor[2,4,3,3;f64])"
                    "{return "+expression+"}")
            with self.assertRaises(Fault) as exc:
                Reader(code,"invalid.axl").compile()
            self.assertEqual(exc.exception.data["code"],"E-SHAPE")
