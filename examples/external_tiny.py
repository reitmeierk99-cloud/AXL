"""Independent PyTorch producer and reference for the AXL weight import example."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import warnings

with warnings.catch_warnings():
    warnings.filterwarnings("ignore",message="Failed to initialize NumPy.*")
    import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(8,eps=1e-5)
        self.query = nn.Linear(8,8,bias=False)
        self.key = nn.Linear(8,8,bias=False)
        self.value = nn.Linear(8,8,bias=False)
        self.out = nn.Linear(8,8,bias=False)
        self.ff_norm = nn.RMSNorm(8,eps=1e-5)
        self.up = nn.Linear(8,16,bias=False)
        self.down = nn.Linear(16,8,bias=False)

    def forward(self,x):
        h = self.norm(x)
        q,k,v = [layer(h).unflatten(-1,(2,4)).transpose(1,2) for layer in (self.query,self.key,self.value)]
        context = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.out(context.transpose(1,2).flatten(2))
        return x+self.down(self.up(self.ff_norm(x)).relu())


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(259,8)
        self.position = nn.Embedding(16,8)
        self.block = Block()
        self.readout = nn.Linear(8,259,bias=False)

    def forward(self,ids):
        x = self.token(ids)+self.position(torch.arange(ids.shape[1]))
        return self.readout(self.block(x))


def batch(lines,width):
    inputs,targets = [],[]
    for text in lines:
        sequence = [256,*text.encode("utf-8"),257]
        pads = width-len(sequence)+1
        assert pads>=0
        inputs.append(sequence[:-1]+[258]*pads)
        targets.append(sequence[1:]+[-100]*pads)
    return torch.tensor(inputs),torch.tensor(targets)


def trained_model():
    torch.manual_seed(127)
    model = TinyDecoder().double()
    optimizer = torch.optim.SGD(model.parameters(),lr=.025)
    x,y = batch(["ABAB","CDCD","BABA","DCDC"],8)
    for _ in range(80):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x).flatten(0,1),y.flatten())
        loss.backward()
        optimizer.step()
    return model


def write_reference(checkpoint, destination):
    if checkpoint.resolve() == destination.resolve():
        raise ValueError("Choose separate checkpoint and reference paths.")
    raw = checkpoint.read_bytes()
    model = TinyDecoder().double().eval()
    model.load_state_dict(torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True))
    cases = []
    with torch.inference_mode():
        for name, rows in [("bos", [[256]]), ("paired", [[256,65,66], [256,67,68]]),
                           ("utf8", [[256,*"é".encode("utf-8")]])]:
            logits = model(torch.tensor(rows))
            cases.append(dict(id=name, inputs=dict(tokens=rows),
                              logits=dict(shape=list(logits.shape), data=logits.flatten().tolist())))
    fixture = dict(format="axl-reference-1", entry="Tiny.forward",
                   source_sha256=hashlib.sha256(raw).hexdigest(), cases=cases)
    destination.write_bytes((json.dumps(fixture,separators=(",",":"),allow_nan=False)+"\n").encode("utf-8"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path)
    mode.add_argument("--checkpoint",type=Path)
    parser.add_argument("--reference",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if bool(args.checkpoint) != bool(args.reference):
        parser.error("Use --checkpoint and --reference together.")
    if args.reference:
        write_reference(args.checkpoint, args.reference)
    else:
        # A stream keeps the internal archive name independent of the caller's destination.
        with args.out.open("wb") as f:
            torch.save(trained_model().state_dict(),f)
