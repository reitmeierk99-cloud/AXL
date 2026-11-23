"""Direct PyTorch implementation of the inventory model and instrumented AdamW loop."""
import torch
from torch.nn import functional as F


def objective(p, tokens, targets, mask):
    x = F.embedding(tokens, p["embed"]) + p["pos"][:tokens.shape[1]]
    norm = F.rms_norm(x, (x.shape[-1],), p["scale"], 1e-5)
    def heads(name):
        return (norm @ p[name]).unflatten(-1,(4,-1)).transpose(1,2)
    q,k,v = (heads(name) for name in ("q","k","v"))
    scores = q @ k.transpose(-1,-2) / q.shape[-1]**0.5
    future = torch.ones(scores.shape[-2:],dtype=torch.bool).triu(1)
    ctx = (scores.masked_fill(future,-torch.inf).softmax(-1) @ v).transpose(1,2).reshape_as(x)
    residual = x + ctx @ p["out"]
    ff = F.rms_norm(residual,(x.shape[-1],),p["ff_scale"],1e-5)
    logits = (residual + (ff @ p["up"]).relu() @ p["down"]) @ p["embed"].T
    active = mask.bool()
    return F.cross_entropy(logits[active],targets[active])


def make_step(p):
    for weight in p.values():
        weight.requires_grad_(True)
    optimizer = torch.optim.AdamW(p.values(),lr=0.001,weight_decay=0,foreach=False)
    def step(batch):
        optimizer.zero_grad(set_to_none=True)
        before = objective(p,*batch)
        before.backward()
        optimizer.step()
        with torch.no_grad():
            for w in p.values():
                state = optimizer.state[w]
                if not all(t.isfinite().all().item() for t in (w,state["exp_avg"],state["exp_avg_sq"])):
                    raise ValueError("Nonfinite optimizer state")
            return before.item(),objective(p,*batch).item()
    return step
