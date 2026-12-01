"""Matched CPU training-loop timings. Run from the checkout root."""
from pathlib import Path
import json
import platform
from statistics import median
import sys
from time import perf_counter
import torch
from torch_loop import make_step

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from axl.authoring import resolved_initializers
from axl.compiler import Reader
from axl.corpus import read_corpora
from axl.dataset import AdamW, bind_split
from axl.runtime import WeightChecks, train

project = ROOT/"examples/inventory-spec/capabilities/project.axl"
reader = Reader(project.read_text(), project)
program = reader.compile()
fn = program["loss"]
torch.set_num_threads(1)

def run(arm, count=16, repetitions=6):
    recipe = reader.recipes[arm]
    raw,_,_ = read_corpora(project,recipe)
    split = bind_split(raw,fn,resolved_initializers(reader,fn),torch)
    order = torch.randperm(len(raw["ids"]),generator=torch.Generator().manual_seed(recipe.seed))
    batches = [[split.args[k][order[i:i+2]] for k in ("tokens","targets","mask")] for i in range(0,2*count,2)]
    modes = ("axl", "axl_exhaustive", "torch")
    timings = {mode: [] for mode in modes}
    worst = {"loss":0., "weight":0.}
    for rep in range(repetitions+1):
        output = {}
        offset = rep % len(modes)
        mode_order = modes[offset:] + modes[:offset]
        for lang in (mode_order if rep % 2 else reversed(mode_order)):
            p = {k:v.detach().clone() for k,v in split.args["p"].items()}
            if lang == "torch":
                step = make_step(p)
            else:
                leaves = {"p."+k:v for k,v in p.items()}
                names = list(leaves)
                optimizer = AdamW((recipe.beta1,recipe.beta2,recipe.epsilon,recipe.weight_decay),leaves,names,torch)
                weight_checks = WeightChecks(p.values()) if lang == "axl" else None
            losses = []
            start = perf_counter()
            for i,batch in enumerate(batches):
                if lang == "torch":
                    losses.append(step(batch))
                else:
                    result, = train(program,fn,[p,*batch],leaves,names,[],1,recipe.lr,i,torch,reader,
                                    adamw=optimizer,report_gradients=False,weight_checks=weight_checks)
                    losses.append((result["loss"],result["after"]))
            elapsed = perf_counter()-start
            if rep:
                timings[lang].append(elapsed)
            output[lang] = p,torch.tensor(losses,dtype=torch.float64)
        ap,al = output["axl"]
        old_weights,old_losses = output["axl_exhaustive"]
        assert torch.equal(al, old_losses)
        assert all(torch.equal(value, old_weights[name]) for name,value in ap.items())
        bp,bl = output["torch"]
        torch.testing.assert_close(al,bl,rtol=1e-8,atol=1e-9)
        worst["loss"] = max(worst["loss"],(al-bl).abs().max().item())
        for k in ap:
            torch.testing.assert_close(ap[k],bp[k],rtol=1e-8,atol=1e-9)
            worst["weight"] = max(worst["weight"],(ap[k]-bp[k]).abs().max().item())
    return dict(samples_seconds=timings,median_seconds={k:median(v) for k,v in timings.items()},
                updates=count,scored_tokens=sum(batch[-1].sum().item() for batch in batches),max_abs_error=worst)

if __name__=="__main__":
    print(json.dumps(dict(python=platform.python_version(),torch=str(torch.__version__),threads=1,
                     dtype="f64",device="cpu",baseline=run("baseline"),candidate=run("candidate"))))
