"""CPU qualification only: frozen tied vocabulary projection and masked CE.

The benchmark calls the same primitive as the opt-in runtime. The candidate
recomputes logits one token-row tile at a time in backward; it never saves the
full logits or requests gradients for the frozen head.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from axl.ir import Fault, masked_cross_entropy
from axl.runtime import load_torch
from verification.factorized_lora_gate import ATOL, RTOL, _compare, _rss


from axl.bounded_loss import bounded_loss, _prepare, _project, _sum_tiles


def _dense(hidden, head, targets, mask, observe):
    torch = load_torch()
    z = _project(hidden, head, observe)
    loss = masked_cross_entropy(z, targets, mask)
    if not torch.isfinite(loss).item():
        raise Fault("E-NUMERIC", "Nonfinite floating-point result.", "execute")
    return loss


def _naive(hidden, head, targets, mask, chunk, observe):
    x, y, active, count = _prepare(hidden, head, targets, mask, chunk)
    return _sum_tiles(x, head, y, active, count, chunk, observe)


def _limits(width, vocab, fit, split, chunk):
    if (any(type(i) != int or i <= 0 for i in (width, vocab, fit, split, chunk))
            or split <= fit or width * vocab > 64 * 248320
            or split * vocab > 512 * 248320):
        raise ValueError("Exceeds the bounded CPU experiment or evaluation split is not larger than fit.")


def _worker(mode, width, vocab, fit, split, chunk, output):
    _limits(width, vocab, fit, split, chunk)
    torch = load_torch()
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(71)
    start = time.perf_counter()
    table = torch.randn((vocab, width), generator=gen) / math.sqrt(width)
    head = table.T
    hidden = torch.randn((1, split, width), generator=gen)
    ids = torch.randint(vocab, (1, split), generator=gen)
    mask = (torch.arange(split).reshape(1, -1) % 3 != 1).long()
    # No active rows in this complete tile; inactive out-of-range labels.
    if 2 * chunk < fit:
        mask[:, chunk:2*chunk] = 0
    ids[mask == 0] = -123
    x = hidden[:, :fit].clone().requires_grad_()
    y, m = ids[:, :fit], mask[:, :fit]
    phases = {"load": dict(seconds=time.perf_counter()-start, process_peak_rss_bytes=_rss())}
    tile_rows = []
    def observe(z):
        tile_rows.append(z.numel() // vocab)
    def calc(h, targets, selected):
        if mode == "dense":
            return _dense(h, head, targets, selected, observe)
        func = _naive if mode == "naive" else bounded_loss
        return func(h, head, targets, selected, chunk, observe=observe)
    # Record storage PACKED by autograd during forward (not allocator peak).
    # Count unique vocabulary-shaped storages except the already resident head.
    saved = {}
    head_pointer = table.untyped_storage().data_ptr()
    def pack(t):
        st = t.untyped_storage()
        if t.ndim >= 2 and t.shape[-1] == vocab and st.data_ptr() != head_pointer:
            saved[st.data_ptr()] = st.nbytes()
        return t.detach()
    def finish(phase, begun, **details):
        phases[phase] = dict(seconds=time.perf_counter()-begun, process_peak_rss_bytes=_rss(),
                             max_tile_rows=max(tile_rows, default=0), projection_calls=len(tile_rows), **details)
        tile_rows.clear()
    start = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = calc(x, y, m)
    finish("forward_loss", start, saved_vocab_storage_bytes=sum(saved.values()),
           saved_vocab_storage_count=len(saved))
    start = time.perf_counter()
    grad, = torch.autograd.grad(loss, x)
    finish("backward", start)
    start = time.perf_counter()
    with torch.no_grad():
        post = calc(x - .01 * grad, y, m)
    finish("post_update_loss", start)
    start = time.perf_counter()
    with torch.no_grad():
        evaluate = calc(hidden, ids, mask)
    finish("evaluation", start)
    torch.save(dict(loss={"value":loss.detach()}, hidden_gradient={"value":grad},
                    post_update_loss={"value":post}, evaluation_loss={"value":evaluate}), output)
    print(json.dumps(dict(phases=phases, mode=mode, cpu_threads=1,
                          tied_storage=head.untyped_storage().data_ptr()==head_pointer,
                          fit_active=int(m.sum()), eval_active=int(mask.sum()))))


def compare_routes(width, vocab, fit, split, chunk):
    """Fresh processes; compare dense, ordinary chunks, bounded recomputation."""
    _limits(width, vocab, fit, split, chunk)
    torch = load_torch()
    results, reports = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        for mode in ("dense", "naive", "bounded"):
            path = Path(folder) / (mode + ".pt")
            r = subprocess.run([sys.executable, "-B", "-m", "verification.bounded_loss_gate",
                               "--worker", mode, *map(str, (width,vocab,fit,split,chunk)), str(path)],
                               capture_output=True, text=True, check=True, timeout=180)
            reports[mode] = json.loads(r.stdout)
            results[mode] = torch.load(path, weights_only=True, map_location="cpu")
    groups = {mode:{key:_compare(results["dense"][key], results[mode][key], torch)
                    for key in results["dense"]} for mode in ("naive", "bounded")}
    bounded = reports["bounded"]["phases"]
    passed = (all(g["passed"] for row in groups.values() for g in row.values())
              and all(p["max_tile_rows"] <= chunk for p in bounded.values() if "max_tile_rows" in p)
              and bounded["forward_loss"]["saved_vocab_storage_bytes"] == 0
              and all(r["tied_storage"] for r in reports.values()))
    return dict(passed=passed, width=width, vocab=vocab, fit_rows=fit, evaluation_rows=split,
                chunk_rows=chunk, reports=reports, groups=groups, runtime_enabled=False,
                gpu_verified=False, atol=ATOL, rtol=RTOL,
                measurement="One fresh Linux CPU process per route; cumulative peak RSS, observed autograd-packed vocabulary storage excluding tied head; not allocator or CUDA peaks.")


def tiny_receipt(example_root):
    """Full reduced-width Qwen graph, independent verification executor only."""
    from axl.compiler import Reader
    from axl.cli import command, options, environment
    from axl.dataset import AdamW, bind_model_payload, load, encode_tensor, restore_tensors
    from axl.runtime import execution_precision, execute
    from axl.factorized_lora import FactorizedPlan
    from verification.factorized_lora_gate import _flatten
    torch = load_torch()
    with tempfile.TemporaryDirectory() as folder, execution_precision("f32"):
        root = Path(folder)
        for file in (example_root/"tiny").iterdir():
            if file.is_file():
                shutil.copyfile(file, root/file.name)
        source = root/"text.axl"
        shutil.copyfile(example_root/"text.axl", source)
        reader = Reader(source.read_text(), source)
        program = reader.compile()
        adapter = reader.adapters["attention_delta"]
        fn = program[adapter.entry]
        # The exact checked fixture must end with hidden @ transpose(p.embed).
        # Fail closed if the fixture changes: not a general runtime lowering.
        last = fn.code[-1]
        offset = len(fn.params)
        if last.op != "matmul" or fn.output != len(fn.params)+len(fn.code)-1:
            raise ValueError("Expected final ordinary vocabulary matmul")
        hslot, wslot = last.operands
        transpose = fn.code[wslot-offset]
        if transpose.op != "transpose" or tuple(transpose.detail) != (1,0):
            raise ValueError("Expected transposed vocabulary table")
        field = fn.code[transpose.operands[0]-offset]
        if field.op != "field:embed" or field.operands != (0,):
            raise ValueError("Expected original tied input embedding")
        if "p.embed" in adapter.shapes:
            raise ValueError("Adapted head is ineligible")
        prefix = replace(fn, code=fn.code[:-1], output=hslot, result=fn.code[hslot-offset].result)
        reduced = dict(program)
        reduced[fn.name] = prefix
        lossfn = program["adaptation_loss"]
        if (len(lossfn.params) != 4 or len(lossfn.code) != 2 or lossfn.output != 5
                or lossfn.code[0].op != fn.name or lossfn.code[0].operands != (0,1)
                or lossfn.code[1].op != "masked_cross_entropy" or lossfn.code[1].operands != (4,2,3)):
            raise ValueError("Expected a single masked CE consumer in the checked fixture")
        prefix_plan = FactorizedPlan(reduced, prefix, adapter)
        loss_plan = FactorizedPlan(program, lossfn, adapter)
        _, env = environment()
        packed = root/"base.axlw"
        command(options(["import-weights",str(source),"--out",str(packed)]))
        base = load(packed,"axl-model-2")
        data = json.loads((example_root/"lora-fixture/train.json").read_text())["inputs"]
        args, _, _ = bind_model_payload(base, {"tokens":data["tokens"]}, reader, fn, torch, env)
        y = torch.tensor(data["targets"], dtype=torch.int64)
        mask = torch.tensor([[1,1,0,0,0,1],[1,1,1,0,1,0]], dtype=torch.int64)
        y[mask==0] = -123
        frozen = _flatten({"p":args[0]})
        before = {k:v.detach().clone() for k,v in frozen.items()}
        head = args[0]["embed"].T
        start = adapter.initialize(13,torch)
        gen = torch.Generator().manual_seed(27)
        start = {name:(value if name.endswith(".A") else torch.randn(value.shape,generator=gen)*.01)
                 for name,value in start.items()}
        def state():
            f = {k:v.clone().requires_grad_() for k,v in start.items()}
            return f, AdamW((.9,.999,1e-8,.01),f,list(f),torch)
        rows = []
        chunk = 3
        def loss(f, args, labels, selected, bounded):
            if bounded:
                hidden = execute(reduced,prefix,args,torch,reader,factorized=prefix_plan.bind(args,f,torch))
                return bounded_loss(hidden,head,labels,selected,chunk,observe=lambda z: rows.append(z.shape[0]))
            loss_args = [*args,labels,selected]
            return execute(program,lossfn,loss_args,torch,reader,factorized=loss_plan.bind(loss_args,f,torch))
        def step(s, n, bounded):
            f,opt=s
            cost = loss(f,args,y,mask,bounded)
            grads=dict(zip(f,torch.autograd.grad(cost,list(f.values())),strict=True))
            with torch.no_grad():
                for k,g in grads.items():
                    opt.update(k,f[k],g,n,.005)
                after=loss(f,args,y,mask,bounded)
                # Larger ordinary full split, different examples and active counts.
                expanded=[args[0],torch.cat((args[1],args[1].flip(1),args[1][:1]),dim=0)]
                labels=torch.cat((y,y.flip(1),y[:1]),dim=0)
                selected=torch.cat((mask,mask.flip(1),torch.tensor([[1,1,0,0,0,1]])),dim=0)
                evaluation=loss(f,expanded,labels,selected,bounded)
                # Distinct synthetic validation examples, independently masked.
                valid=[args[0],torch.cat((args[1].roll(2,1),args[1][1:].flip(1)),dim=0)]
                valid_y=torch.cat((y.roll(2,1),y[1:].flip(1)),dim=0)
                valid_mask=torch.cat((mask.roll(2,1),mask[1:].flip(1)),dim=0)
                validation=loss(f,valid,valid_y,valid_mask,bounded)
            return dict(loss={"value":cost.detach()}, post_update_loss={"value":after.detach()},
                        epoch_eval={"value":evaluation.detach()}, validation_eval={"value":validation.detach()},
                        factor_gradients={k:v.detach().clone() for k,v in grads.items()},
                        factors={k:v.detach().clone() for k,v in f.items()}, moments=_flatten(opt.moments))
        dense, bounded = state(), state()
        steps=[]
        for n in (1,2):
            d,b=step(dense,n,False),step(bounded,n,True)
            groups={k:_compare(d[k],b[k],torch) for k in d}
            steps.append(groups)
            if n==1:
                saved=json.loads(json.dumps(dict(factors={k:encode_tensor(v) for k,v in bounded[0].items()},
                                                moments=bounded[1].snapshot())))
                restored=state()
                with torch.no_grad():
                    restore_tensors(saved["factors"],restored[0],torch)
                    restored[1].restore(saved["moments"],torch)
        re=step(restored,2,True)
        resume=all(_compare(b[k],re[k],torch,exact=True)["passed"] for k in b)
        unchanged=_compare(before,frozen,torch,exact=True)["passed"]
        tied=head.untyped_storage().data_ptr()==args[0]["embed"].untyped_storage().data_ptr()
        return dict(passed=resume and unchanged and tied and all(g["passed"] for row in steps for g in row.values()),
                    groups=steps[-1],steps=steps,same_mode_resume_exact=resume,
                    frozen_exact=unchanged,tied_storage=tied,fit_batch=2,evaluation_examples=5,validation_examples=3,
                    chunk_rows=chunk,max_tile_rows=max(rows),runtime_enabled=False,gpu_verified=False,
                    fixture="32-block reduced-width synthetic Qwen; checked IR prefix in existing executor; experimental loss outside runtime",
                    dense_eval=d["epoch_eval"]["value"].item(),bounded_eval=b["epoch_eval"]["value"].item(),
                    dense_validation=d["validation_eval"]["value"].item(),bounded_validation=b["validation_eval"]["value"].item())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--representative",action="store_true")
    parser.add_argument("--worker",nargs=7)
    opts=parser.parse_args()
    if opts.worker:
        mode,w,v,f,s,c,out=opts.worker
        if mode not in ("dense","naive","bounded"):
            parser.error("Invalid experiment route")
        _worker(mode,*map(int,(w,v,f,s,c)),out)
        return 0
    receipt=(compare_routes(64,248320,128,512,16) if opts.representative
             else tiny_receipt(Path("examples/qwen35-text")))
    print(json.dumps(receipt,indent=2,sort_keys=True))
    return 0 if receipt["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
