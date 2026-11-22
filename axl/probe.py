"""Observe a single real optimizer update without publishing any training artifacts."""
from types import SimpleNamespace

from .ir import Fault
from .recipe import build
from .targets import target_plan


class UpdateProbe:
    def __init__(self):
        self.first_batch = {}
        self.microbatches = 0
        self.rows = 0
        self.gradient_norms = {}

    def begin(self, leaves, selected):
        self.before = {name:value.detach().clone() for name,value in leaves.items()}
        self.selected = set(selected)

    def batch(self, fn, args, roots, rows):
        if self.microbatches == 0:
            for name,value in zip(fn.params,args):
                if name not in roots:
                    self.first_batch[name] = dict(shape=list(value.shape), device=str(value.device),
                        first_row_prefix=value[0].detach().reshape(-1)[:16].tolist())
        self.microbatches += 1
        self.rows += rows

    def gradients(self, update):
        self.gradient_norms = {name:value.detach().double().norm().item() for name,value in update.items()}

    def finish(self, leaves, step, result):
        params = {}
        for name, value in leaves.items():
            before = self.before[name]
            changed = not before.equal(value.detach())
            params[name] = dict(trainable=name in self.selected, changed=changed, device=str(value.device),
                                update_norm=(value.detach().double()-before.double()).norm().item() if changed else 0.,
                                gradient_norm=self.gradient_norms.get(name))
        frozen_ok = all(not p["changed"] for p in params.values() if not p["trainable"])
        changed = [name for name,p in params.items() if p["trainable"] and p["changed"]]
        return dict(status="executed",passed=frozen_ok,step=step,microbatches=self.microbatches,rows=self.rows,
                    changed_trainable=changed,warnings=[] if changed else ["No selected parameter changed."],
                    sample=self.first_batch, loss_before=result["loss"],loss_after=result["after"],
                    loss_scope="last microbatch",parameters=params,frozen_unchanged=frozen_ok)


def run(opt,reader,program):
    from .cli import environment
    plan = target_plan(opt,reader)
    if not plan["passed"]:
        return plan
    observer = UpdateProbe()
    options = SimpleNamespace(source=opt.source,recipe=plan["recipe"],model_out=None,adapter_out=None,
                              checkpoint=None,resume=opt.resume,max_steps=1,probe_observer=observer,
                              stream_text=getattr(opt,"stream_text",False))
    torch,env = environment()
    result = build(options, reader, program, torch, env)
    if result.get("status") != "executed":
        raise Fault("E-PROBE","No optimizer update remains at this checkpoint.")
    return dict(result,backend=plan["backend"],environment=env)

