"""Observe a single real optimizer update without publishing any training artifacts."""
from types import SimpleNamespace

from .ir import Fault
from .recipe import build
from .targets import target_plan


def tensor_placement(tensor):
    return dict(shape=list(tensor.shape), device=str(tensor.device), dtype=str(tensor.dtype))


def leaf_placement(leaves):
    return {name:tensor_placement(value) for name,value in leaves.items()}


class UpdateProbe:
    def __init__(self):
        self.first_batch = {}
        self.microbatches = 0
        self.rows = 0
        self.gradient_norms = {}
        self.applied_gradients = {}
        self.batch_placement = {}
        self.loss_placement = {}

    def begin(self, leaves, selected):
        self.parameters_before = leaf_placement(leaves)
        self.before = {name:value.detach().clone() for name,value in leaves.items()}
        self.selected = set(selected)

    def batch(self, fn, args, roots, rows):
        if self.microbatches == 0:
            for name,value in zip(fn.params,args):
                if name not in roots:
                    self.batch_placement[name] = tensor_placement(value)
                    self.first_batch[name] = dict(shape=list(value.shape), device=str(value.device),
                        first_row_prefix=value[0].detach().reshape(-1)[:16].tolist())
        self.microbatches += 1
        self.rows += rows

    def gradients(self, update):
        self.applied_gradients = leaf_placement(update)
        self.gradient_norms = {name:value.detach().double().norm().item() for name,value in update.items()}

    def loss_tensors(self, before, after):
        self.loss_placement = dict(before=tensor_placement(before), after=tensor_placement(after))

    def parameter_changes(self, leaves):
        params = {}
        for name, value in leaves.items():
            before = self.before[name]
            changed = not before.equal(value.detach())
            params[name] = dict(trainable=name in self.selected, changed=changed, device=str(value.device),
                                update_norm=(value.detach().double()-before.double()).norm().item() if changed else 0.,
                                gradient_norm=self.gradient_norms.get(name))
        return params

    def finish(self, leaves, step, result, *, velocity, adamw, pending):
        from .runtime import execution_device
        optimizer = dict(velocity=leaf_placement(velocity),
                         adamw_first=leaf_placement(adamw.moments["first"]) if adamw else {},
                         adamw_second=leaf_placement(adamw.moments["second"]) if adamw else {},
                         accumulated_gradients=leaf_placement(pending.sums) if pending else {})
        after = leaf_placement(leaves)
        groups = [self.parameters_before, after, self.batch_placement, self.applied_gradients,
                  self.loss_placement, *optimizer.values()]
        expected = execution_device()
        placed = all(row["device"] == expected for group in groups for row in group.values())
        placement = dict(expected_device=expected, all_on_expected_device=placed,
                         first_batch=self.batch_placement, parameters_before=self.parameters_before,
                         parameters_after=after, applied_gradients=self.applied_gradients,
                         optimizer=optimizer, loss=self.loss_placement)
        params = self.parameter_changes(leaves)
        frozen_ok = all(not p["changed"] for p in params.values() if not p["trainable"])
        changed = [name for name,p in params.items() if p["trainable"] and p["changed"]]
        return dict(status="executed",passed=frozen_ok and placed,placement=placement,step=step,microbatches=self.microbatches,rows=self.rows,
                    changed_trainable=changed,warnings=[] if changed else ["No selected parameter changed."],
                    sample=self.first_batch, loss_before=result["loss"],loss_after=result["after"],
                    loss_scope="last microbatch",parameters=params,frozen_unchanged=frozen_ok)


class MixedUpdateProbe(UpdateProbe):
    """Snapshot only selected factors. Check every other leaf using bounded raw bytes."""
    @staticmethod
    def frozen_key(leaves):
        from .weight_store import bound_base_key
        from .runtime import load_torch
        return bound_base_key({"roots":{"frozen":"observed"}},{"frozen":leaves},load_torch())

    @staticmethod
    def factor_key(leaves):
        from .dataset import encode_tensor
        from .cli import digest
        return digest({k:encode_tensor(v) for k,v in leaves.items()})

    def begin(self, leaves, selected):
        self.selected=set(selected)
        if not self.selected or not self.selected<=set(leaves):
            raise Fault("E-PROBE","Missing selected parameters in mixed probe.")
        self.parameters_before=leaf_placement(leaves)
        self.before={k:leaves[k].detach().clone() for k in sorted(self.selected)}
        frozen={k:v for k,v in leaves.items() if k not in self.selected}
        self.frozen_digest_before=self.frozen_key(frozen)
        self.factor_digest_before=self.factor_key(self.before)

    def batch(self,fn,args,roots,rows):
        if self.microbatches==0:
            for name,value in zip(fn.params,args):
                if name not in roots:
                    self.batch_placement[name]=tensor_placement(value)
                    self.first_batch[name]=tensor_placement(value)
        self.microbatches+=1
        self.rows+=rows

    def parameter_changes(self,leaves):
        if leaf_placement(leaves)!=self.parameters_before:
            raise Fault("E-PROBE","Mixed probe leaf coverage or placement changed.")
        frozen={k:v for k,v in leaves.items() if k not in self.selected}
        self.frozen_digest_after=self.frozen_key(frozen)
        if self.frozen_digest_after!=self.frozen_digest_before:
            raise Fault("E-PROBE","Frozen mixed probe bytes changed.")
        self.factor_digest_after=self.factor_key({k:leaves[k] for k in sorted(self.selected)})
        params=super().parameter_changes({k:leaves[k] for k in sorted(self.selected)})
        params.update({k:dict(trainable=False,changed=False,device=str(v.device),update_norm=0.,
                              gradient_norm=self.gradient_norms.get(k)) for k,v in frozen.items()})
        return params

    def finish(self,*args,**kwargs):
        report=super().finish(*args,**kwargs)
        # A diagnostic with no changed factor is not a verified update.
        report["passed"]=bool(report["passed"] and report["changed_trainable"])
        return dict(report,frozen_digest_before=self.frozen_digest_before,
                    frozen_digest_after=self.frozen_digest_after,
                    factor_digest_before=self.factor_digest_before,factor_digest_after=self.factor_digest_after,
                    frozen_leaf_count=len(self.parameters_before)-len(self.selected),
                    frozen_snapshot_bytes=sum(v.numel()*v.element_size() for k,v in self.before.items() if k not in self.selected))


def run(opt,reader,program):
    from .cli import environment
    plan = target_plan(opt,reader)
    if not plan["passed"]:
        return plan
    mixed=getattr(opt,"mixed_storage",None)
    observer = MixedUpdateProbe() if mixed is not None else UpdateProbe()
    options = SimpleNamespace(source=opt.source,recipe=plan["recipe"],model_out=None,adapter_out=None,
                              checkpoint=None,resume=opt.resume,max_steps=1,probe_observer=observer,
                              stream_text=getattr(opt,"stream_text",False),factorized_lora=getattr(opt,"factorized_lora",False),
                              bounded_loss_rows=getattr(opt,"bounded_loss_rows",None),
                              bounded_eval_examples=getattr(opt,"bounded_eval_examples",None),mixed_storage=mixed)
    torch,env = environment()
    result = build(options, reader, program, torch, env)
    if result.get("status") != "executed":
        raise Fault("E-PROBE","No optimizer update remains at this checkpoint.")
    return dict(result,backend=plan["backend"],environment=env)

