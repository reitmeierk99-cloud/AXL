"""Incremental evaluation of checked causal AXL graphs. Each request owns its state."""
from functools import lru_cache

from .hybrid import causal_conv, delta_chunk, rope, rope_factors
from .ir import Fault, IndexTensor, Record, causal_weights, rms_norm
from .runtime import FiniteChecks, execute


def token_slot(fn):
    tokens = fn.params.get("tokens")
    if (not isinstance(tokens, IndexTensor) or len(tokens) != 2 or not isinstance(tokens[1], str)
            or tokens[0] == tokens[1]
            or any(not isinstance(t, Record) for k, t in fn.params.items() if k != "tokens")
            or not isinstance(fn.result, tuple) or len(fn.result) != 3
            or tuple(tokens) != fn.result[:2] or not isinstance(fn.result[-1], int)):
        raise Fault("E-DECODE", "Expected model parameters, tokens [B,T] and logits [B,T,V].")
    return list(fn.params).index("tokens")


def check_incremental(program, fn):
    """Propagate sequence roles through calls; reject time mixing without a cache rule."""
    slot = token_slot(fn)
    fixed = {}
    compact = {}

    @lru_cache(None)
    def visit(name, inputs):
        entry = program[name]
        roles = list(inputs)
        candidates = set()
        for index, ins in enumerate(entry.code, len(inputs)):
            op = ins.op
            r = tuple(roles[i] for i in ins.operands)
            for pos, operand in enumerate(ins.operands):
                if pos != 1 or op not in ("causal_weights","batch_matmul"):
                    candidates.discard(operand)
            if op == "expand_kv_heads":
                candidates.add(index)
            if op in program:
                role = visit(op, r)
            elif op.startswith("field:") and r == ("fixed",):
                role = "fixed"
            elif op in ("transpose", "one_plus") and r == ("fixed",):
                role = "fixed"
            elif op == "embedding" and r == ("ids", "fixed"):
                role = "sequence"
            elif op == "matmul" and r == ("sequence", "fixed"):
                role = "sequence"
            elif op in ("mul", "add") and r[0] == r[1] and r[0] in ("sequence", "heads"):
                role = r[0]
            elif op in ("relu", "silu", "sigmoid", "slice_last") and r[0] in ("sequence", "heads"):
                role = r[0]
            elif op == "rms_norm" and r[1] == "fixed" and (r[0], ins.detail[0]) in (("sequence", 2), ("heads", 3)):
                role = r[0]
            elif op in ("causal_conv1d", "add_positions") and r == ("sequence", "fixed"):
                role = "sequence"
            elif op == "delta_decay" and r == ("sequence", "fixed", "fixed"):
                role = "sequence"
            elif op == "split_heads" and r == ("sequence",):
                role = "heads"
            elif op in ("rope", "expand_kv_heads") and r == ("heads",):
                role = "heads"
            elif op == "merge_heads" and r == ("heads",):
                role = "sequence"
            elif op == "causal_weights" and r == ("heads", "heads"):
                role = "attention"
            elif op == "batch_matmul" and r == ("attention", "heads"):
                role = "heads"
            elif op == "gated_delta" and r == ("heads", "heads", "heads", "sequence", "sequence"):
                role = "heads"
            else:
                raise Fault("E-CACHE-GRAPH", "Operation has no verified incremental rule.",
                            definition=name, operation=op, operand_roles=list(r))
            roles.append(role)
        # Only reuse slots that are invariant for every invocation signature.
        invariant = {i for i in range(len(inputs),len(roles)) if roles[i]=="fixed"}
        fixed[name] = fixed.get(name,invariant) & invariant
        compact[name] = candidates - {entry.output}
        return roles[entry.output]

    if visit(fn.name, tuple("ids" if i == slot else "fixed" for i in range(len(fn.params)))) != "sequence":
        raise Fault("E-CACHE-GRAPH", "The output must contain one logit vector per new token.")
    return fixed,compact


class SequenceCache:
    handlers = {"rope", "causal_conv1d", "gated_delta", "causal_weights", "batch_matmul", "add_positions", "rms_norm"}
    grouped_checks = True
    single_token_conv = True
    single_token_norm = True
    single_token_delta = True
    share_rotations = True

    def __init__(self, plan):
        self.position = 0
        self.states = {}
        self.fixed, self.compact = plan
        self.constants = {}
        self.kv_sites = set()
        self.lowering = None
        self.audit = None
        self.rotation_span = None
        self.rotations = {}

    def kv_bytes(self):
        return sum(self.states[key].numel()*self.states[key].element_size() for key in self.kv_sites)

    def append_heads(self, key, chunk):
        # Geometric growth amortizes copies over a continuation. Each site has its own buffer.
        needed = self.position + chunk.shape[2]
        self.kv_sites.add(key)
        table = self.states.get(key)
        if table is None or table.shape[2] < needed:
            capacity = needed if table is None else max(needed, 2 * table.shape[2])
            grown = chunk.new_empty((*chunk.shape[:2], capacity, chunk.shape[3]))
            if table is not None:
                grown[:, :, :self.position].copy_(table[:, :, :self.position])
            self.states[key] = table = grown
        table[:, :, self.position:needed].copy_(chunk)
        return table[:, :, :needed]

    def apply(self, key, ins, args):
        x = args[0]
        if ins.op == "rms_norm":
            import torch
            if self.single_token_norm and x.shape[-2]==1 and x.dtype==torch.float32 and 0<x.shape[-1]<=128:
                eps_root = ins.detail[1]**0.5
                factor = torch.linalg.vector_norm(x,ord=float("inf"),dim=-1,keepdim=True).clamp_min_(eps_root)
                scaled = x/factor
                mean_square = scaled.square().mean(-1,keepdim=True)
                gain = mean_square.add_((eps_root/factor).square_()).rsqrt_()
                return scaled.mul_(gain).mul_(args[1])
            return rms_norm(*args,ins.detail)
        if ins.op == "rope":
            if self.share_rotations:
                span = (self.position,x.shape[2])
                if self.rotation_span!=span:
                    self.rotation_span = span
                    self.rotations.clear()
                layout = (tuple(ins.detail),x.dtype,x.device)
                if layout not in self.rotations:
                    self.rotations[layout] = rope_factors(x,ins.detail,self.position)
                return rope(x,ins.detail,factors=self.rotations[layout])
            return rope(x, ins.detail, self.position)
        if ins.op == "add_positions":
            table = args[1][self.position:self.position + x.shape[1]]
            if len(table) != x.shape[1]:
                raise Fault("E-POSITION", "Sequence exceeds position table capacity.")
            return x + table
        if ins.op == "causal_weights":
            k = self.append_heads(key, args[1])
            return causal_weights(x,k,self.position)
        if ins.op == "batch_matmul":
            v = self.append_heads(key, args[1])
            grouped = x.reshape(x.shape[0],v.shape[1],-1,x.shape[-1])
            return (grouped @ v).reshape(*x.shape[:-1],v.shape[-1])
        if ins.op == "gated_delta":
            result, self.states[key] = delta_chunk(*args,state=self.states.get(key),single_step=self.single_token_delta)
            return result
        import torch
        tail = self.states.get(key)
        joined = x if tail is None else torch.cat((tail, x), dim=1)
        width = args[1].shape[-1] - 1
        if width:
            self.states[key] = joined[:, -width:].clone()
        if self.single_token_conv and x.shape[1] == 1:
            # Supply only the newest window to the depthwise convolution.
            weights = args[1][:,0,-joined.shape[1]:]
            if x.dtype==torch.float32 and x.shape[-1]<=256 and joined.shape[1]<=4 and joined.numel()<=4096:
                # FP64 represents products of finite FP32 operands exactly. Round
                # each tap's accumulated result back to FP32 in convolution order.
                products = joined.double()*weights.T.double()
                acc = products[:,0].float()
                for tap in range(1,joined.shape[1]):
                    acc = (products[:,tap]+acc).float()
                newest = acc.unsqueeze(1)
            else:
                newest = torch.nn.functional.conv1d(joined.transpose(1,2),weights.unsqueeze(1),
                                                     groups=x.shape[-1]).transpose(1,2)
            # Match the last row's original channel stride. Subsequent CPU kernels
            # can choose different rounding paths for dense versus strided input.
            result = torch.empty_strided(newest.shape,(x.shape[-1]*joined.shape[1],1,joined.shape[1]),
                                         dtype=x.dtype,device=x.device)
            return result.copy_(newest)
        return causal_conv(joined, args[1])[:, -x.shape[1]:]


class DecodeSession:
    """Bind one model and an ordered batch for the lifetime of a generation request."""
    def __init__(self, program, fn, args, torch, reader, mode, *, deployment=None):
        self.slot = token_slot(fn)
        self.args = list(args)
        self.batch = args[self.slot].shape[0]
        self.program, self.fn, self.torch, self.reader = program, fn, torch, reader
        self.history = None
        self.cache = None
        self.failed = False
        if mode == "incremental":
            self.cache = SequenceCache(check_incremental(program, fn))
            if deployment is not None:
                from .deployment import Lowering
                self.cache.lowering = Lowering(deployment,program,self.cache)
        elif deployment is not None:
            raise Fault("E-DEPLOY","Deployment requires incremental decoding.")
        elif mode != "full":
            raise Fault("E-CACHE", "Choose incremental or full decoding.")

    def push(self, ids, *, last_only=False, trace=None):
        if self.failed:
            raise Fault("E-CACHE", "Start a fresh session after a failed graph evaluation.")
        if ids.ndim != 2 or ids.dtype != self.torch.int64 or ids.device.type != "cpu" or ids.shape[0] != self.batch or not ids.numel():
            raise Fault("E-DECODE", "Supply a nonempty CPU int64 token chunk with the original batch size.")
        if self.cache and self.cache.lowering and self.cache.lowering.sites and ids.shape[0]!=1:
            raise Fault("E-DEPLOY","Selected projection kernels require batch one.")
        with self.torch.inference_mode():
            if self.cache is None:
                self.history = ids.clone() if self.history is None else self.torch.cat((self.history, ids), dim=1)
                self.args[self.slot] = self.history
            else:
                self.args[self.slot] = ids
                self.cache.single_decode = bool(self.cache.position and ids.shape[1]==1)
            checks = FiniteChecks(self.torch,self.reader) if self.cache and self.cache.grouped_checks and trace is None else None
            try:
                out = execute(self.program, self.fn, self.args, self.torch, self.reader, cache=self.cache,
                              last_only=last_only,trace=trace,finite_checks=checks)
                if checks is not None:
                    checks.flush()
            except Exception:
                self.failed = True
                if checks is not None:
                    checks.flush()
                raise
            if self.cache is not None:
                self.cache.position += ids.shape[1]
            return out[:, -1:] if last_only else out[:, -ids.shape[1]:]


def decode_ids(opt, reader, program, torch, env):
    from .dataset import bind_saved
    fn = program[opt.entry]
    slot = token_slot(fn)
    if opt.max_new_tokens < 0 or (opt.eos is not None and not 0 <= opt.eos < fn.result[-1]):
        raise Fault("E-DECODE", "Supply a nonnegative token budget and a valid optional EOS ID.")
    args, _, step = bind_saved(opt, reader, fn, torch, env)
    chunk = args[slot]
    if chunk.shape[0] != 1 or not chunk.numel():
        raise Fault("E-DECODE", "Supply one nonempty prompt in the tokens field.")
    from .ir import valid_ids
    valid_ids(chunk, fn.result[-1])
    deployment = None
    if getattr(opt,"plan",None):
        owner = reader
        if opt.policy_file:
            from .compiler import Reader
            owner = Reader(opt.policy_file.read_text(encoding="utf-8-sig"),opt.policy_file)
            owner.compile()
        if opt.plan not in owner.deployments:
            raise Fault("E-DEPLOY","Unknown deployment.",plan=opt.plan)
        deployment = owner.deployments[opt.plan]
    elif getattr(opt,"policy_file",None):
        raise Fault("E-DEPLOY","Select a deployment with --plan.")
    session = DecodeSession(program, fn, args, torch, reader, opt.cache,deployment=deployment)
    generated = []
    reason = "max_new_tokens"
    for _ in range(opt.max_new_tokens):
        chunk = session.push(chunk,last_only=True)[:, -1].argmax(-1, keepdim=True)
        token = chunk.item()
        generated.append(token)
        if token == opt.eos:
            reason = "eos"
            break
    return dict(generated_ids=generated, stop_reason=reason, cache=opt.cache, model_step=step,
                entry=fn.name, environment=env,**({"deployment":deployment,"extra_weight_bytes":session.cache.lowering.nbytes}
                                                   if deployment else {}))

