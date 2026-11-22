"""Local paired inference contracts: evidence, acceptance and deterministic replay."""
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from .compiler import Reader
from .dataset import bind_model_payload,load
from .decode import DecodeSession
from .ir import Fault
from .runtime import execution_precision
from .testing import number


LIMITS = {"min_speedup","max_later_ms","max_prefill_ms","max_total_ms","max_extra_weight_bytes","min_top1","max_mean_kl",
          "min_task_accuracy","max_nll_increase"}


def parse_accept(reader):
    limits = {}
    reader.take("{")
    while not reader.accept("}"):
        name = reader.name()
        if name not in LIMITS or name in limits:
            raise Fault("E-CONTRACT","Unknown or repeated acceptance metric.",metric=name)
        value = number(reader)
        if value<0 or (name in ("min_top1","min_task_accuracy") and value>1):
            raise Fault("E-CONTRACT","Invalid acceptance threshold.",metric=name)
        limits[name] = value
    if not limits:
        raise Fault("E-CONTRACT","Declare at least one measurable threshold.")
    return limits


def difference(torch,expected,actual,spec):
    if expected.shape!=actual.shape:
        return dict(expected_shape=list(expected.shape),actual_shape=list(actual.shape))
    close = torch.isclose(actual,expected,rtol=spec["rtol"],atol=spec["atol"])
    if close.all():
        return None
    index = tuple((~close).nonzero()[0].tolist())
    return dict(index=list(index),expected=expected[index].item(),actual=actual[index].item())


class Pair:
    def __init__(self,torch,reader,program,fn,args,spec,plan):
        self.t,self.reader,self.program,self.fn,self.args = torch,reader,program,fn,args
        self.spec,self.plan = spec,plan

    def session(self,candidate):
        spec = self.plan if candidate else {"checks":self.spec["reference"].removeprefix("axl_"),"decode":{}}
        return DecodeSession(self.program,self.fn,self.args,self.t,self.reader,"incremental",deployment=spec)

    def events(self,s,chunk):
        """Retain one forward's checked outputs and live cache slices for ordered comparison."""
        rows = []
        def record(path,fn,slot,ins,value):
            key = (*path,slot)
            rows.append((key,fn,ins,"expression",value.detach()))
            if key in s.cache.states:
                state = s.cache.states[key]
                if key in s.cache.kv_sites:
                    state = state[:,:,:s.cache.position+chunk.shape[1]]
                rows.append((key,fn,ins,ins.op,state.detach()))
        s.cache.audit = record
        try:
            out = s.push(chunk,last_only=True)
        finally:
            s.cache.audit = None
        return out,rows

    def locate(self,row):
        key,fn,ins,kind,_ = row
        current = self.fn
        route = []
        for slot in key[:-1]:
            call = current.code[slot-len(current.params)]
            child = call.op
            fields = [current.code[i-len(current.params)].op[6:] for i in call.operands
                      if i>=len(current.params) and current.code[i-len(current.params)].op.startswith("field:")]
            route.append(dict(function=current.name,slot=slot,callee=child,parameter_fields=fields))
            current = self.program[child]
        loc = self.reader.location(ins.offset,function=fn.name)
        return dict(location={**loc,"definition":fn.name},operation=ins.op,call_path=route,
                    slot=key[-1],component=kind)

    def compare_prefix(self,prompt,count,forced=None):
        t = self.t
        a,b = self.session(False),self.session(True)
        chunk = t.tensor([prompt])
        first = None
        matches = 0
        for step in range(count):
            for arm,session in (("reference",a),("candidate",b)):
                try:
                    values = self.events(session,chunk)
                except Fault as exc:
                    exc.data.update(arm=arm,step=step,input_position=len(prompt)-1+step)
                    raise
                if arm=="reference":
                    gold,left = values
                else:
                    out,right = values
            if len(left)!=len(right):
                raise Fault("E-CONTRACT","Mismatched audit event counts.")
            if first is None:
                for l,r in zip(left,right):
                    if l[0]!=r[0] or l[3]!=r[3]:
                        raise Fault("E-CONTRACT","Mismatched replay event order.")
                    diff = difference(t,l[-1],r[-1],self.spec)
                    if diff:
                        first = dict(step=step,input_position=len(prompt)-1+step,
                                     **self.locate(l),**diff)
                        break
            winner = gold[:,-1].argmax(-1,keepdim=True)
            matches += int(t.equal(winner,out[:,-1].argmax(-1,keepdim=True)))
            chunk = winner if forced is None else t.tensor([[forced[step]]])
        return dict(first_divergence=first,greedy_matches=matches,positions=count)

    def timing(self,prompt):
        t = self.t
        samples = [[],[]]
        first,total = [],[]
        extra = 0
        for trial in range(self.spec["repeats"]+1):
            for arm in (trial%2,1-trial%2):
                s = self.session(arm)
                chunk = t.tensor([prompt])
                times = []
                for _ in range(self.spec["tokens"]):
                    start = perf_counter()
                    try:
                        chunk = s.push(chunk,last_only=True)[:,-1].argmax(-1,keepdim=True)
                    except Fault as exc:
                        exc.data.update(arm="candidate" if arm else "reference",step=len(times))
                        raise
                    times.append(1000*(perf_counter()-start))
                if trial:
                    samples[arm].append(sum(times[1:])/(len(times)-1))
                    if arm:
                        first.append(times[0])
                        total.append(sum(times))
                if arm:
                    extra = s.cache.lowering.nbytes
        ref,cand = map(median,samples)
        return dict(reference_ms=ref,candidate_ms=cand,speedup=ref/cand,extra_weight_bytes=extra,
                    candidate_prefill_ms=median(first),candidate_total_ms=median(total),
                    reference_trials_ms=samples[0],candidate_trials_ms=samples[1])

    def diagnostic(self,prompt):
        # Inject into a fresh computed projection after prefill. Both sessions
        # have private caches and the weight tensors are never mutated.
        t = self.t
        observed = []
        for arm in (False,True):
            s = self.session(arm)
            chunk = s.push(t.tensor([prompt]),last_only=True)[:,-1].argmax(-1,keepdim=True)
            site = []
            def inject(path,fn,slot,ins,value):
                if not site and ins.op=="matmul" and (not self.plan["decode"] or fn.name in self.plan["decode"]):
                    value.fill_(float("nan"))
                    site.append((fn.name,slot))
            s.cache.audit = inject
            try:
                s.push(chunk,last_only=True)
            except Fault as exc:
                observed.append(dict(code=exc.data["code"],location=exc.data.get("location"),site=site))
            else:
                observed.append(None)
        good = (observed[0] is not None and observed[0]==observed[1] and
                observed[0]["code"]=="E-NUMERIC" and bool(observed[0]["site"]))
        return dict(matched=good,reference=observed[0],candidate=observed[1])

    def quality(self,prompt,targets):
        t = self.t
        a,b,free,base_free = self.session(False),self.session(True),self.session(True),self.session(False)
        chunk = greedy = base_greedy = t.tensor([prompt])
        kl = base_nll = nll = 0.
        matches = 0
        correct = base_correct = True
        changed = None
        for i,target in enumerate(targets):
            p = a.push(chunk,last_only=True)[0,-1].double().log_softmax(-1)
            q = b.push(chunk,last_only=True)[0,-1].double().log_softmax(-1)
            winner,other = int(p.argmax()),int(q.argmax())
            if winner==other:
                matches += 1
            elif changed is None:
                changed = dict(step=i,reference_id=winner,candidate_id=other,
                    reference_probabilities=[float(p[j].exp()) for j in (winner,other)],
                    candidate_probabilities=[float(q[j].exp()) for j in (winner,other)])
            kl += float((p.exp()*(p-q)).sum())
            base_nll -= float(p[target])
            nll -= float(q[target])
            greedy = free.push(greedy,last_only=True)[:,-1].argmax(-1,keepdim=True)
            base_greedy = base_free.push(base_greedy,last_only=True)[:,-1].argmax(-1,keepdim=True)
            correct &= int(greedy.item())==target
            base_correct &= int(base_greedy.item())==target
            chunk = t.tensor([[target]])
        return dict(tokens=len(targets),matches=matches,kl=kl,nll=nll,reference_nll=base_nll,
                    exact=correct,reference_exact=base_correct,first_changed_prediction=changed)


def run_contract(owner,case,replay):
    from .cli import environment
    from .weight_import import import_weights
    spec = owner.benchmarks[case]
    root = Path(owner.filename).parent
    source = root/spec["source"]
    model_path = root/spec["profile"]/source.name if "profile" in spec else source
    reader = Reader(source.read_text(encoding="utf-8-sig"),model_path)
    program = reader.compile()
    plan = owner.deployments.get(spec["candidate"])
    if plan is None:
        raise Fault("E-CONTRACT","Unknown candidate deployment.",candidate=spec["candidate"])
    prompts = json.loads((root/spec["inputs"]).read_bytes())
    if not isinstance(prompts,list) or not prompts or any(not isinstance(p,list) or not p or
            any(type(x)!=int or x<0 for x in p) for p in prompts):
        raise Fault("E-CONTRACT","Inputs must contain nonempty token-ID rows.")
    with execution_precision(reader.precision),TemporaryDirectory() as temp:
        t,env = environment()
        with t.inference_mode():
            if "checkpoint" in spec:
                path,entry = root/spec["checkpoint"],spec["entry"]
            else:
                path = Path(temp)/"base.axlw"
                imp = reader.weight_imports.get(spec["weights"])
                if imp is None:
                    raise Fault("E-CONTRACT","Unknown weight import.")
                entry = imp.entry
                import_weights(SimpleNamespace(source=model_path,case=spec["weights"],out=path),reader,program,t,env)
            if entry not in program:
                raise Fault("E-CONTRACT","Unknown loss-free inference entry.",entry=entry)
            fn = program[entry]
            def bound_run():
                saved = load(path,"axl-model-2")
                tokenizer = reader.text_specs.get(spec.get("text_spec"))
                if "text_spec" in spec and tokenizer is None:
                    raise Fault("E-CONTRACT","Unknown held-out tokenizer.")
                args,_,step = bind_model_payload(saved,{"tokens":[prompts[0]]},reader,fn,t,env,
                                                 text_spec=tokenizer,require_text=tokenizer is not None)
                with path.open("rb") as f:
                    weight_digest = hashlib.file_digest(f,"sha256").hexdigest()
                result = evaluate(Pair(t,reader,program,fn,args,spec,plan),prompts,root,owner,case,replay,env,step)
                result["weight_sha256"] = weight_digest
                result["model_source_digest"] = reader.source_digest()
                return result
            # A traceback can retain views into the temporary mmap on Windows.
            try:
                return bound_run()
            except Fault as exc:
                failure = exc.data.copy()
            error = Fault(failure["code"],failure["message"])
            error.data = failure
            raise error


def heldout_rows(pair,root):
    spec = pair.spec
    if "heldout" not in spec:
        return [],None
    tokenizer = pair.reader.text_specs.get(spec["text_spec"])
    if tokenizer is None:
        raise Fault("E-CONTRACT","Unknown held-out tokenizer.")
    raw = (root/spec["heldout"]).read_bytes()
    documents = json.loads(raw)
    if not isinstance(documents,list) or not documents:
        raise Fault("E-CONTRACT","Supply a nonempty held-out array.")
    rows = []
    for d in documents:
        if not isinstance(d,dict) or set(d)!={"prompt","completion"} or any(not isinstance(v,str) for v in d.values()):
            raise Fault("E-CONTRACT","Each held-out row requires prompt and completion strings.")
        prefix = ([] if tokenizer.bos is None else [tokenizer.bos])+tokenizer.encode(d["prompt"])
        answer = tokenizer.encode(d["completion"])+([] if tokenizer.eos is None else [tokenizer.eos])
        if not prefix or not answer or len(prefix)+len(answer)-1>tokenizer.context:
            raise Fault("E-CONTRACT","Held-out row is empty or exceeds the model context.")
        rows.append((prefix,answer))
    return rows,hashlib.sha256(raw).hexdigest()


def evaluate(pair,prompts,root,owner,case,replay,env,step):
    spec = pair.spec
    rows,data_hash = heldout_rows(pair,root)
    def command(selector):
        return [sys.executable,"-m","axl","benchmark",str(Path(owner.filename).resolve()),"--case",case,"--replay",selector]
    if replay is not None:
        kind,sep,n = replay.partition(":")
        count = len(rows) if kind=="heldout" else len(prompts)
        if kind not in ("heldout","workload","diagnostic") or not sep or not n.isdecimal() or not 0<=int(n)<count:
            raise Fault("E-REPLAY","Use workload:N, heldout:N or diagnostic:N with a valid zero-based row.")
        if kind=="diagnostic":
            probe = pair.diagnostic(prompts[int(n)])
            return dict(case=case,replay=replay,passed=probe["matched"],diagnostics=probe)
        try:
            if kind=="heldout":
                p,y = rows[int(n)]
                result = pair.compare_prefix(p,len(y),y)
                result["quality"] = pair.quality(p,y)
            else:
                result = pair.compare_prefix(prompts[int(n)],spec["tokens"])
        except Fault as exc:
            return dict(case=case,replay=replay,passed=False,status="execution_fault",diagnostic=exc.data)
        return dict(case=case,replay=replay,**result)

    audit,quality,timings = [],[],[]
    for i,p in enumerate(prompts):
        try:
            timings.append(pair.timing(p))
        except Fault as exc:
            return dict(case=case,passed=False,status="execution_fault",diagnostic=exc.data,
                        replay_argv=command(f"workload:{i}"))
        a = pair.compare_prefix(p,spec["tokens"])
        if a["first_divergence"] or a["greedy_matches"]!=a["positions"]:
            a["replay_argv"] = command(f"workload:{i}")
        audit.append(a)
    for i,(p,y) in enumerate(rows):
        try:
            q = pair.quality(p,y)
        except Fault as exc:
            return dict(case=case,passed=False,status="execution_fault",diagnostic=exc.data,
                        replay_argv=command(f"heldout:{i}"))
        q["replay_argv"] = command(f"heldout:{i}")
        quality.append(q)
    metrics = dict(min_speedup=min(r["speedup"] for r in timings),
                   max_later_ms=max(r["candidate_ms"] for r in timings),
                   max_prefill_ms=max(r["candidate_prefill_ms"] for r in timings),
                   max_total_ms=max(r["candidate_total_ms"] for r in timings),
                   max_extra_weight_bytes=max(r["extra_weight_bytes"] for r in timings))
    if quality:
        total = sum(q["tokens"] for q in quality)
        metrics.update(min_top1=sum(q["matches"] for q in quality)/total,
            max_mean_kl=max(0.,sum(q["kl"] for q in quality)/total),
            max_nll_increase=sum(q["nll"]-q["reference_nll"] for q in quality)/total,
            min_task_accuracy=sum(q["exact"] for q in quality)/len(quality))
    criteria = []
    for limit,target in spec["accept"].items():
        actual = metrics.get(limit)
        ok = actual is not None and (actual>=target if limit.startswith("min_") else actual<=target)
        criteria.append(dict(metric=limit,threshold=target,observed=actual,passed=ok))
    if spec["policy"]=="strict":
        for metric,observed in (("logits_cache_and_checked_expressions",all(not a["first_divergence"] for a in audit)),
                                ("greedy_ids",all(a["positions"]==a["greedy_matches"] for a in audit)),
                                ("injected_fault_location",pair.diagnostic(prompts[0])["matched"])):
            criteria.append(dict(metric=metric,threshold=True,observed=observed,passed=observed))
            if metric=="injected_fault_location" and not observed:
                criteria[-1]["replay_argv"] = command("diagnostic:0")
    needs = spec["policy"]=="approximate" and not (quality and "checkpoint" in spec and step>0)
    passed = not needs and all(c["passed"] for c in criteria)
    changed = [dict(row=i,**q["first_changed_prediction"],replay_argv=q["replay_argv"])
               for i,q in enumerate(quality) if q["first_changed_prediction"]]
    missed = [dict(row=i,replay_argv=q["replay_argv"]) for i,q in enumerate(quality) if not q["exact"]]
    kernels = {"bf16":"bf16 matmul","int8":"aten::_weight_int8pack_mm","dynamic":"quantized::linear_dynamic",
               "packed":"concatenated FP matmul","native":"eager matmul"}
    return dict(case=case,passed=passed,status="needs_evidence" if needs else ("passed" if passed else "failed"),
                evidence_needed="trained checkpoint with positive step and held-out completions" if needs else None,
                policy=spec["policy"],reference=spec["reference"],deployment=pair.plan,
                kernels={k:kernels[v] for k,v in pair.plan["decode"].items()},benchmark_argv=command("")[:-2],
                environment={**env,"machine":platform.machine(),"processor":platform.processor(),
                             "threads":pair.t.get_num_threads(),"quantized_engine":pair.t.backends.quantized.engine},
                criteria=criteria,timings=timings,audit=audit,quality=dict(rows=len(quality),
                    positions=sum(q["tokens"] for q in quality),exact=sum(q["exact"] for q in quality),
                    reference_exact=sum(q["reference_exact"] for q in quality),
                    changed_rows=len(changed),first_changes=changed[:3],first_missed_tasks=missed[:3],
                    worst_kl_replay=max(quality,key=lambda q:q["kl"]/q["tokens"])["replay_argv"] if quality else None,
                    replay_first_row=command("heldout:0") if rows else None),
                evidence=dict(checkpoint_step=step,heldout_sha256=data_hash,source=spec["source"],
                              checkpoint=spec.get("checkpoint"),weights=spec.get("weights")))
