"""Checked text generation policies and bounded, single-document CPU decoding."""
from dataclasses import asdict, dataclass, replace
import json
import math
from itertools import zip_longest

from .authoring import TextSpec

from .corpus import BOS, EOS, documents, encode
from .dataset import bind_model_inputs, bind_model_payload, load, model_roots
from .ir import Fault, Function, IndexTensor, compatible_shape
from .runtime import execute


@dataclass(frozen=True)
class Generation:
    entry: str
    model: str | None
    max_new_tokens: int
    recipe: str | None = None
    text: str | None = None
    strategy: str = "greedy"
    temperature: float = 1.
    top_k: int = 257
    seed: int = 0
    cache: str = "full"
    plan: str | None = None

    def policy(self,reader=None):
        fields = asdict(self)
        if self.plan is None:
            fields.pop("plan")
        elif reader is not None:
            fields["deployment"] = reader.deployments[self.plan]
        if self.cache == "full":
            fields.pop("cache")  # Preserve existing generation-test identities.
        return fields

    def model_path(self, source, override=None):
        if override is not None:
            return override
        if self.model is None:
            raise Fault("E-GENERATION-MODEL","Supply a workflow model, a --model argument, or a model path in the generation declaration.")
        return source.parent/self.model

    def spec(self,reader):
        if self.text:
            return reader.text_specs[self.text]
        recipe = reader.recipes[self.recipe]
        return recipe.portable_text or TextSpec(recipe.context,recipe.tokenizer,recipe.documents,recipe.padding)

    def validate(self,eligible=257):
        if self.max_new_tokens < 0 or self.strategy not in ("greedy","sample"):
            raise Fault("E-GENERATION","Choose greedy or sample and a nonnegative token budget.")
        if not (0 < self.temperature and math.isfinite(self.temperature) and 1 <= self.top_k <= eligible
                and 0 <= self.seed < 2**63):
            raise Fault("E-GENERATION","Invalid temperature, top_k or seed.",max_top_k=eligible)
        if self.strategy == "greedy" and (self.temperature,self.top_k,self.seed)!=(1.,eligible,0):
            raise Fault("E-GENERATION","Sampling controls require strategy sample.")


def parse_generation(reader):
    from .testing import number, string
    name = reader.name()
    reader.active = name
    if name in reader.generations:
        raise Fault("E-GENERATION",f"Duplicate generation declaration {name}.")
    reader.take("for")
    entry = reader.name()
    if reader.accept("."):
        reader.take("forward")
        entry += ".forward"
    fn = reader.functions.get(entry)
    if fn is None:
        raise Fault("E-ENTRY",f"Declare the logits entry {entry} first.")
    reader.take("{")
    fields = {}
    while not reader.accept("}"):
        key = "model" if reader.accept("model") else reader.name()
        if key in fields:
            raise Fault("E-GENERATION",f"Repeated generation field {key}.")
        if key in ("recipe","strategy","text","cache","plan"):
            value = reader.name()
        elif key == "model":
            value = string(reader)
        elif key in ("max_new_tokens","seed","top_k"):
            if not reader.token.isascii() or not reader.token.isdigit():
                raise Fault("E-GENERATION",f"{key} requires a nonnegative integer.")
            value = int(reader.token)
            reader.i += 1
        elif key == "temperature":
            value = number(reader)
        else:
            raise Fault("E-GENERATION",f"Unknown generation field {key}.")
        fields[key] = value
    fields.setdefault("model",None)
    missing = {"max_new_tokens"} - fields.keys()
    if missing:
        raise Fault("E-GENERATION","Missing generation fields.",expected=sorted(missing))
    config = Generation(entry,**fields)
    if config.plan and (config.plan not in reader.deployments or config.cache!="incremental"):
        raise Fault("E-DEPLOY","A generation plan must name a preceding deployment and use incremental cache.")
    if config.cache not in ("full","incremental"):
        raise Fault("E-CACHE","Choose cache full or cache incremental.")
    if config.cache == "incremental":
        from .decode import check_incremental
        check_incremental(reader.functions,fn)
    recipe = reader.recipes.get(config.recipe)
    if (bool(config.recipe)==bool(config.text) or (config.model is not None and not config.model.strip())
            or (config.recipe and (recipe is None or recipe.corpus is None))
            or (config.text and config.text not in reader.text_specs)):
        raise Fault("E-GENERATION","Choose one preceding text specification or text recipe. A model path, if given, must be nonempty.")
    roots = model_roots(fn)
    tokens = fn.params.get("tokens")
    spec = config.spec(reader)
    if (not roots or (recipe and roots!=model_roots(reader.functions[recipe.loss])) or fn.params.keys()-roots.keys()!={"tokens"}
            or not isinstance(tokens,IndexTensor) or len(tokens)!=2 or not isinstance(tokens[1],str)
            or not (isinstance(tokens[0],str) or tokens[0]==1)
            or tokens[0]==tokens[1] or not isinstance(fn.result,tuple)
            or not compatible_shape(fn.result,(*tokens,spec.vocabulary))):
        raise Fault("E-GENERATION","Logits must match token axes and the tokenizer vocabulary.",vocabulary=spec.vocabulary)
    if 'top_k' not in fields:
        config = replace(config,top_k=len(spec.eligible()))
    config.validate(len(spec.eligible()))
    reader.generations[name] = config
    reader.active = None


def select_token(logits, ids, config, torch, generator):
    # Legal next IDs are the 256 payload bytes and EOS. Keep IDs in ascending order for ties.
    scores = logits[ids]
    if not scores.isfinite().all().item():
        raise Fault("E-GENERATION","Nonfinite next-token logits.","generate")
    if config.strategy=="greedy":
        return ids[scores.argmax()].item()
    order = scores.argsort(descending=True,stable=True)[:config.top_k]
    ranked = scores[order]
    probs = ((ranked-ranked[0])/config.temperature).softmax(0)
    return ids[order[torch.multinomial(probs,1,generator=generator)]].item()


def prepare(name,config,model,reader,program,torch,env,*,trace=False,payload=None,adapter=None):
    if config.plan and (config.cache!="incremental" or config.plan not in reader.deployments):
        raise Fault("E-DEPLOY","Selected generation plan requires an available incremental deployment.")
    recipe = config.spec(reader)
    fn = program[config.entry]
    evidence = {}
    binder, saved = (bind_model_inputs, model) if payload is None else (bind_model_payload, payload)
    args,_,step = binder(saved,{"tokens":[[recipe.eos if recipe.bos is None else recipe.bos]]},reader,fn,torch,env,evidence=evidence,
                         text_spec=recipe,require_text=bool(config.text),adapter=adapter)
    slot = list(fn.params).index("tokens")
    eligible = torch.tensor(recipe.eligible(),dtype=torch.int64,device="cpu")

    def complete(prompt, *, until=None):
        if "\n" in prompt:
            raise Fault("E-PROMPT","Expected one line of UTF-8 text.","generate")
        history = ([] if recipe.bos is None else [recipe.bos])+recipe.encode(prompt)
        if not history:
            raise Fault("E-PROMPT","An empty prompt requires a BOS token.")
        if len(history)>recipe.context:
            raise Fault("E-CONTEXT","Prompt including BOS exceeds the context.","generate",
                        expected=recipe.context,actual=len(history))
        generated = []
        steps = []
        rng = torch.Generator(device="cpu").manual_seed(config.seed)
        stop = "max_new_tokens"
        session = None
        if config.cache == "incremental":
            from .decode import DecodeSession
            session = DecodeSession(program,fn,args,torch,reader,config.cache,
                                    deployment=reader.deployments.get(config.plan))
        with torch.inference_mode():
            for _ in range(config.max_new_tokens):
                if len(history)>recipe.context:
                    stop = "context_limit"
                    break
                chunk = history[-1:] if session is not None and generated else history
                args[slot] = torch.tensor([chunk],dtype=torch.int64,device="cpu")
                output = (session.push(args[slot],last_only=True) if session is not None
                          else execute(program,fn,args,torch,reader,last_only=True))
                logits = output[0,-1]
                token = select_token(logits,eligible,config,torch,rng)
                if trace:
                    steps.append(dict(input_length=len(history),token=token,logit=logits[token].item()))
                generated.append(token)
                if token==recipe.eos:
                    stop = "eos"
                    break
                if until is not None:
                    partial = recipe.decode_bytes(iter(generated)).decode("utf-8",errors="replace")
                    if until(partial) is not None:
                        stop = "tool_call"
                        break
                history.append(token)
        raw = recipe.decode_bytes(t for t in generated if t!=recipe.eos)
        try:
            continuation = raw.decode("utf-8")
            valid = True
        except UnicodeDecodeError:
            continuation,valid = raw.decode("utf-8","replace"),False
        result = dict(prompt=prompt,continuation=continuation,generated_ids=generated,
                      utf8_valid=valid,stop_reason=stop)
        if trace:
            result["trace"] = steps
        return result

    report = dict(format="axl-generation-1",generation=name,policy=config.policy(reader),model_step=step,
                  model=str(model),context=recipe.context,environment=env,**evidence)
    return complete,report


@dataclass
class GenerationCase:
    name: str
    entry: Function
    generation: str
    prompt: str
    expected: str
    offset: int


def generate(opt,reader,program,torch,env):
    declarations = reader.generations
    name = next(iter(declarations)) if len(declarations)==1 and opt.generation is None else opt.generation
    if name not in declarations:
        raise Fault("E-GENERATION","Select a generation declaration with --generation.","cli",expected=list(declarations))
    overrides = {k:getattr(opt,k) for k in ("strategy","max_new_tokens","temperature","top_k","seed","cache")
                 if getattr(opt,k,None) is not None}
    base = declarations[name]
    if overrides.get("strategy")=="greedy":
        base = replace(base,temperature=1.,seed=0,top_k=len(base.spec(reader).eligible()))
    config = replace(base,**overrides)
    config.validate(len(config.spec(reader).eligible()))
    model = config.model_path(opt.source,opt.model)
    adapter = load(opt.adapter,"axl-adapter-1") if opt.adapter else None
    complete,report = prepare(name,config,model,reader,program,torch,env,trace=opt.trace,adapter=adapter)
    if opt.evaluate:
        if getattr(opt, "fixture", None):
            raise Fault("E-USAGE","Use a tool table to evaluate fixture-backed generation.")
        if not opt.after:
            raise Fault("E-USAGE","Supply a nonempty --after delimiter for evaluation.","cli")
        matches = [r for r in reader.recipes.values() if config.text and r.text==config.text]
        recipe = reader.recipes.get(config.recipe) or (matches[0] if len(matches)==1 else None)
        if not recipe:
            raise Fault("E-EVALUATION","Use a named evaluation to select the corpus.")
        results = list(scored_rows(opt.source,recipe,opt.evaluate,opt.after,complete))
        return dict(report,split=opt.evaluate,correct=sum(row["exact"] for row in results),total=len(results),rows=results)
    if opt.after is not None:
        raise Fault("E-USAGE","--after requires --evaluate.","cli")
    prompt = opt.prompt
    if opt.prompt_file is not None:
        lines = documents(opt.prompt_file)
        if len(lines)!=1:
            raise Fault("E-PROMPT","Prompt file must contain one document.","generate")
        prompt = lines[0]
    if getattr(opt,"replay",None) or getattr(opt,"fixture",None):
        from .tool_execution import run_bound
        return run_bound(opt,reader,complete,report,prompt)
    return dict(report,**complete(prompt))


def scored_rows(source,recipe,partition,delimiter,complete,row_id=None):
    from .corpus import read_documents
    train,valid,_ = read_documents(source,recipe)
    lines = train if partition=="train" else valid
    yield from score_documents(lines,delimiter,complete,row_id,spec=recipe.portable_text)


def score_documents(lines,delimiter,complete,row_id=None,*,spec=None):
    if row_id is not None and not 1<=row_id<=len(lines):
        raise Fault("E-EVALUATION","Row ID outside split.",actual=row_id)
    for i in ([row_id] if row_id is not None else range(1,len(lines)+1)):
        prefix,separator,expected = lines[i-1].partition(delimiter)
        if not separator:
            raise Fault("E-PROMPT","Missing evaluation delimiter.","generate",line=i)
        result = complete(prefix+separator)
        target = [*spec.encode(expected),spec.eos] if spec else [*encode(expected),EOS]
        difference = next((dict(offset=j,expected_id=a,actual_id=b)
                           for j,(a,b) in enumerate(zip_longest(target,result["generated_ids"])) if a!=b),None)
        yield dict(line=i,expected=expected,exact=difference is None,first_difference=difference,**result)


def evaluate(opt,reader,program,torch,env):
    case = reader.evaluations.get(opt.case)
    if not case:
        raise Fault("E-EVALUATION","Choose a declared evaluation.",expected=list(reader.evaluations))
    config = reader.generations[case.generation]
    complete,meta = prepare(case.generation,config,config.model_path(opt.source,opt.model),
                            reader,program,torch,env,trace=opt.row is not None,
                            adapter=load(opt.adapter,"axl-adapter-1") if opt.adapter else None)
    return score_evaluation(opt.source,opt.case,case,reader,complete,meta,opt.row)


def score_evaluation(source,name,case,reader,complete,meta,row_id=None,*,expected_validation=None):
    from .cli import digest
    from .corpus import read_documents, windows
    recipe = reader.recipes[case.recipe]
    train,valid,_ = read_documents(source,recipe)
    if expected_validation is not None and digest(windows(valid,recipe.context,recipe.portable_text))!=expected_validation:
        raise Fault("E-WORKFLOW-DATA","Validation split changed since training.")
    lines = train if case.split=="train" else valid
    report = dict(case=name,model_digest=meta["model_digest"],split=case.split,documents_digest=digest(lines),
                  correct=0,total=0,stops={},failed_rows=[])
    if "adapter_digest" in meta:
        report.update(adapter_digest=meta["adapter_digest"],adapter_step=meta["adapter_step"])
    for row in score_documents(lines,case.delimiter,complete,row_id,spec=recipe.portable_text):
        report["correct"] += int(row["exact"])
        report["total"] += 1
        reason = row["stop_reason"]
        report["stops"][reason] = report["stops"].get(reason,0)+1
        if not row["exact"]:
            report["failed_rows"].append(row["line"])
        if row_id is not None:
            report["row"] = row
    report["passed"] = report["total"]>0 and report["correct"]==report["total"]
    return report


def render(report):
    if report.get("format") == "axl-tool-turn-1":
        return json.dumps(report["transcript"], ensure_ascii=False, indent=2)
    lines = []
    if "rows" in report:
        lines.append(f"{report['correct']}/{report['total']} exact continuations through EOS")
    for row in report.get("rows",[report]):
        lines.append(f"{json.dumps(row['prompt'])} -> {json.dumps(row['continuation'])} ({row['stop_reason']})")
        for step in row.get("trace",[]):
            lines.append(f"  context {step['input_length']} | token {step['token']} | logit {step['logit']:.8g}")
    return "\n".join(lines)
