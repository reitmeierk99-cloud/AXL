import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

from .compiler import Reader
from .ir import Fault


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checkpoint_write(path,data):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8",dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data,f,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def restore(path, signature, leaves, torch):
    from .dataset import restore_tensors
    ck = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(ck,dict) or ck.get("signature")!=signature or type(ck.get("step")) is not int or ck["step"]<0:
        raise Fault("E-CHECKPOINT", "Checkpoint configuration or step is incompatible.","resume")
    states = ck.get("parameters")
    if not isinstance(states,dict) or set(states)!=set(signature["trainable"]):
        raise Fault("E-CHECKPOINT", "Parameter set differs from checkpoint.","resume")
    restore_tensors(states,{name:leaves[name] for name in states},torch)
    return ck["step"]


class Arguments(argparse.ArgumentParser):
    def error(self,message):
        raise Fault("E-USAGE",message,"cli")


def options(argv):
    parser = Arguments(prog="axl")
    actions = parser.add_subparsers(dest="action",required=True)
    starter = actions.add_parser("init",help="Create an editable numeric or text project")
    starter.add_argument("directory",type=Path)
    starter.add_argument("--template",choices=("numeric","text"),default="numeric")
    experiment = actions.add_parser("experiment",help="Compare two fixed-budget studies on identical cases")
    experiment.add_argument("source",type=Path)
    experiment.add_argument("--case",required=True)
    experiment.add_argument("--seeds", type=int, nargs="+", help="Train both recipes at each listed sampler seed")
    mode = experiment.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path,help="Train both endpoints into a new directory")
    mode.add_argument("--models",nargs=2,type=Path,metavar=("BASE","CANDIDATE"))
    mode.add_argument("--reports",nargs=2,type=Path,metavar=("BASE","CANDIDATE"))
    study = actions.add_parser("study",help="Evaluate declared updates in one continuous training run")
    study.add_argument("source",type=Path)
    study.add_argument("--case",required=True)
    study.add_argument("--out",type=Path,required=True)
    study.add_argument("--keep-last",action="store_true",help="Also retain the fixed-budget endpoint for independent comparisons")
    bench = actions.add_parser("benchmark",help="compare a declared local model against a framework reference")
    bench.add_argument("source",type=Path)
    bench.add_argument("--case")
    bench.add_argument("--replay",help="Replay workload:N, heldout:N or diagnostic:N (zero-based).")
    infer = actions.add_parser("infer",help="run a self-contained AXL inference bundle")
    infer.add_argument("bundle",type=Path)
    request = infer.add_mutually_exclusive_group(required=True)
    request.add_argument("--prompt")
    request.add_argument("--inputs",type=Path)
    verify = actions.add_parser("verify", help="compare eager and reference executions")
    verify.add_argument("source", type=Path)
    job = verify.add_mutually_exclusive_group(required=True)
    job.add_argument("--entry")
    job.add_argument("--recipe")
    verify.add_argument("--case",help="Run this saved-model test on both complete and resumed recipe builds")
    verify.add_argument("--prediction-entry",help="Forward function for held-out recipe predictions")
    verify.add_argument("--inputs", type=Path)
    verify.add_argument("--model", type=Path)
    verify.add_argument("--direction", type=Path, help="JSON directions keyed by input or parameter path")
    verify.add_argument("--backends",nargs=2,metavar=("REFERENCE","CANDIDATE"))
    verify.add_argument("--trainable",nargs="+")
    verify.add_argument("--lr",type=float,default=0.25)
    verify.add_argument("--text", action="store_true")
    from .verification import Tolerances
    for name, default in vars(Tolerances()).items():
        verify.add_argument("--"+name.replace("_","-"), type=float, default=default)
    for action in ("check","run","train"):
        cmd = actions.add_parser(action)
        cmd.add_argument("source",type=Path)
        cmd.add_argument("--entry",required=action!="check")
        cmd.add_argument("--inputs",required=action!="check",type=Path)
        if action in ("run","train"):
            cmd.add_argument("--target",choices=("torch-cpu","stdlib-cpu"),default="torch-cpu")
        if action=="check":
            cmd.add_argument("--brief",action="store_true",help="return a compact declaration summary")
        if action=="train":
            cmd.add_argument("--trainable",nargs="+",required=True)
            cmd.add_argument("--exclude",nargs="+",default=[])
            cmd.add_argument("--gradient-mode",choices=("forward","reverse"),help="stdlib differentiation algorithm")
            cmd.add_argument("--observe-grad",nargs="+",default=[])
            cmd.add_argument("--lr",required=True,type=float)
            cmd.add_argument("--steps",type=int,default=1)
            cmd.add_argument("--checkpoint",type=Path)
            cmd.add_argument("--model-out",type=Path)
            cmd.add_argument("--resume",type=Path)
    fit = actions.add_parser("fit", help="train on a local dataset")
    fit.add_argument("source", type=Path)
    fit.add_argument("--entry", required=True)
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--trainable", nargs="+", required=True)
    fit.add_argument("--exclude",nargs="+",default=[])
    fit.add_argument("--lr", type=float, required=True)
    fit.add_argument("--momentum", type=float, default=0.0)
    fit.add_argument("--batch-size", type=int, required=True)
    fit.add_argument("--epochs", type=int, required=True)
    fit.add_argument("--seed", type=int, default=0, help="epoch shuffle seed")
    fit.add_argument("--no-shuffle", action="store_true")
    from .rows import PORTABLE_SAMPLER, TORCH_SAMPLER
    fit.add_argument("--sampler", choices=(PORTABLE_SAMPLER,TORCH_SAMPLER),
                     help="Choose the row order for a shuffled, unsharded numeric fit")
    fit.add_argument("--max-steps", type=int, help="pause after this many additional updates")
    fit.add_argument("--checkpoint", type=Path)
    fit.add_argument("--resume", type=Path)
    fit.add_argument("--model-out", type=Path)
    predict = actions.add_parser("predict", help="run with saved model parameters")
    predict.add_argument("source", type=Path)
    predict.add_argument("--entry", required=True)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--adapter",type=Path)
    predict.add_argument("--inputs", type=Path, required=True)
    predict.add_argument("--target",choices=("torch-cpu","stdlib-cpu"),default="torch-cpu")
    decode = actions.add_parser("decode", help="greedily continue a single row of token IDs")
    decode.add_argument("source", type=Path)
    decode.add_argument("--entry", required=True)
    decode.add_argument("--model", type=Path, required=True)
    decode.add_argument("--inputs", type=Path, required=True)
    decode.add_argument("--adapter", type=Path)
    decode.add_argument("--max-new-tokens", type=int, required=True)
    decode.add_argument("--eos", type=int)
    decode.add_argument("--cache", choices=("incremental","full"), default="incremental")
    decode.add_argument("--plan",help="AXL deployment name")
    decode.add_argument("--policy-file",type=Path,help="External AXL deployment declarations")
    generate = actions.add_parser("generate",help="complete a text prompt with a saved AXL model")
    generate.add_argument("source",type=Path)
    generate.add_argument("--generation")
    generate.add_argument("--model",type=Path)
    generate.add_argument("--adapter",type=Path)
    prompt = generate.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file",type=Path)
    prompt.add_argument("--replay",type=Path,help="Replay a recorded fixture-backed generation")
    generate.add_argument("--fixture",action="append",help="Bind a declared local tool fixture (repeat per tool)")
    prompt.add_argument("--evaluate",choices=("train","validation"))
    generate.add_argument("--after",help="evaluate the suffix following the first literal delimiter")
    generate.add_argument("--max-new-tokens",type=int)
    generate.add_argument("--strategy",choices=("greedy","sample"))
    generate.add_argument("--seed",type=int)
    generate.add_argument("--temperature",type=float)
    generate.add_argument("--top-k",type=int)
    generate.add_argument("--trace",action="store_true")
    generate.add_argument("--cache",choices=("incremental","full"))
    generate.add_argument("--text",action="store_true")
    evaluation = actions.add_parser("evaluate",help="score a named AXL evaluation")
    evaluation.add_argument("source",type=Path)
    evaluation.add_argument("--case",required=True)
    evaluation.add_argument("--row",type=int,help="trace one one-based document ID")
    evaluation.add_argument("--model",type=Path)
    evaluation.add_argument("--adapter",type=Path)
    comparison = actions.add_parser("compare",help="compare a parent and its children across named evaluations")
    comparison.add_argument("source",type=Path)
    comparison.add_argument("--case",required=True)
    comparison.add_argument("--text",action="store_true")
    inspect = actions.add_parser("inspect", help="inspect types and trace one AXL definition")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("--entry")
    inspect.add_argument("--trainable",nargs="+")
    inspect.add_argument("--exclude",nargs="+",default=[])
    inspect.add_argument("--local",help="inspect a local by call path relative to the entry")
    inspect.add_argument("--head", type=int, help="show one head of a [B,H,T,S] result with bound inputs")
    inspect.add_argument("--inputs", type=Path)
    inspect.add_argument("--model", type=Path)
    inspect.add_argument("--text", action="store_true", help="show a human-readable inspection")
    inspect.add_argument("--canonical", action="store_true", help="include the versioned canonical typed graph in JSON")
    inspect.add_argument("--receipt",type=Path,help="inspect a saved workflow run")
    workflow = actions.add_parser("workflow",help="execute typed AXL experiment stages")
    workflow.add_argument("source",type=Path)
    workflow.add_argument("--case",help="workflow name, optional when only one is declared")
    workflow.add_argument("--runs-dir",type=Path,default=Path("axl-runs"))
    workflow.add_argument("--text",action="store_true")
    preview = actions.add_parser("preview",help="inspect text training windows and next-token targets")
    preview.add_argument("source",type=Path)
    preview.add_argument("--recipe")
    preview.add_argument("--split",choices=("train","validation"),default="train")
    preview.add_argument("--limit",type=int,default=2)
    preview.add_argument("--batch",type=int,help="Preview a one-based batch in first-epoch sampler order")
    preview.add_argument("--text",action="store_true",help="display the scored next-byte pairs")
    build = actions.add_parser("build", help="execute a training declaration in AXL")
    build.add_argument("source", type=Path)
    build.add_argument("--recipe")
    build.add_argument("--gradient-mode", choices=("forward","reverse"), help="stdlib differentiation algorithm")
    build.add_argument("--target",help="Check the training target before loading data or publishing weights")
    build.add_argument("--model-out", type=Path)
    build.add_argument("--adapter-out", type=Path)
    build.add_argument("--checkpoint", type=Path)
    build.add_argument("--resume", type=Path)
    build.add_argument("--max-steps", type=int)
    build.add_argument("--max-batches",type=int,help="pause after this many microbatches, including a partial accumulation")
    build.add_argument("--trace-updates",action="store_true",help="include every applied rate and effective row count")
    build.add_argument("--audit-updates",action="store_true",help="include row IDs, loss, gradients and weights per update")
    build.add_argument("--brief",action="store_true",help="compact JSON with the training outcome and selected artifact")
    score = actions.add_parser("score-adapter",help="score the checkpoint-selected packed-base adapter on a reserved test split")
    score.add_argument("source",type=Path)
    score.add_argument("--recipe")
    score.add_argument("--model",type=Path,required=True,help="Verified packed base used for training")
    score.add_argument("--adapter",type=Path,required=True)
    score.add_argument("--checkpoint",type=Path,required=True,help="Completed training checkpoint containing validation-selected factors")
    score.add_argument("--mixed-storage",type=Path,help="Exact frozen BF16 policy from the completed mixed-storage training checkpoint")
    score.add_argument("--bounded-loss-rows",type=int,help="Bound final vocabulary projection rows; default is dense")
    score.add_argument("--bounded-eval-examples",type=int,help="Bound final examples per call; requires bounded vocabulary loss")
    portable_adapter = actions.add_parser("export-adapter",help="export validation-selected mixed LoRA factors in external linear layout")
    portable_adapter.add_argument("source",type=Path)
    portable_adapter.add_argument("--recipe")
    portable_adapter.add_argument("--model",type=Path,required=True)
    portable_adapter.add_argument("--checkpoint",type=Path,required=True)
    portable_adapter.add_argument("--adapter",type=Path,required=True)
    portable_adapter.add_argument("--mixed-storage",type=Path,required=True)
    portable_adapter.add_argument("--peft-qwen-text",type=Path,help="Optional explicit inventory-pinned Qwen3.5 text-only PEFT target map JSON")
    portable_adapter.add_argument("--merged-qwen-text",type=Path,help="Optional explicit inventory-pinned Qwen3.5 text-only merged Safetensors map and tile bounds JSON (optional pinned local text assets)")
    portable_adapter.add_argument("--out",type=Path,required=True)
    portable_adapter.set_defaults(bounded_loss_rows=None,bounded_eval_examples=None)
    plan = actions.add_parser("plan",help="resolve the training schedule without performing an update")
    plan.add_argument("source",type=Path)
    plan.add_argument("--recipe")
    plan.add_argument("--spec",help="Inspect a checked model specification without loading weights or data")
    plan.add_argument("--target",help="Backend name or local restricted target JSON. Check before loading data.")
    probe = actions.add_parser("probe",help="Observe one isolated optimizer update")
    probe.add_argument("source",type=Path)
    probe.add_argument("--recipe")
    for action_parser in (build,probe,plan,preview):
        action_parser.add_argument("--stream-text",action="store_true",help="Use disk-backed text windows and bounded minibatches")
    for action_parser in (build,probe):
        action_parser.add_argument("--mixed-storage",type=Path,help="Opt-in JSON frozen BF16 storage policy; packed-base CPU f32 build or probe")
        action_parser.add_argument("--factorized-lora",action="store_true",help="Opt in to checked CPU factorized LoRA projection training")
        action_parser.add_argument("--bounded-loss-rows",type=int,help="Limit frozen tied-head vocabulary loss to this many token rows; requires --factorized-lora")
        action_parser.add_argument("--bounded-eval-examples",type=int,help="Bound epoch evaluation to this many examples; requires bounded vocabulary loss and a proven sample-independent prefix")
    probe.add_argument("--resume",type=Path)
    probe.add_argument("--target",default="torch-cpu")
    doctor = actions.add_parser("doctor",help="Exercise a CPU backend or check CUDA hardware readiness")
    doctor.add_argument("--text",action="store_true")
    doctor.add_argument("--target",choices=("torch-cpu","stdlib-cpu","torch-cuda"),default="torch-cpu")
    doctor.add_argument("--device-index",type=int,help="CUDA preflight only: process-visible device ordinal")
    shard = actions.add_parser("shard",help="pack independent numeric rows into a new local sharded dataset")
    shard.add_argument("source",type=Path)
    shard.add_argument("--recipe")
    shard.add_argument("--rows",type=int,required=True)
    shard.add_argument("--out",type=Path,required=True)
    test = actions.add_parser("test", help="run native numeric and gradient assertions")
    test.add_argument("source", type=Path)
    test.add_argument("--target",choices=("torch-cpu","stdlib-cpu"),default="torch-cpu")
    test.add_argument("--model",type=Path,help="Bind a saved model to a numeric test or generation tool table")
    test.add_argument("--row",help="Replay one tool table row by its reported ID (requires --case)")
    test.add_argument("--case", help="run one named test")
    test.add_argument("--text", action="store_true", help="show a human-readable report")
    for action in ("edit", "undo"):
        tool = actions.add_parser(action)
        tool.add_argument("source", type=Path)
        tool.add_argument("--base", required=True)
        tool.add_argument("--reason", default="")
        tool.add_argument("--expect", help="require exact candidate source digest from preview")
        tool.add_argument("--request-id", help="optional retry key for publication")
        tool.add_argument("--text", action="store_true")
        if action == "edit":
            tool.add_argument("--target", required=True)
            value = tool.add_mutually_exclusive_group(required=True)
            value.add_argument("--value")
            value.add_argument("--value-file", type=Path)
            tool.add_argument("--commit", action="store_true", help="publish this edit; default is preview")
        else:
            tool.add_argument("--dry-run", action="store_true")
    actions.add_parser("capabilities",help="list runtime profiles, local formats and registered operations")
    actions.add_parser("history").add_argument("source", type=Path)
    assets = actions.add_parser("verify-weight-files",help="check local weight index and shard SHA-256 values")
    assets.add_argument("manifest",type=Path)
    assets.add_argument("--directory",type=Path,required=True)
    importer = actions.add_parser("import-weights",help="import a declared local tensor state dictionary")
    importer.add_argument("source",type=Path)
    importer.add_argument("--case")
    importer.add_argument("--budget-mib",type=int,help="reject packed import if estimated additional workspace exceeds this budget")
    importer.add_argument("--buffer-bytes",type=int,help="streaming Safetensors payload buffer size")
    dest = importer.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out",type=Path)
    dest.add_argument("--plan",action="store_true")
    export = actions.add_parser("export-weights",help="export native parameters through a declared mapping")
    export.add_argument("source",type=Path)
    export.add_argument("--case")
    export.add_argument("--model",type=Path,required=True)
    export.add_argument("--out",type=Path,required=True)
    profile = actions.add_parser("profile",help="run a training recipe in fresh CPU f64 and f32 processes")
    profile.add_argument("source",type=Path)
    subject = profile.add_mutually_exclusive_group()
    subject.add_argument("--recipe")
    subject.add_argument("--study", help="Profile a complete checkpoint study with --breakdown")
    profile.add_argument("--breakdown", action="store_true", help="Measure exclusive CPU training phases and weight checks")
    profile.add_argument("--target", choices=("torch-cpu","stdlib-cpu"),default="torch-cpu")
    profile.add_argument("--steps",type=int,help="maximum updates for stdlib or for a CPU recipe with --breakdown")
    profile.add_argument("--repeats",type=int,help="independent measurements per stdlib gradient mode")
    tokenize = actions.add_parser("tokenize",help="inspect a text contract's exact token IDs and decoded bytes")
    tokenize.add_argument("source",type=Path)
    tokenize.add_argument("--case")
    query = tokenize.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--goldens",type=Path,help="check reference token IDs and decoded bytes")
    tokenize.add_argument("--special",action="store_true")
    merger = actions.add_parser("merge",help="fold a LoRA adapter into standalone native weights")
    merger.add_argument("source",type=Path)
    merger.add_argument("--case")
    merger.add_argument("--model",type=Path)
    merger.add_argument("--adapter",type=Path)
    merger.add_argument("--verify-inputs",type=Path)
    merger.add_argument("--out",required=True,type=Path)
    upgrade = actions.add_parser("upgrade-model")
    upgrade.add_argument("source", type=Path)
    upgrade.add_argument("--model", type=Path, required=True)
    upgrade.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def command(opt):
    revision = None
    if opt.action=="verify-weight-files":
        from .weight_assets import verify_weight_files
        return verify_weight_files(opt.manifest,opt.directory)
    if opt.action=="init":
        from .starter import init
        return init(opt.directory,opt.template)
    if opt.action=="doctor":
        if opt.target=="torch-cuda":
            from .cuda_preflight import doctor
            return doctor(opt.device_index)
        if opt.device_index is not None:
            raise Fault("E-USAGE","--device-index is available only for CUDA hardware preflight.")
        if opt.target=="stdlib-cpu":
            from .portable import doctor
        else:
            from .targets import doctor
        return doctor()
    if opt.action=="capabilities":
        from .ir import OPS
        from . import __version__
        from .portable import NAME, OPS as PORTABLE_OPS
        return dict(version=__version__,devices={"cpu":["f64","f32"]},default="cpu f64",
                    diagnostics={"torch-cuda":{"scope":"hardware-preflight","precision":["f32"],"axl_training_supported":False}},
                    backends={"torch-cpu":{"precision":["f32","f64"]},NAME:{"precision":["f64"],
                                "commands":["run","train","build","predict","probe","test"],"recipes":"unsharded numeric f64 SGD or AdamW",
                                "optimizer":"sgd","recipe_optimizers":["sgd","adamw"],"gradient_modes":["reverse","forward"],
                                "default_gradient_mode":"reverse","initializers":["zeros","ones","xavier_uniform"],
                                "recipe_controls":["group","select","patience","min_delta","eval_every"],
                                "operators":sorted(PORTABLE_OPS)}},
                    decode={"modes":["full","incremental"],"state":"request-local","device":"cpu",
                            "compact_grouped_kv":True,"last_position_projection":True},
                    framework_references=["transformers_qwen35_text"],
                    tokenizer_profiles=["utf8_bytes","ByteLevel-BPE/no-regex","Qwen3.5 NFC/Split/ByteLevel"],
                    adapter_execution={"default":"dense","opt_in":"factorized-v1","commands":["build","probe"],
                                       "flag":"--factorized-lora","backend":"torch-cpu",
                                       "scope":"proven RHS matmul, unsharded non-corpus recipes; training only",
                                       "device_fit_verified":False},
                    loss_execution={"default":"dense","opt_in":"bounded-frozen-head-v1","flag":"--bounded-loss-rows",
                                    "commands":["build","probe"],"backend":"torch-cpu",
                                    "scope":"sole masked CE of frozen tied-head projection; requires factorized LoRA; no separate metric",
                                    "device_fit_verified":False},
                    eval_execution={"default":"whole-split","flag":"--bounded-eval-examples",
                                    "commands":["build","probe"],"backend":"torch-cpu",
                                    "scope":"epoch loss only; sample-independent checked prefix; requires bounded loss",
                                    "device_fit_verified":False},
                    selected_holdout={"command":"score-adapter","backend":"torch-cpu","default":"dense",
                                      "opt_in":["--bounded-loss-rows","--bounded-eval-examples"],
                                      "scope":"checkpoint-selected packed-base from_model adapter, ordinary independent test split, tied-head masked CE",
                                      "device_fit_verified":False},
                    selected_adapter_export={"command":"export-adapter","backend":"torch-cpu","precision":"f32",
                        "format":"axl-selected-lora-safetensors-1","scope":"completed mixed checkpoint-selected LoRA, exact packed base and transposed linear weight mappings",
                        "external_runtime_verified":False,"device_fit_verified":False,
                        "optional_peft_qwen_text":{"flag":"--peft-qwen-text","format":"axl-peft-qwen-text-1",
                            "scope":"explicit exact Qwen text linear map pinned to base inventory; compatible original base required"},
                        "optional_merged_qwen_text":{"flag":"--merged-qwen-text","format":"axl-merged-qwen-text-1",
                            "scope":"checked packed Qwen text inventory; one physical tied embedding, F32 adapted weights, bounded merge tiles; optional local_text_assets pins checked config and tokenizer"}},
                    mixed_storage={"command":"build","commands":["build","probe","score-adapter","export-adapter"],"flag":"--mixed-storage","policy":"axl-mixed-storage-1",
                                   "backend":"torch-cpu","precision":"f32","scope":"explicit proven frozen BF16 packed-base adapter; bounded loss, epoch evaluation, one-update probe and checkpoint-selected test scoring",
                                   "probe_supported":True,"holdout_supported":True,"device_fit_verified":False},
                    base_storage={"axlw-1":{"extension":".axlw","source":"safetensors","default_for":"from_weights",
                                            "settings":["budget_mib","buffer_bytes"]},"axl-model-2":{"extension":".json"}},
                    weights=["pytorch_state_dict","safetensors","safetensors_index"],operators=sorted(OPS),
                      unsupported=["cuda execution","training on quantized weights","GGUF","distributed training"])
    if opt.action=="infer":
        from .bundle import infer
        torch,env = environment()
        return infer(opt.bundle,opt.prompt,opt.inputs,torch,env)
    if opt.action in ("edit", "undo"):
        from .revisions import transaction
        return transaction(opt)
    if opt.action in ("inspect", "history"):
        from .revisions import Store
        with Store(opt.source).access() as (raw, revision, events):
            if opt.action == "history":
                return dict(revision=revision, events=[e["receipt"] for e in events])
            source = raw.decode("utf-8-sig").replace("\r\n","\n").replace("\r","\n")
    else:
        source = opt.source.read_text(encoding="utf-8-sig")
    reader = Reader(source,opt.source)
    program = reader.compile()
    from .runtime import execution_precision, execution_placement, execution_device
    with execution_precision(reader.precision), execution_placement("cpu"):
        result = compiled_command(opt,reader,program,revision)
        if reader.requested_device!="cpu":
            result["execution"] = dict(requested_device=reader.requested_device,device=execution_device(),precision=reader.precision)
        return result


def compiled_command(opt,reader,program,revision=None):
    if getattr(opt, "gradient_mode", None):
        from .targets import read_target
        if read_target(opt.target)[0] != "stdlib-cpu":
            raise Fault("E-USAGE", "--gradient-mode requires stdlib-cpu.")
    if opt.action=="verify" and opt.recipe:
        from .recipe_verify import verify_recipe
        return verify_recipe(opt,reader,program)
    if opt.action=="verify" and opt.case:
        raise Fault("E-USAGE","--case requires recipe verification.")
    if opt.action=="verify" and not opt.inputs:
        raise Fault("E-USAGE","Verification of a function needs --inputs.")
    if opt.action=="predict" and opt.target=="stdlib-cpu":
        from .portable_recipe import predict
        return predict(opt,reader,program)
    if opt.action=="verify" and opt.backends:
        from .backend_verify import verification
        return verification(opt,reader,program)
    if opt.action in ("run","train") and getattr(opt,"target",None)=="stdlib-cpu":
        from .portable import run
        return run(opt,reader,program)
    if opt.action == "experiment":
        from .experiment import experiment
        return experiment(opt,reader,program)
    if opt.action == "benchmark":
        from .framework import benchmark
        return benchmark(reader,opt.case,opt.replay)
    from .authoring import initialized_inputs
    from .runtime import WeightChecks, bind, execute, select, train, execution_device
    for option in ("out", "model_out", "adapter_out", "checkpoint"):
        output = getattr(opt, option, None)
        if output and (output.resolve()==opt.source.resolve() or output.resolve() in reader.dependencies or output.resolve() in reader.assets):
            raise Fault("E-ARTIFACT", "Output would overwrite an imported AXL file.", path=str(output))
    if opt.action=="profile":
        if opt.breakdown:
            if opt.target != "torch-cpu" or opt.repeats is not None or (opt.steps is not None and (opt.steps < 1 or opt.study)):
                raise Fault("E-USAGE", "Use --breakdown on torch-cpu; optional positive --steps applies to a recipe.")
            from .profiling import breakdown
            return breakdown(opt, reader, program)
        if opt.study:
            raise Fault("E-USAGE", "Use --breakdown to profile a study.")
        if opt.target == "stdlib-cpu":
            from .portable_profile import profile
            return profile(opt,reader)
        if opt.steps is not None or opt.repeats is not None:
            raise Fault("E-USAGE", "--steps and --repeats require a stdlib profile.")
        from .profiling import compare
        return compare(opt,reader)
    if opt.action=="import-weights" and opt.plan:
        from .weight_import import import_weights
        return import_weights(opt,reader,program,None,None)
    if opt.action=="tokenize":
        names = reader.text_specs
        case = opt.case or (next(iter(names)) if len(names)==1 else None)
        if case not in names:
            raise Fault("E-TOKENIZER","Select a declared text contract.",expected=list(names))
        spec = names[case]
        if opt.goldens:
            from .assets import verify_goldens
            return verify_goldens(opt.goldens,spec)
        ids = spec.encode(opt.text,opt.special)
        return dict(case=case,ids=ids,utf8_hex=spec.decode_bytes(ids).hex(),contract=spec.contract())
    if opt.action=="shard":
        from .shards import shard_dataset
        return shard_dataset(opt,reader)
    if getattr(opt,"stream_text",False):
        from .training_controls import choose_recipe
        _, selected = choose_recipe(opt.recipe,reader)
        if not selected.corpus:
            raise Fault("E-TEXT-STREAM","Choose a text training recipe.")
    if opt.action=="plan":
        if opt.spec:
            if opt.recipe or opt.stream_text:
                raise Fault("E-USAGE","A model specification already binds its recipe. Use a separate schedule plan for data.")
            if opt.spec not in reader.model_specs:
                raise Fault("E-SPEC","Unknown model specification.",expected=list(reader.model_specs))
            report = dict(reader.model_specs[opt.spec])
            if opt.target:
                from argparse import Namespace
                from .targets import target_plan
                target = target_plan(Namespace(recipe=report["recipe"],target=opt.target),reader)
                report.update(target=target,passed=target["passed"])
            return report
        if opt.target:
            from .targets import target_plan
            report = target_plan(opt,reader)
        else:
            from .training_controls import plan_recipe
            report = plan_recipe(opt,reader)
        from .recipe import inheritance_report
        report.update(inheritance_report(reader, report["recipe"]))
        return report
    if opt.action=="export-adapter":
        from .adapter_export import export_selected
        torch,env = environment()
        return export_selected(opt,reader,program,torch,env)
    if opt.action=="score-adapter":
        from .selected_holdout import score
        torch,env = environment()
        return score(opt,reader,program,torch,env)
    if getattr(opt,"mixed_storage",None) is not None:
        from .targets import read_target
        if (opt.action not in ("build","probe") or read_target(opt.target)[0]!="torch-cpu"
                or reader.precision!="f32" or getattr(opt,"stream_text",False)
                or getattr(opt,"factorized_lora",False)
                or getattr(opt,"bounded_loss_rows",None) is not None
                or getattr(opt,"bounded_eval_examples",None) is not None):
            raise Fault("E-MIXED-STORAGE-GATE","Mixed storage requires a separate CPU f32 build or probe mode.")
    if getattr(opt,"bounded_eval_examples",None) is not None:
        if opt.bounded_eval_examples<=0 or opt.bounded_loss_rows is None:
            raise Fault("E-EVAL-GATE","Positive evaluation examples require --bounded-loss-rows.")
    if getattr(opt,"bounded_loss_rows",None) is not None:
        from .targets import read_target
        if opt.bounded_loss_rows<=0 or not opt.factorized_lora or read_target(opt.target)[0]!="torch-cpu" or opt.stream_text:
            raise Fault("E-LOSS-GATE","Bounded loss requires positive tile rows, --factorized-lora and ordinary torch-cpu training.")
    if getattr(opt,"factorized_lora",False):
        from .targets import read_target
        if read_target(opt.target)[0]!="torch-cpu" or opt.stream_text:
            raise Fault("E-FACTOR-GATE","Factorized LoRA requires unsharded, non-streaming torch-cpu training.")
    if opt.action=="probe":
        from .targets import read_target,target_plan
        if read_target(opt.target)[0]=="stdlib-cpu":
            plan=target_plan(opt,reader)
            if not plan["passed"]:
                return plan
            from .portable_recipe import build
            return build(opt,reader,program)
        from .probe import run
        return run(opt,reader,program)
    if opt.action=="build" and getattr(opt,"target",None):
        from .targets import target_plan
        plan = target_plan(opt,reader)
        if not plan["passed"]:
            return plan
        if plan["backend"]=="stdlib-cpu":
            from .portable_recipe import build
            return build(opt,reader,program)
    if opt.action=="preview":
        if opt.stream_text:
            from .text_stream import preview
            return preview(opt,reader)
        name = opt.recipe or (next(iter(reader.recipes)) if len(reader.recipes)==1 else None)
        if opt.batch is not None or (name in reader.recipes and reader.recipes[name].dataset):
            from .rows import preview
        else:
            from .corpus import preview
        return preview(opt,reader)
    if opt.action == "upgrade-model":
        from .dataset import upgrade_model
        return upgrade_model(opt, reader)
    if opt.action == "test":
        if opt.target == "stdlib-cpu":
            if opt.row is not None:
                raise Fault("E-CAPABILITY","Tool-table generation requires torch-cpu.")
            from .portable_testing import run_cases
            return run_cases(reader, program, opt.case, opt.model)
        from .testing import run_cases
        return run_cases(reader, program, opt.case, opt.model, opt.row)
    if opt.action=="check":
        if bool(opt.entry) != bool(opt.inputs):
            raise Fault("E-USAGE","Use --entry and --inputs together for shape checking.","cli")
        if opt.entry:
            if opt.entry not in program:
                raise Fault("E-ENTRY",f"Unknown entry point {opt.entry}.","bind")
            fn = program[opt.entry]
            bind(fn,initialized_inputs(reader,fn,json.loads(opt.inputs.read_text(encoding="utf-8-sig"))))
        if opt.brief:
            return dict(status="checked",execution=dict(requested_device=reader.requested_device,device=execution_device(),precision=reader.precision),functions=len(program),models=list(reader.models),recipes=list(reader.recipes),
                        workflows=list(reader.workflows),tests=len(reader.tests))
        return {"status":"checked","entries":list(program),"tests":list(reader.tests),"generations":list(reader.generations),
                **({"studies":reader.studies} if reader.studies else {}),"benchmarks":list(reader.benchmarks),"deployments":reader.deployments,"stacks":{
                    f"{owner}.{prefix}":{k:t.name for k,t in reader.models[owner].fields if k in fields}
                    for (owner,prefix),fields in reader.stacks.items()},
                "text_specs":list(reader.text_specs),"evaluations":list(reader.evaluations),"weight_imports":list(reader.weight_imports),
                "comparisons":list(reader.comparisons),"corpora":list(reader.corpora),"conversations":list(reader.conversations),"adapters":list(reader.adapters),
                "merges":list(reader.merges),"suites":list(reader.suites),"behaviors":list(reader.behaviors),
                "workflows":list(reader.workflows),
                "imports":[str(p) for p in reader.dependencies],
                "ir":{k:[dict(op=i.op, operands=i.operands, type=str(i.result)) for i in f.code]
                      for k,f in program.items()}}
    if opt.action == "inspect":
        if opt.receipt:
            from .dataset import load
            run = load(opt.receipt,"axl-run-1")
            return dict(run,source_matches_run=reader.source_digest()==run["source_digest"])
        from .inspection import inspect
        return dict(revision=revision, **inspect(opt, reader, program))
    if opt.action not in ("study","build","generate","evaluate","compare","import-weights","export-weights","merge","workflow") and opt.entry not in program:
        raise Fault("E-ENTRY", f"Unknown entry point {opt.entry}.","bind",expected=list(program))
    if opt.action in ("train","fit"):
        from .recipe import selection
        from copy import copy
        opt = copy(opt)
        opt.trainable = selection(program[opt.entry],opt.trainable,getattr(opt,"exclude",()),allow_inputs=opt.action=="train")["trainable"]
    torch,env = environment()
    if opt.action=="export-weights":
        from .safeweights import export_weights
        return export_weights(opt,reader,torch,env)
    if opt.action=="import-weights":
        from .weight_import import import_weights
        return import_weights(opt,reader,program,torch,env)
    if opt.action=="merge":
        from .merge import run_merge
        return run_merge(opt,reader,torch,env)
    if opt.action=="workflow":
        from .workflow import run_workflow
        return run_workflow(opt,reader,torch,env)
    if opt.action=="evaluate":
        from .generation import evaluate
        return evaluate(opt,reader,program,torch,env)
    if opt.action=="compare":
        from .comparison import run_comparison
        return run_comparison(opt,reader,program,torch,env)
    if opt.action == "generate":
        from .generation import generate
        return generate(opt,reader,program,torch,env)
    if opt.action == "decode":
        from .decode import decode_ids
        return decode_ids(opt,reader,program,torch,env)
    if opt.action == "verify":
        from .verification import verify
        return verify(opt, reader, program, torch, env)
    if opt.action == "study":
        from .checkpoint_study import run_study
        return run_study(opt,reader,program,torch,env)
    if opt.action == "build":
        from .recipe import build
        return build(opt, reader, program, torch, env)
    if opt.action in ("fit", "predict"):
        from .dataset import fit, predict
        driver = fit if opt.action == "fit" else predict
        return driver(opt, reader, program, torch, env)
    inputs = json.loads(opt.inputs.read_text(encoding="utf-8-sig"))
    fn = program[opt.entry]
    inputs = initialized_inputs(reader,fn,inputs)
    args,leaves = bind(fn,inputs,torch)
    if opt.action=="run":
        scores = []
        with torch.no_grad():
            value = execute(program,fn,args,torch,reader,scores=scores)
        result = dict(entry=fn.name,result=value.tolist(),environment=env)
        if scores:
            result["scores"] = scores
        return result
    if opt.steps<1 or not math.isfinite(opt.lr) or opt.lr<=0:
        raise Fault("E-USAGE","Steps and finite learning rate must be positive.","train")
    select(opt.trainable,leaves)
    select(opt.observe_grad,leaves)
    if opt.checkpoint and opt.checkpoint.resolve() in {opt.source.resolve(),opt.inputs.resolve()}:
        raise Fault("E-CHECKPOINT","Choose a checkpoint path distinct from source and inputs.","train")
    signature = dict(format="axl-sgd-1",source=reader.source_digest(),inputs=digest(inputs),entry=fn.name,
                     trainable=sorted(opt.trainable),lr=opt.lr,environment=env)
    if opt.model_out:
        from .dataset import model_roots
        roots = model_roots(fn)
        if not roots or any(n.split(".")[0] not in roots for n in opt.trainable):
            raise Fault("E-MODEL", "Inference model export requires trainable leaves in model records.", "train")
        if any(p and p.resolve() == opt.model_out.resolve() for p in (opt.source, opt.inputs, opt.resume, opt.checkpoint)):
            raise Fault("E-ARTIFACT", "Choose a separate path for the inference model.", "train")
    start = restore(opt.resume,signature,leaves,torch) if opt.resume else 0
    weight_checks = WeightChecks(leaf for name,leaf in leaves.items() if "." in name)
    history = train(program,fn,args,leaves,opt.trainable,opt.observe_grad,opt.steps,opt.lr,start,torch,reader,
                    weight_checks=weight_checks)
    if opt.checkpoint:
        parameters = {k:dict(shape=list(leaves[k].shape),data=leaves[k].detach().reshape(-1).tolist())
                      for k in opt.trainable}
        checkpoint_write(opt.checkpoint,dict(signature=signature,step=start+opt.steps,parameters=parameters))
    if opt.model_out:
        from .dataset import export_model
        export_model(opt.model_out, reader, fn, dict(zip(fn.params, args)), env, start+opt.steps)
    return dict(entry=fn.name,environment=env,steps=history,
                values={k:v.detach().tolist() for k,v in leaves.items()})


def environment():
    from .runtime import load_torch,precision,execution_device
    torch = load_torch()
    torch.set_num_threads(1)
    return torch,dict(torch=str(torch.__version__),python=platform.python_version(),device=execution_device(),dtype=precision.get())


def main(argv=None):
    try:
        opt = options(argv)
        result = command(opt)
        if opt.action == "doctor" and opt.text:
            torch_info = f" | PyTorch {result['torch']}" if "torch" in result else ""
            device_info = result["device"] if result["device"] is not None else "no selected device"
            print(f"{result['backend']} on {device_info} | Python {result['python']}{torch_info}")
            if result.get("scope")=="hardware-preflight":
                print(f"CUDA hardware preflight: {result['status']}. AXL CUDA training is not supported.")
            for name,probe in result["probes"].items():
                label = "passed hardware smoke" if result.get("scope")=="hardware-preflight" else "passed optimizer update"
                print(f"{name}: " + (label if probe["passed"] else str(probe)))
            if "error" in result:
                print(result["error"],result["remedy"])
        elif opt.action=="verify" and opt.backends and opt.text:
            print(f"{opt.recipe or opt.entry} passed across {' and '.join(opt.backends)} including fresh-process resume.")
        elif opt.action == "verify" and opt.text:
            from .verification import render
            print(render(result))
        elif opt.action == "generate" and opt.text:
            from .generation import render
            print(render(result))
        elif opt.action == "preview" and opt.text and "batch" in result:
            for row in result["rows"]:
                print(row["id"], json.dumps(row["inputs"],ensure_ascii=True))
        elif opt.action == "preview" and opt.text:
            from .corpus import render
            print(render(result))
        elif opt.action in ("workflow","inspect") and opt.text and "run_id" in result:
            from .workflow import render_run
            print(render_run(result))
        elif opt.action == "inspect" and opt.text:
            from .inspection import render
            print(render(result))
        elif opt.action == "test" and opt.text:
            from .testing import render
            print(render(result))
        elif opt.action == "compare" and opt.text:
            from .comparison import render
            print(render(result))
        elif opt.action in ("edit", "undo") and opt.text:
            from .revisions import render
            print(render(result))
        else:
            print(json.dumps(result,allow_nan=False))
        return 1 if opt.action in ("test","evaluate","workflow","benchmark","doctor","plan","probe","build","generate","study","verify-weight-files") and not result.get("passed",True) else 0
    except Fault as exc:
        data = exc.data
    except (OSError,ValueError,OverflowError,RuntimeError,RecursionError) as exc:
        data = Fault("E-RUNTIME",str(exc),"host").data
    data.setdefault("rule","AXL-CPU-f64/1")
    data.setdefault("location",None)
    print(json.dumps(data),file=sys.stderr)
    return 1
