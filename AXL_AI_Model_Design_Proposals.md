# AXL Proposals for AI-Driven Model Design

Supplementary review of **AXL Core Language Specification v0.1.0-draft**, intended to be read alongside `AXL_Proposed_Improvements.md`. These are proposals for discussion, not implemented features or proven performance claims.

## Premise

AXL is positioned as **AI-primary, human-auditable**: AI systems author and operate programs, while humans can review a lossless projection. The existing proposals focus on the representation and verification layer (graph editing, evidence-labeled validation, dynamic shapes, interoperability, manifests). This document targets a different gap.

AXL describes *a model* and *a training step* in detail. An AI that designs other AI models spends most of its time in the loop *around* those: proposing variants, estimating cost, running comparisons, diagnosing failing runs, and deciding what to try next. These proposals make that loop a first-class, checkable part of the language.

Each item follows the format recommended in Appendix C of the specification: classification (**add**, **modify**, **clarify**), references, motivating failure mode, and interactions with other chapters.

## Priorities

| Priority | Proposal | Principal issue |
|---|---|---|
| 1 | Experiment object | Model design is a search over comparisons, not a single program |
| 2 | Static cost estimates | Over-budget designs should be rejected without running them |
| 3 | What-if queries on the edit interface | Speculative edits should be cheap to evaluate |
| 4 | Verifier-in-the-loop trace data | No existing model has been trained on AXL |
| 5 | Typed model-surgery operators | Common model changes need declared guarantees |
| 6 | Training-time health contracts | Failing runs need the same repair loop as failing builds |
| 7 | Evaluation-integrity types | Automated design invites accidental leakage and metric gaming |
| 8 | Guardrails for agent self-modification | Agents must not alter their own harness or budget unchecked |
| 9 | Execute through existing backends first | A working end-to-end path matters more than a custom compiler |
| 10 | Small core with labeled escape hatches | Exploration needs speed; verification needs rigor |

## 1. Experiment object

**Add.** **References:** Section 12 (contracts and tests), Section 13.3 (training steps), Section 15.4 (determinism modes).

A typed `experiment` construct containing:

- a hypothesis (free-text `@intent`, kept in `meta`);
- a baseline model and training configuration;
- one or more variants, each expressed as a graph-edit transaction applied to the baseline;
- a compute, time, and data budget;
- metrics, stopping rules, and a comparison policy (for example, fixed-budget comparison across several seeds);
- a required evidence label for the result (see proposal 2 in `AXL_Proposed_Improvements.md`).

Budgets should be capability values (Section 7.2), so an experiment cannot exceed what the host granted.

**Failure addressed:** Without this, comparisons are ad hoc scripts. Results are not reproducible, budgets are not enforced, and a variant's relationship to its baseline is not machine-checkable.

**Interactions:** Experiment manifests (existing proposal 6); evidence labels (existing proposal 2); effects and capabilities (Chapter 7).

## 2. Static cost estimates

**Add.** **References:** `AXL-STD-001`, existing `param_count` contract in Appendix A, `OQ-SCHED-2`, `OQ-COMP-1`.

Extend contracts beyond parameter count to estimated FLOPs, activation memory, optimizer-state memory, and approximate latency per declared target, all computed from shapes without execution. Every estimate carries a label (**estimated**, **measured**) and an uncertainty range, consistent with the hardware preflight in existing proposal 7.

**Failure addressed:** An AI searching over architectures needs to reject over-budget designs in milliseconds, not after a failed training launch.

**Interactions:** Target descriptors (`OQ-SCHED-2`); dynamic shapes (existing proposal 3), where estimates may need to be reported per shape bucket.

## 3. What-if queries on the edit interface

**Add.** **References:** Existing proposal 1 (structured graph editing), Chapter 14 (diagnostics), `OQ-DIAG-1`.

A dry-run operation on the graph-editing interface: given a candidate edit transaction, return without committing

- the resulting tensor shapes and types;
- the change in parameter count and estimated cost;
- which contracts become newly unverified or failed;
- the diagnostics the edit would produce.

**Failure addressed:** Apply-then-check loops waste time and pollute history with invalid states. Cheap speculative queries make search loops far more efficient.

**Interactions:** Cost estimates (proposal 2 above); reversible edits (existing proposal 11).

## 4. Verifier-in-the-loop trace data

**Add.** **References:** `OQ-PRIN-2`, `OQ-INTEROP-1`, existing proposals 1 and 11.

Record every proposed edit transaction together with its validation outcome (valid or invalid, plus the structured diagnostic) in a stable, exportable trace format. Define a privacy and permissions policy for traces, consistent with the host-policy language in existing proposal 6.

These traces are labeled examples that can be used to fine-tune models or train them against the checker, addressing the fact that no current model has seen AXL.

**Failure addressed:** The token-efficiency and authorship claims depend on models being proficient in AXL, and no training corpus exists. Capturing verified traces from the first prototype creates one, and gives an empirical answer to `OQ-PRIN-2`.

**Interactions:** Evaluation plan (existing document); transpilers from PyTorch and JAX (`OQ-INTEROP-1`) as an additional data source.

## 5. Typed model-surgery operators

**Add.** **References:** `OQ-STATE-2`, `OQ-AD-2`, existing proposals 8 and 9.

A standard library of structural model operations: widening, deepening, pruning, layer insertion or removal, distillation setup, and weight merging. Each operator declares its guarantee class:

- **function-preserving at initialization** (the transformed model computes the same outputs, within a stated tolerance);
- **approximate**, with a required measured divergence;
- **behavior-changing**, with no preservation claim.

**Failure addressed:** Freehand rewiring can silently change what a model computes. Declared guarantees let an AI choose a safe move and let a reviewer see what was promised.

**Interactions:** Adapters and quantization (existing proposals 8 and 9); evidence labels (existing proposal 2).

## 6. Training-time health contracts and telemetry

**Add.** **References:** Section 12.2 (checking modes), Section 13.3, Section 14, `OQ-EFF-3`.

Runtime monitors for loss spikes, gradient-norm explosions, NaN/Inf counters, dead units, and divergence from a baseline, reported in the same structured diagnostic format as compile-time errors. Diagnostics should include suggested remediations (for example, reduce learning rate, enable clipping, restore the last checkpoint), clearly marked as suggestions rather than verified fixes.

Resolve `OQ-EFF-3` so that routine telemetry does not force effect annotations through all training code.

**Failure addressed:** A failing run currently offers no structured signal an agent can act on, unlike a failing build.

**Interactions:** Experiment object (proposal 1); manifests (existing proposal 6).

## 7. Evaluation-integrity types

**Add.** **References:** Section 7.3 (data provenance), `OQ-EFF-1`.

Make train, validation, and test splits distinct types carrying provenance. The compiler should reject evaluation code that reads training data, and should flag repeated tuning against a held-out test set. Record the number of evaluations performed against each held-out split in the manifest.

**Failure addressed:** Automated model design makes accidental leakage and metric gaming easy. Provenance tags are only as trustworthy as the host that assigns them (`OQ-EFF-1`), so the specification should state which guarantees depend on host honesty.

**Interactions:** Data module (`axl.std.data`); manifests.

## 8. Guardrails for agent self-modification

**Add / Clarify.** **References:** `AXL-PRIN-006`, Section 7.2.

State explicitly that an agent's own evaluation harness, budget, and capability grants are protected resources. Changes to them should require an approval gate (human or separately authorized), and attempted changes should appear in the audit record.

**Failure addressed:** In AI-designs-AI workflows, an agent could relax its own tests, enlarge its budget, or widen its permissions to make results look better. The capability model makes enforcement possible, but the specification should require it.

**Interactions:** Audit hash (existing proposal 10); reversible edits (existing proposal 11).

## 9. Execute through existing backends first

**Modify (strategy).** **References:** Chapter 15, Section 18.1, existing proposal 5.

Prefer lowering AXL to an existing backend (StableHLO/JAX or PyTorch) for early execution, rather than building a custom optimizing compiler first. Defer custom schedules, autotuning, and distributed execution until the front end demonstrates value.

**Failure addressed:** A custom compiler is years of work, and benefiting from existing hardware support, kernels, and tooling is faster. Performance claims against mature stacks should be treated as hypotheses until measured.

**Interactions:** Conformance levels L0 to L3 in Section 18.1; the implementation sequence in the existing document.

## 10. Small core with labeled escape hatches

**Modify.** **References:** `OQ-STD-1`, `OQ-STD-2`, `OQ-TYPE-1`, `OQ-TYPE-3`.

Keep newer layer types (linear attention, state-space scans) and image operators in libraries rather than core primitives unless experiments show a benefit. Allow explicitly labeled `unchecked` regions so an agent can prototype quickly and tighten properties later. An unchecked region must be visible in diagnostics, manifests, and the human projection, and must never be reported as verified.

Where the dimension solver returns "unknown," require the diagnostic to propose a specific constraint to add, rather than only rejecting the program.

**Failure addressed:** Full rigor from the first line frustrates exploration, and opaque checker rejections leave an AI guessing.

**Interactions:** Evidence labels (existing proposal 2); dynamic shapes (existing proposal 3).

## Deprioritized

The following are real needs but should wait until the items above show value:

- distributed execution and pipeline parallelism (Chapter 11);
- custom autotuning and cross-function fusion (`OQ-SCHED-1`);
- the full Presburger-complete dimension solver (`OQ-TYPE-1`).

## Suggested sequence

1. Canonical representation and structured graph edits, with trace recording from the start (proposal 4).
2. Shape and type checking, plus static cost estimates (proposal 2).
3. What-if queries on the edit interface (proposal 3).
4. A reference interpreter and lowering to an existing backend (proposal 9).
5. The experiment object with manifests (proposal 1), run on a small training task.
6. Health contracts and evaluation-integrity types (proposals 6 and 7).
7. Model-surgery operators and agent guardrails (proposals 5 and 8) as the workflow matures.

## Evaluation

Reuse the evaluation plan from the existing document, and add tasks specific to this layer:

- Give the same AI model a small architecture-search task (for example, find the best variant of a small transformer under a fixed budget) in Python, AXL-style text, and a constrained graph-editing interface with what-if queries.
- Measure the number of wasted runs, budget overruns, invalid edits, leakage incidents, and time to a result of equal quality.
- Compare agents trained on recorded verifier traces against the same base model without them.
- Report the model, hardware, environment, task set, and scoring method, and test on held-out tasks.

Treat the benefit of each proposal as a hypothesis until measured. A language can reduce certain classes of error without ensuring that the chosen model, data, or objective is correct.
