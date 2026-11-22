# AXL Proposed Improvements

Review of **AXL Core Language Specification v0.1.0-draft**. These are proposed changes for discussion, not implemented features or proven performance claims. The primary goal is to enable AI systems to construct, train, optimize, and deploy AI models through an efficient, machine-checkable language. Human review should remain possible without requiring humans to write the internal representation.

## Priorities

| Priority | Improvement | Principal issue |
|---|---|---|
| 1 | Structured graph editing | Token efficiency and usability by AI are unproven |
| 2 | Evidence-based numerical validation | Testing a single input cannot prove an optimization correct |
| 3 | Dynamic shapes and variable-length data | Real workloads frequently have changing dimensions |
| 4 | Interoperability | Existing models and tools are essential to adoption |
| 5 | Experiment manifests and reproducibility | Code alone cannot reproduce a training run |
| 6 | Hardware and memory planning | Valid models may not fit or run on the available device |
| 7 | Specification consistency | Compiler requirements must be precise and testable |
| 8 | Adapters and quantization | Common training and deployment patterns need clear semantics |

## 1. Structured graph editing

**References:** `OQ-PRIN-2`, `OQ-REPR-1`, `OQ-REPR-2`, `OQ-LEX-1`, `AXL-LEX-002`.

**Add:** A versioned graph-editing interface for inspecting, adding, connecting, replacing, and removing operations in the canonical representation. Validate each edit against available types, tensor shapes, effects, and other constraints, and return structured diagnostics. Support atomic multi-edit transactions for changes that are only valid when applied together.

**Modify:** Make dedicated model-vocabulary tokens an experimentally evaluated option rather than assuming every library primitive needs one. Stable named references may be offered in the editing interface while retaining de Bruijn indices internally for canonicalization.

**Failure addressed:** AI models may struggle with unfamiliar tokens, indices, and large program rewrites. Structured edits can prevent invalid changes and localize errors. Benchmark graph editing, token streams, and readable projections with the same models and tasks before claiming an efficiency advantage.

## 2. Evidence-based optimization and validation

**References:** `OQ-SCHED-3`, `OQ-CON-1`, `OQ-CON-2`, `AXL-SCHED-031`.

**Modify:** Replace the single-validation-input minimum with a configurable policy that covers relevant shapes, edge cases, randomized inputs, gradients, and, when useful, short end-to-end training checks. Record the test inputs or generators, coverage, tolerance, and observed errors.

**Add:** Report evidence as **proven**, **tested**, **unchecked**, or **failed**. A tested result must identify its test scope and must not imply correctness for all inputs. Provide elementwise, relative-error, ranking, and distribution-level comparisons where appropriate.

**Failure addressed:** An optimization can pass one example while failing on other shapes or numerical edge cases. Formal proof and empirical testing provide different kinds of evidence.

## 3. Two numerical reference modes

**References:** `AXL-COMP-020`, `AXL-CON-021`, `OQ-CON-1`.

**Modify:** Define both a **declared-precision reference**, which follows the program's specified data types and rounding semantics, and a **high-precision reference**, which estimates mathematical accuracy with higher precision where possible. Each tolerance contract must identify its reference.

**Clarify:** Specify behavior for rounding, overflow, NaNs, infinities, and nondeterministic reductions. A correctly implemented lower-precision operation can differ from the high-precision calculation.

**Failure addressed:** A single f64 reference can blur the distinction between preserving the declared computation and approximating ideal arithmetic.

## 4. Dynamic shapes and variable-length data

**References:** `OQ-FN-1`, `OQ-FN-2`, `OQ-COMP-1`, `AXL-FN-020`, `AXL-CON-011`.

**Add:** First-class support for dynamic dimensions, ragged sequences, bounded loops with early exit, shape buckets, and runtime checks when a static proof is unavailable. Define the behavior of padding, masks, and shape changes, and report specialization and compilation costs.

**Clarify:** Distinguish statically established shape properties from checks deferred to runtime; reject a program only when a required property cannot be established or safely checked under the selected policy.

**Failure addressed:** Prompt lengths, image dimensions, audio durations, batch contents, and generation lengths can vary. Dynamic support trades some compilation simplicity and optimization opportunity for broader applicability.

## 5. Interoperability

**References:** `OQ-INTEROP-1`, `OQ-INTEROP-2`, `AXL-INTEROP-020`, `AXL-INTEROP-040`.

**Modify:** Require a Python bridge for a practical execution implementation while retaining a representation-only conformance level. Start with tensor exchange, calling AXL from Python, explicit weight mapping, parity testing, and limited approved external operations.

**Add:** Separate compatibility reports for (1) reading weights, (2) representing the model and matching outputs, and (3) executing the exported architecture in a named target runtime. When training is supported, compare gradients and parameter updates too. State unsupported operations and architecture features explicitly.

**Failure addressed:** A new language cannot assume existing models or tooling will be rewritten. Exporting GGUF weights alone does not ensure the receiving runtime supports the architecture.

## 6. Experiment manifests and reproducibility

**References:** `OQ-PAR-2`, `OQ-COMP-2`, `AXL-STATE-021`, `AXL-COMP-030`, Section 15.4.

**Add:** Generate a manifest for each training run recording model and parameter identifiers, dataset hashes and preprocessing, optimizer and training settings, random state, dataset position, checkpoints, artifacts, compiler and runtime versions, backend, hardware, driver, precision, determinism settings, changes, and warnings. Handle sensitive data and permissions according to host policy.

**Clarify:** Define **traceable** runs (inputs and settings recorded), **repeatable** runs (comparable results under supported conditions), and **bit-exact** runs (identical results under explicitly defined conditions). Make the difference between `strict` and `reproducible` modes testable. Describe what constitutes the same target and which external components are included.

**Failure addressed:** Seeds and program hashes alone do not capture data ordering, preprocessing, software, drivers, or distributed state. For subject training, the manifest should identify the dataset, base model, configuration, and checkpoint that produced an output.

## 7. Hardware capability and memory planning

**References:** `OQ-SCHED-2`, `OQ-COMP-1`, `OQ-PAR-2`, `AXL-SCHED-021`.

**Add:** A machine-readable target capability descriptor and preflight report for supported kernels, precision formats, device resources, current occupancy where observable, estimated peak memory, offload, and known limitations. Distinguish estimated from measured values and untested plans from validated plans. Report uncertainty.

**Strengthen:** Require an estimate where the implementation can calculate one and explain when it cannot. Suggest feasible alternatives such as smaller batches, activation recomputation, supported lower precision, system-memory offload, or adapters, with performance tradeoffs.

**Failure addressed:** A correct model may exceed VRAM or rely on unsupported hardware operations. An AMD target still requires a functioning compatible backend; offloading can reduce VRAM use at a speed and RAM cost.

## 8. First-class adapters and LoRA

**References:** `OQ-STATE-2`, `OQ-AD-2`.

**Add:** A standard adapter representation covering base model identity, target layers, rank, precision, trainable parameters, frozen parameters, serialization, composition, and merge behavior. Validate layer existence, shape compatibility, and which parameters receive updates.

**Failure addressed:** Fine-tuning workflows can accidentally train the wrong weights or save an incomplete artifact. First-class semantics improve inspection, but do not guarantee efficient execution on a given GPU.

## 9. Quantization semantics

**References:** `OQ-AD-2`, `OQ-INTEROP-2`.

**Add:** Explicit representation of scales, zero points, grouping or granularity, supported operations, conversion rules, target runtime compatibility, and evaluation before and after quantization. Standardize a clearly labeled straight-through estimator or other supported approximation for quantization-aware training.

**Failure addressed:** Quantized weights are not meaningful without their interpretation and compatible kernels. Smaller output files do not automatically imply acceptable model quality or runtime support.

## 10. Separate execution and audit hashes

**References:** `AXL-REPR-003`, `AXL-MOD-001`, `AXL-MOD-005`.

**Add:** Keep an execution hash for computation-affecting content and a separate audit hash for review-relevant metadata, such as names, intent annotations, and review notes. Specify canonicalization and which fields each includes. Record both in experiment manifests.

**Failure addressed:** Excluding names and comments supports efficient caching, but a changed purpose or review record should remain visible even when the computation is unchanged.

## 11. Reversible and explainable AI edits

**Add:** Record structured program changes, affected components, dependency invalidation, the AI's stated reason, and subsequent verification results. Support version comparison and reverting individual changes or atomic edit transactions.

**Failure addressed:** Automated edits can be hard to audit or undo. An AI's explanation is a claim about intent, not evidence that the change is correct; the system should present verification separately.

## 12. Resolve specification inconsistencies

- **Numeric literals — modify `AXL-TYPE-022` and `AXL-LEX-011`:** Define predictable rounding for ordinary decimal literals and provide explicit exact literals or a strict mode. Common decimal values often cannot be represented exactly in binary floating point.
- **Custom gradients — clarify `AXL-AD-005`:** Resolve the conflict between requiring a gradient test and issuing only a warning when it is absent. A project policy could select warning or release-blocking enforcement.
- **Randomness — clarify key semantics:** Define key splitting, reuse detection, and the scope of reproducibility across implementations and targets.
- **Conformance — extend Section 18:** Make requirements testable and turn specification examples into executable conformance tests. Resolve grammar and typing inconsistencies revealed by those tests.

## Suggested implementation sequence

1. Canonical representation and atomic structured graph edits.
2. Basic tensor operations, dimensions, types, and machine-readable diagnostics.
3. A small reference interpreter with clearly defined numerical semantics.
4. Automatic differentiation for a limited set of operations.
5. Python interoperability and parity testing against an existing framework.
6. A small training example with a recorded experiment manifest.
7. Hardware optimization, adapters, quantization, and then distributed execution as the foundation matures.

## Evaluation plan

Give the same AI model equivalent small model-building and repair tasks in Python, AXL-style text, and constrained graph-editing interfaces. Introduce known shape, dtype, permission, and semantic errors. Measure task success, invalid changes, incorrect repairs, number of iterations, tokens and tool calls, wall-clock time, and human review effort. Test on held-out tasks and report the model, hardware, environment, task set, and scoring method.

Treat compactness, reliability, speed, and improved AI authorship as hypotheses until measured. A language can reduce certain classes of error without guaranteeing that the chosen model, data, or objective is correct.
