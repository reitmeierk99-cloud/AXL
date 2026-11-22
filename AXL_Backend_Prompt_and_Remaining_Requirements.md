# AXL implementation prompt and remaining language requirements

**Target:** A developer or AI agent can author a model and its loss in an `.axl` file, train it, evaluate it, and reproduce the saved result on another run. A Windows user can run the workflow from a documented entry point.

**Starting point.** AXL 0.2 is a proposed specification. Its Appendix A Python bootstrap executes a small f64 arithmetic subset. The Windows demo also runs scalar arithmetic. The backend prompt below is the next implementation assignment. All later milestones assume that its acceptance tests have passed.

[AXL 0.2 specification](https://chatgpt.com/library?file_id=libfile_fde3_f-131ff24a4e788191bb97a4cedc3a3e5a_fc9e69403fc08191a64392a3849faa7e&account_id=personal)

## 1. Copy-ready backend implementation prompt

Attach the specification and give the implementing agent a writable project workspace. The current prediction demo is optional. The two numeric fixtures are in the specification and reproduced below.

```text
Build the first working AXL-to-PyTorch backend in this workspace. Use the attached AXL_Language_Specification_v0.2.md as the source of truth, especially §§3.4, 5–9, 12.1, and 13.3. Deliver runnable code, fixtures, and test results. Inspect the repository first and extend compatible existing code. If it is empty, create a small, installable project.

Implement a CPU-only f64 training subset. Parse real .axl source into a typed intermediate representation, validate it, and execute it through eager PyTorch and autograd. Support functions, immutable let bindings, named dimensions, rank-0/1/2 tensors, scalars, explicit scalar extraction, addition, multiplication, matrix multiplication, a total sum, mean squared error, and one SGD update. Support the Linear model declaration in §8.5. Keep tensor operations in a typed registry. Both examples must use the same general execution path. Editing an expression in a .axl file must change the result.

Provide check, run, and train commands, JSON diagnostics, and a Windows PowerShell entry point. Accept local fixtures. Let the caller select the AXL loss entry point, trainable parameters, learning rate, and step count. Pin and document the tested Python/PyTorch environment; give a setup path for Windows users whose python command is unavailable. Run the tests on CPU without downloading model weights.

Prove both specification fixtures. In §12.1, check output [4,10], gradients dx=[4,5] and dw=[1,2], loss 14, and loss 12.75 after updating only w at learning rate 0.25. In §8.5, check loss 2.5, updated w=[[0.75],[1.5]], and loss 1.40625. Add tests for changed source, invalid shapes, and frozen weights. Save and reload a checkpoint in a fresh process and compare the next update with uninterrupted execution.

Return exact reproduction commands, observed results, and a feature matrix. Mark unsupported features explicitly. Defer Qwen downloads, LoRA, GPU kernels, GGUF, and distributed training. Claim only the subset you actually ran.
```

### Backend handoff checklist

The handoff should include installable source, one documented Windows entry point, supported syntax/operator versions, two editable AXL examples with inputs, a saved checkpoint from a test run, and the commands that produced and verified it. A machine-readable report should identify the Python/PyTorch versions, device, dtype, and actual test outcomes. Record dependency or environment failures distinctly from failed numerical checks.

| Independent acceptance oracle | Forward | Backward | After one update |
|---|---|---|---|
| §12.1 vector function; x=[1,2], w=[3,4]; sum loss | y=[4,10]; loss=14 | dx=[4,5]; dw=[1,2] | w=[2.75,3.5]; x unchanged; loss=12.75 |
| §8.5 linear model; X is the 2×2 identity, w=[[1],[2]], target=[[0],[0]]; mean squared error | y=[[1],[2]]; loss=2.5 | dw=[[1],[2]] | w=[[0.75],[1.5]]; loss=1.40625 |

Both use f64 and plain SGD with learning rate 0.25. The constants make the expected results independently checkable. A second test should use new parameter values, batch sizes, and a changed source expression to detect fixture-specific implementations. PyTorch autodiff provides a practical backend; full L1 conformance still requires the broader language and reference obligations in §13.1.

## 2. When AXL is functional enough to code in

| Release boundary | What a user or agent can do | Evidence required |
|---|---|---|
| Backend prototype | Write a small AXL computation and train a linear model on local numeric inputs. | The prompt's exact forward, derivative, update, diagnostic, and resume tests pass. |
| **Minimum model-authoring release** | Write a new multi-layer model and loss in AXL, train and validate on a new local dataset, and reload the result with the released tools. | An independent author completes the task using the published AXL documentation and operators. Adding a supported layer or changing the loss requires only edits to AXL source and run inputs. |
| **Pretrained-model adaptation release** | Load a named model revision such as Qwen3.5-4B and tune selected parameters or adapters. | Base parity, exact trainable-target preview, evidence of changed/frozen weights, and fresh-process adapter reload pass on a declared device. |
| AI-driven architecture design release | An agent inspects and edits part of an architecture, compares variants, and shows a human why it selected one. | Reversible edits, checked region boundaries, behavioral evaluation, budget accounting, and reproducible comparison records pass. |

The **minimum model-authoring release** answers the immediate language question. The Qwen and architecture-design releases address different jobs. A successful Qwen fine-tune alone does not demonstrate that another model can author a new architecture in AXL.

## 3. Remaining requirements after the backend passes

Implement the following in dependency order. Several rows extend prototype facilities that initially work only for f64 CPU fixtures.

| Order | Requirement | Implementation and acceptance |
|---|---|---|
| 1 | **Publish the supported language subset** | Version the grammar, model and parameter declarations, dtype and dimension rules, operator names, imports, CLI/run schema and error codes. Publish one valid and one invalid example per core feature. A fresh author can discover which operations work and receives a source-located diagnostic for an unsupported operation. |
| 2 | **Make models composable** | Allow multiple functions and reusable model blocks, stable qualified parameter paths, independent instances and explicit sharing. Support parameter initializers with reproducible seeds. Build two layers with different weights, then a tied-weight variant; confirm identity and accumulated gradients in both. |
| 3 | **Complete the first useful operator set** | Add affine layers with bias, reshape/transpose, supported broadcasting with backward reduction, a nonlinear activation and an appropriate classification loss. Document forward, backward, dtype, shape and exceptional cases per operation. Compare outputs and gradients with independently computed fixtures; include a nontrivial batch and a zero/invalid-dimension case. |
| 4 | **Add datasets and explicit objectives** | Read a versioned local dataset, bind fields to typed inputs and labels, specify splits, batch and shuffle policy, and define loss and metrics in AXL or versioned library operations. Test input rejection, split isolation and repeatable batching. Show that changing the AXL loss changes a computed gradient. |
| 5 | **Complete training and evaluation** | Support multiple epochs, separate training and evaluation modes, deterministic initialization, optimizer state, metric reporting and evaluation on held-out data. Build on the prototype checkpoint to preserve configuration, weights, optimizer state, step, RNG and data cursor at a documented resume boundary. Interrupt mid-epoch and compare the resumed next batch and update against uninterrupted training. |
| 6 | **Ship a usable authoring and runtime package** | Package the CLI, backend and compatible dependencies for the supported Windows configuration. Document installation, dependency acquisition, local execution, one complete project, and JSON diagnostics. On a clean Windows environment, run from a path containing spaces, edit a layer, fix a shape error using the diagnostic, retrain, and reload for prediction. |
| 7 | **Establish independent correctness checks** | Maintain a versioned test corpus with hand-calculated outputs, numerical gradient checks on smooth functions, and direct PyTorch parity cases. Record device, dtype, versions, tolerance, failures and unsupported operations. Add a regression test for each confirmed translation defect. |

**Release exercise.** Give another coding model the installed CLI, language reference, and a held-out task. Ask it to create a two-layer nonlinear classifier from a blank AXL file using a small, seeded synthetic dataset with separate train and evaluation splits. Fix the evaluation protocol and success threshold up front. Require the agent to alter hidden width, repair one deliberate shape mismatch, retrain, and run inference from a saved checkpoint in a fresh process. Keep the AXL source, diagnostics, run commands, and observed prediction agreement. Passing this exercise demonstrates authorability as well as execution.

## 4. Additional requirements for Qwen3.5-4B adaptation

Start with text-only adaptation of the published checkpoint. Run a tiny, architecturally representative fixture first so routine tests do not require multi-gigabyte downloads. The real checkpoint needs a separate acceptance run before advertising support for it.

| Requirement | What must pass |
|---|---|
| Pinned model import and preprocessing | Load an explicit revision and its configuration, tokenizer/chat template, weights and alias map. Match reference token IDs, masks and logits on fixed text prompts. Preserve tied weights. Record which vision components are loaded or frozen and which modalities have been evaluated. |
| Architecture-aware targeting | Inspect both the linear-attention and full-attention layer families. Preview exact matched tensor paths, shapes, omissions and trainable parameter count before launching. A selector matching zero layers or unintended layers must be visible to the caller. |
| Parameter-efficient training | Provide a PEFT/LoRA bridge with rank, scale, initialization, selected layers and base revision captured in the run record. Apply supervised text preprocessing and an explicit token-loss mask. On a known nonzero-gradient batch, verify the intended adapter update and frozen base, then compare baseline and adapted checkpoints on separate evaluation data. |
| Device and resource qualification | Detect a functioning backend, supported kernels and dtypes. Measure peak memory for a forward pass, backward pass and optimizer step at the intended sequence length and batch size. For the RX 6600 XT on Windows, mark GPU training unverified until these tests pass on that card. Use CPU for language tests independently of that outcome. |
| Adapter and deployment artifacts | Save adapter/config and base revision. Reload with the pinned base and check logits within declared tolerance. If exporting a merged or quantized GGUF, perform an additional reload and parity/quality test in the named target runtime. Report conversion, target execution and quality independently. |

Model-specific artifacts and training data belong outside the AXL source file. The source and its lock identify them, while a run manifest records what the host actually used.

## 5. Additional requirements for AI-primary model design

| Capability | Implementation criterion | Acceptance exercise |
|---|---|---|
| Canonical program and human projection | Complete the supported CT node registry, deterministic encoding, locked dependencies, semantic and audit identities, and readable projection (§§2–4). | Round-trip a model without changing the semantic identity. Rename a local and change intent; audit identity changes while behavior and semantic identity are preserved. |
| Agent inspection and edits | Expose typed graph queries, scoped handles, dry runs, atomic edits, revision conflicts, undo and structured diagnostics. | Ask which parameters receive gradients, then replace one block. An invalid edit leaves the published revision unchanged; stale evidence is identified on a valid edit. |
| State migration and architecture construction | Allow a new AXL subgraph inside a declared boundary. Record retained, transformed, reinitialized, and dropped weights and optimizer state. Implement causal masking or a recurrent scan for the first sequence task. | Replace a positionwise block with a causal context mixer on a small model. Verify output shape, gradient flow and checkpoint migration. |
| Controlled experiments and human audit | Record baseline, dataset versions, random streams, preprocessing, backend, resource usage, metrics and evidence. The host enforces budget and evaluation-set access. | Use the specification's prefix-recall task. Check sensitivity to earlier tokens and invariance to future tokens. The human review shows the exact edit, test scope, cost and held-out result. |

**Later investments.** Dedicated tokenizer vocabulary, a custom GPU compiler, distributed training, support for every numeric format, and training a four-billion-parameter model from scratch can follow demonstrated demand. Full AXL 0.2 conformance should use the original L0–L3 and optional profile requirements. The release boundaries in this roadmap measure practical usability and must be reported separately from formal conformance.

