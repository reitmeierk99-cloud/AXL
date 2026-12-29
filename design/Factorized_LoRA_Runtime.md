# Opt-in factorized LoRA training (candidate 0.45)

This implements the previously isolated [projection experiment](Factorized_LoRA_Gate.md)
inside the existing eager executor, not in a second runtime. The default
dense adapter path and existing artifact format remain unchanged.

## Authoring and execution

For a declared adapter recipe with an ordinary unsharded dataset, use:

```sh
python -m axl probe text.axl --recipe adapt --factorized-lora
python -m axl build text.axl --recipe adapt --factorized-lora --adapter-out tuned.json --checkpoint pause.ckpt --max-steps 1
python -m axl build text.axl --recipe adapt --factorized-lora --adapter-out tuned.json --resume pause.ckpt
```

The opt-in uses CPU eager execution in the source precision. No new AXL
grammar is needed. Each adapted right-hand projection evaluates
`x @ W + (alpha/rank) * ((x @ A) @ B)`, without constructing `W + scale*A@B`.
The post-update loss and epoch evaluation use the same choice. The output
reports `lora_execution: factorized-v1`; it is a configured execution mode,
not a hardware or model qualification. Zero-step builds do not run a projection.
The checkpoint signature binds this mode, so resuming with a different
mode fails rather than silently changing floating-point association.

The declared forward, loss and optional metric must each prove all selected
concrete matrix leaves are used exclusively as right operands of ordinary
matmul, tracing record fields and nested/stack-expanded calls. A use as a
tied embedding, transpose, unknown consumer, return, or unused target is
rejected. Bound target weights must be frozen, have the expected shape,
precision and placement, and not share storage with another tensor leaf.
Factors must have the declared shapes, precision and placement, be finite
and not alias other leaves. At execution the runtime checks actual RHS object
identity and exact visit coverage for the proven call-site paths. Existing
finite-output/gradient/optimizer checks remain. The proof assumes the checked
compiled graph and ordinary synchronous executor (no untrusted host code
mutating the internal graph or bindings concurrently).

Streaming, sharded and corpus recipes, cache/incremental/last-position
lowering, checkpoint studies and non-CPU backend requests are not supported
by this mode. Predict/decode/merge continue to use dense adapters; checkpoint
execution identity is distinct from portable factor artifact identity.
An adapter can be merged or loaded as before; numerical equivalence across
association modes is tolerance-based, not promised bit-exact.

## Verification and limits

The bundled synthetic 32-layer Qwen-shaped reduced-width fixture has width
16, vocabulary 43 and five rank-4 targets. The tests exercise real CPU f32
probe, two AdamW updates, audit gradients/weights/moments, both directions of
cross-mode resume rejection, exact fresh-process same-mode checkpoint and
adapter bytes, immutable packed base, and merged reload. Actual native
factorized forward logits are compared against dense merged logits at
`abs <= 2e-6 + 2e-5*abs(reference)`. A separate f64 projection test compares
input and both factor gradients and rejects aliases, nonfinite factors,
stale bindings, missing sites and cache use. The fixture is synthetic and
does not establish model quality or full-size Qwen execution.

The previous isolated full-shaped projection CPU RSS measurement is not a
measurement of this integrated training run. Full tied vocabulary logits
and autograd intermediates are still materialized. No CUDA execution,
actual GPU peak, 4B pretrained weights, reduced precision, quantization or
GGUF export is qualified by this change.
