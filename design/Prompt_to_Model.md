# From a model request to a released AXL model

The project finish line is a fresh AI author reliably fulfilling “build and train an X-billion-parameter model similar to Y, specialized in Z, with tools T.” The user receives editable AXL source and a trained, reloadable model with evidence for each requested property. An unsupported request produces specific missing capabilities. Backend implementations and external services may use their native languages. The model author expresses architecture, training, tool interfaces, evaluations and release rules in AXL. Corpora, tokenizer data, fixture tables and weights are assets.

## 1. Bind the request to the design

The first implementation in this branch adds two top-level declarations. See [the complete inventory project](../examples/inventory-spec/inventory.axl). Declare tools and the recipe before the spec. This is working syntax.

```axl
tool lookup_stock(sku:string) -> i64 errors [unknown_sku]

spec stock_assistant for inventory_fit {
    parameters 1000000 tolerance 25000
    start native
    requires_ops [embedding,causal_weights,rms_norm]
    task "Answer inventory questions using the current stock for the requested SKU."
    tools [lookup_stock]
}
```

`check` validates every declared spec. `plan SOURCE --spec NAME` returns JSON without loading weights, data or PyTorch. Add `--target` to include backend coverage. The budget is an absolute, inclusive count around a positive target. Count each scalar in each declared parameter leaf once. Reusing an embedding for the output projection adds zero parameters. Independently allocated copies count separately. The report includes per-leaf, total and trainable counts. Dynamic parameter extents and adapter-only budgets require a different contract.

The start field must match the recipe's declared initialization source. Available values are `native`, `fixture`, `from_model` and `from_weights`. Planning reports the source reference. Validating the contents of external weights requires a later artifact check. Required operations must contribute structurally to the returned loss through the typed graph and its callees. An unused expression cannot satisfy the requirement. A list of operations alone cannot establish layer order, architecture-family equivalence or trained behavior. Tool schemas currently accept named scalar arguments of type `string`, `i64` or `bool`, one scalar result and named error outcomes. They are static declarations.

| Request term | Current evidence | Next implementation |
|---|---|---|
| X billion parameters | Exact integer budget, extent resolution, shared-leaf count and frozen/trainable split | Add architecture-family profiles with independently checked requested and reduced sizes. Distinguish total and active-per-token counts when introducing routed experts. |
| Similar to Y | Named operations with source locations on the loss computation | Pin a versioned reference architecture. Check block sequence, repetitions, sharing, head layout, tokenizer and context. Record permitted deviations by field and report every other difference. |
| Build and train | Declared starting mode and recipe, reported tokenizer and context, existing build/checkpoint/export | Bind source weights, tokenizer, data splits, staged objectives and token budgets by identity. Report actual updates and tokens for the delivered weights. |
| Specialized in Z with tools T | Task text, typed interfaces, explicit pending quality and tool evidence | Bind tool transcripts, output masks, score thresholds and independent test data to each requested capability. |

Defaults selected by the author, such as size tolerance, context length or training from scratch, should appear in the reviewable spec or its linked recipe. A quantitative requirement from the user takes precedence. The planner should surface unresolved choices that materially change the deliverable.

## 2. Train and test inventory tool use

**Proposed next slice.** Extend existing text recipes, generation, evaluation and workflows. Give AXL a structured transcript with user, assistant, tool-call and tool-result turns. Validate the call and result against the same declared signature during training, generation and replay. Score assistant output tokens during instruction training. Bind a local fixture table to the tool for deterministic execution. A future external provider must implement that interface. The model chooses the call and arguments. The executor validates them, obtains a result and passes it back to the model for its answer.

| Held-out intervention | Required observations |
|---|---|
| Ask for a known SKU using a new wording | The model chooses lookup, sends the exact SKU, and reports the returned quantity. |
| Reload the same weights, ask the identical question, change the fixture from 8 units to 3 | Both calls have the same valid argument. The first answer says 8 and the second says 3. Store both tool transcripts. |
| Ask what SKU stands for | No tool call. The answer gives the definition. |
| Ask about a missing SKU | The tool returns the declared unknown-SKU error. The answer acknowledges it without inventing a quantity. |
| Emit a malformed argument or an undeclared tool | The executor records a typed error before dispatch. The failed attempt counts against the relevant metric. |

Use separate training, validation and final-test manifests. Reserve final SKU/wording combinations before fitting. Score call choice, exact arguments among required calls (a missed call fails), correct use of the returned value, abstention, error handling and whole-task success. Report denominators and per-case replay. For the minimal deterministic suite require every row to pass. A larger task needs predeclared thresholds, dataset size and coverage. Selecting the best validation checkpoint and then evaluating it on untouched final rows keeps model selection separate from acceptance.

## 3. Prove another AI can ship the model

**Proposed handoff gate.** Give an independent author a clean checkout, the natural-language request, a data manifest and access to the normal AXL commands. Have it submit the authored source, data references and final release bundle. Repeat with a different author session and a different task/tool pair. Repeat at least one run after checkpoint interruption. Record assisted interventions, hand-written external code, unsupported requirements, training provenance and all failing cases. A tutorial replay proves reproducibility. A fresh task measures author independence.

Extend the existing workflow receipt with the original request, the machine-readable spec, approved choices, architecture comparison, source/data/tool identities, artifact digest, trained parameter count, target, seed, updates and held-out metrics. Release only if every mandatory requirement points to passing evidence for those exact weights. Changing weights, data, tool schema or task thresholds invalidates the connected evidence. A small-model success covers only its recorded size. A requested billion-parameter delivery requires a trained and reloaded artifact of that size.

## Reproduce the first slice

From the checkout root with Python 3.12, run:

```powershell
python -BS -m axl plan examples/inventory-spec/inventory.axl --spec stock_assistant
python -B -m axl build examples/inventory-spec/inventory.axl --recipe inventory_fit --model-out stock.model.json
python -B -m axl generate examples/inventory-spec/inventory.axl --generation inventory_reply --model stock.model.json --prompt "Stock C3?" --max-new-tokens 6
python -B -m unittest discover -s tests -p test_model_spec.py -v
```

The first command requires only the standard library. Build and generation use PyTorch CPU. The supplied four training documents and two validation documents exercise the pipeline. They provide no held-out tool-use measurements. Keep the final task test cases and mutable lookup table separate when implementing the next slice.

## Observed evidence for this draft

Python 3.12.14 and PyTorch 2.7.1+cpu ran six updates at f64 on the four training documents. The 336-wide model had 1,012,368 trainable parameters. Validation loss moved from 3.06825 at epoch one to 2.57845 at epoch two. A fresh process reloaded step six and generated the six bytes ` call ` after `Stock C3?`. This was a generation smoke test. No executor dispatched a call.

A separate clean checkout used the same graph, with Width set to 24 and an exact 12,408-parameter budget. It trained and reloaded at step six, with final validation loss 5.35729. The static contract tests also checked the inclusive budget boundary, frozen parameters, a dead operation, invalid tool signatures, an unresolved tool, an initialization mismatch, and planning without site-packages or corpus files. The independent-author trial and held-out inventory behavior remain open.

## Training objectives and checkpoint selection

The [checkpoint study](../examples/inventory-spec/tool-training/README.md) implements structured tool turns, assistant-token masks, separate argument and answer metrics, scheduled development tests and final evaluation of the earliest qualifying saved artifact. On the B4 development set both matched objectives first qualified at observed update 268. Each selected model passed all 20 C3/D4 single-digit regression cases. The example includes separate probes for two-digit quantities, rewording and error handling.

## Native inventory behavior tests

The next draft implements typed local tool dispatch, replay and source-authored coverage tables. Step 804 passed all 20 held-out single-digit combinations. The quantity-12 row failed at the answer, the reworded prompt failed at tool selection, and the unknown-SKU row failed at the argument. See the [reproduction guide and executable example](../examples/inventory-spec/TOOL_TESTS.md).
