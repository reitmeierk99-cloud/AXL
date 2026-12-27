# Train and select an inventory assistant in AXL

[project.axl](project.axl) defines an assistant-only training objective, two generation tables and a checkpoint study. [model.axl](model.axl) defines the network and its masked cross-entropy loss. The study runs one AdamW training loop, tests the saved weights at four specified optimizer updates and retains the first qualifying model and its optimizer checkpoint. It then reloads that model for the reserved final table.

## Reproduce

From the checkout root, use Python 3.12.14 and PyTorch 2.7.1+cpu. In PowerShell, replace `python` with `& .\.venv\Scripts\python.exe` if needed. Use a new directory for each study.

```powershell
$p = 'examples/inventory-spec/tool-training'
python -m axl check "$p/project.axl" --brief
python -m axl preview "$p/project.axl" --recipe inventory_fit --limit 1 --text
python -m axl study "$p/project.axl" --case inventory_checkpoints --out run-assistant
python -m axl study "$p/all-tokens.axl" --case inventory_checkpoints --out run-all
python -m axl test "$p/project.axl" --case unseen_stock --model run-assistant/selected.model.json --text
python -m axl test "$p/limits.axl" --case limits --model run-assistant/selected.model.json --text
python -m axl build "$p/project.axl" --recipe inventory_fit --resume run-assistant/selected.axlc --max-steps 536 --model-out resumed-804.model.json --brief
```

The limits test deliberately returns exit status 1 for the observed model failures. The last command resumes the selected optimizer state at update 268 and performs 536 additional updates.

## Training data and loss

Use `objective tool_turns(lookup_stock)` in a text recipe. Supply UTF-8 JSONL data. The file holds typed examples. AXL owns the tool contract, role serialization, token mask, loss, optimizer and evaluation. These are three supported forms:

```jsonl
{"user":"Stock A1?","call":{"lookup_stock":{"sku":"A1"}},"result":8,"answer":" answer 8"}
{"user":"Stock ZZ?","call":{"lookup_stock":{"sku":"ZZ"}},"error":"unknown_sku","answer":" answer unknown"}
{"user":"What does SKU mean?","answer":" answer stock keeping unit"}
```

Calls must match the named argument types and result or error declared in AXL. Answers preserve leading spaces. AXL supplies the BOS input and adds a scored EOS target. For the first training row, the preview shows 9 user bytes and 9 tool-result bytes used only as context. It scores 22 call bytes, 9 answer bytes and EOS. Use the supplied `mask` in the AXL loss as shown in `model.axl`. A custom loss controls how it consumes that mask.

The checkpoint study supports full-weight text recipes. The structured objective supports eager CPU training with one tool per objective, at most one call per document, and a UTF-8 byte tokenizer. The whole conversation must fit one context window. Structured turns with the streaming text store or a byte-pair tokenizer are outside this subset.

## Development, selection and final use

```axl
study inventory_checkpoints for inventory_fit {
    updates [6,67,268,804]
    development b4_development
    require arguments >= 1
    require answer >= 1
    require end_to_end >= 1
    final unseen_stock
}
```

Update numbers are strictly increasing and count completed optimizer steps. Each `require` sets an inclusive minimum rate. The study continues through the last requested update, retaining the earliest qualifying checkpoint. The final table runs once per study, after selection. When no checkpoint qualifies, AXL records the development results, skips the final test and exits unsuccessfully.

| Metric | Success condition | Denominator |
|---|---|---|
| `arguments` | Model requests the expected tool with the exact arguments | All rows requiring a call, including missed calls |
| `answer` | Model produces the exact expected answer through EOS given the correct call and result or error. For a direct question it receives only the user prompt. | All rows |
| `end_to_end` | The model's actual call, arguments, dispatched outcome and answer all meet the row's expectations, or the direct answer succeeds | All rows |

Development and final tables must have disjoint prompts. A study checks training for development and final prompts, and validation for final prompts. Structured turns compare exact user messages. The plain-text control checks reserved prompt prefixes. These checks cover literal overlap, so the author must still design meaningful unseen quantities, wording and tasks. This final suite reuses previously studied regression cases.

## Observations

The matched control in [all-tokens.axl](all-tokens.axl) uses the same serialized text, model, 80-token context, initializers, shuffled batches, AdamW settings, seed 17 and four observation points. The 132 training conversations supply 6,611 non-padding targets per full pass. The assistant mask scores 4,225 of them. Both runs performed 804 updates.

| Update | Assistant-only arguments | Answer given result | End-to-end | All-token arguments | Answer given result | End-to-end |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 |
| 67 | 0/2 | 2/2 | 0/2 | 0/2 | 1/2 | 0/2 |
| 268 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| 804 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |

Both studies selected update 268, then scored 20/20 on the C3/D4 single-digit final table. The scheduled observations give no evidence of fewer updates to end-to-end success. Observing 6, 67, 268 and 804 with four independent builds would require 1,145 updates. Scheduling them in one run used 804, saving 341 repeated updates. This counts optimizer work only.

The assistant-only model selected at 268 returned EOS immediately after receiving quantity 12. It issued no call for “How many units of C3?” and answered `Zan` after calling the correct missing SKU and receiving `unknown_sku`. The [development and final receipts](evidence/study.json) and [limits report](evidence/limits.json) preserve the observed results. The separate [all-token receipt](evidence/all-tokens/study.json) records the matched control. The shipped evidence contains reports. Reproduce the two selected weight files and optimizer checkpoints with the study commands above.
