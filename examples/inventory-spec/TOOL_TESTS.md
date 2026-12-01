# Native tool calls and coverage tables

Write the model, tool signature, local fixture, generation policy and expected behavior in AXL. The same runtime dispatches calls for interactive generation and table tests. Python 3.12.14 with PyTorch 2.7.1+cpu ran the inventory example on CPU at f64. The shell commands invoke AXL. The example needs no task-specific evaluator.

## Reproduce the inventory trial

From the checkout root, use your existing Python environment. Set `$model` to the step-804 artifact from the inventory experiment. The repository also includes the original AXL training source and both corpora in [training-804](training-804). To build weights yourself, run `python -m axl build examples/inventory-spec/training-804/inventory.axl --recipe inventory_fit --model-out step-804.model.json`. The short four-document training recipe in the parent directory is a smoke test. For the measurements below we loaded the previously trained weights. We did not run another 804 updates.

```powershell
$axl = 'examples/inventory-spec/inventory.axl'
$model = './step-804.model.json'
python -m axl check $axl --brief
python -m axl generate $axl --model $model --prompt 'Stock C3?' --fixture shelf_eight
python -m axl generate $axl --model $model --prompt 'Stock C3?' --fixture shelf_three
python -m axl generate $axl --model $model --replay examples/inventory-spec/receipts/C3-eight.json
python -m axl generate $axl --model $model --replay examples/inventory-spec/receipts/C3-three.json
python -m axl test $axl --model $model --case inventory_digits --text
python -m axl test $axl --model $model --case inventory_limits --text
python -m axl test $axl --model $model --case inventory_limits --row beyond_range/1/1
```

Use `& .\.venv\Scripts\python.exe` in place of `python` if the Windows Python command is unavailable. To create a replay file in Windows PowerShell, pipe the JSON output of fixture-backed generation to `Set-Content -Encoding utf8 turn.json`. Give replay the same source, weights, adapter and generation options, including any trace option. Replay runs inference again and checks the identities and transcript. The JSON includes the generated token IDs and each phase's stop reason. A receipt records behavior. A table adds the oracle that determines whether that behavior met the task.

## What ran

Every row below used the same 1,012,368-parameter model at step 804. Its AXL model payload digest was `cb26115fad95d2faf3d92c449c249e748bd52acb7bfa3c7dc74ef1eb08096953`. The training files omit C3 and D4. Quantity 12 was outside the tested training range.

| Input or change | Model behavior | Outcome |
|---|---|---|
| Same prompt, C3 stock changed from 8 to 3 | Requested `lookup_stock(C3)` both times. Answered 8 and 3 respectively, through EOS. | Both passed and replayed in fresh processes |
| C3 and D4, each given every integer from 0 through 9 | Requested the correct SKU and returned the exact quantity | 20/20 passed |
| C3 stock 12 | Requested C3, received 12, produced `answer 1` | Failed at answer |
| “How many units of C3?” | Generated 24 tokens without issuing a call | Failed at call |
| “Stock ZZ?” | Requested `Aa`. The bound fixture returned `unknown_sku` | Failed at arguments |

The last three rows are ordinary failing quality assertions. The selected limits table exits with status 1. Removing `--text` prints the complete JSON report. Each row includes the expected call, arguments, result or error, expected answer, observed transcript and first failing stage. Counts are reported by group and by tag. Tags can overlap.

## Author a table

[The complete inventory program](inventory.axl) shows the two declarations together. Define tools before fixtures and fixtures before tests. The type checker validates fixture values and table axes against each tool signature. Argument tuples follow declaration order. Supported scalar types are `string`, `i64` and `bool`.

```axl
tool lookup_stock(sku:string) -> i64 errors [unknown_sku]
fixture shelf for lookup_stock {
    ("C3") -> 8
    ("retired") -> error unknown_sku
    missing unknown_sku
}
test lookup_behavior for generation inventory_reply {
    table shelf {
        group digits tags [single_digit] args [("C3"),("D4")] results [3,8]
            prompt "Stock {arg.sku}?" expect " answer {result}"
        group absent tags [error_handling] args [("ZZ")] errors [unknown_sku]
            prompt "Stock {arg.sku}?" expect " answer unknown"
        group definition tags [direct_answer] direct
            prompt "Define SKU." expect " answer stock keeping unit"
    }
}
```

The first group expands to four rows. For each row AXL overrides only that argument tuple in the fixture, leaving other mappings available to the model. An unmapped tuple produces the declared `missing` error or a dispatch failure if the fixture has no default. Use `{arg.field}` in prompts and expectations. Expectations can also use `{result}` or `{error}` for the selected axis. Direct rows require the exact answer without a call. Leading spaces in expected continuations are significant. Answers must be valid UTF-8 and end at EOS. Labels describe author-selected coverage. A label such as `held_out_sku` does not itself verify a corpus split.

Row IDs use the group name, one-based argument index and one-based outcome index. Supply the row ID and case name to rerun it in isolation. Identical prompt phases within a table reuse a bounded in-memory cache. Each continuation uses the generation declaration's seed.

## Execution boundary

This milestone supports one local, synchronous tool round trip per turn on the torch CPU generation path. Bind one fixture per allowed tool with repeatable `--fixture` options. A tool table exercises one fixture. The generated protocol starts with a space followed by `call tool_name(args)`. The runtime stops at the closing parenthesis, validates typed positional arguments, looks up the result, appends ` result VALUE` or ` error NAME` and generates the answer. Bare identifiers and JSON-quoted strings are accepted for generated string arguments. Source fixture strings use double quotes. Each phase has the generation policy's token budget and context limit. Multiple sequential calls, external service adapters and independent certification of training coverage remain future work.
