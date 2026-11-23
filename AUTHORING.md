# Write your first AXL program

Run commands from the repository root. Use Python 3.12.x. The examples below use `python`; on Windows replace it with `py -3.12` or the full path to your Python 3.12 executable. Python's standard library runs the first two sections and literal result assertions on the standard-library target. For gradient assertions or text training, use the [PyTorch CPU setup](Runtime-Quickstart.md#train-a-new-project). [Implemented language reference](AXL_REFERENCE.md) · [Compiler](axl/compiler.py) · [Example directory](examples)

## 1. Write, run and change a function

This is the entire [first_model.axl](examples/first_model.axl). Its [input file](examples/vector.json) contains `{"x":[1,2],"w":[3,4]}`.

```axl
module tutorial.first_model @v0_2

fn score[N: dim](x: Tensor[N; f64], w: Tensor[N; f64]) -> f64 {
    let products = x * w
    return tensor_to_scalar(sum_all(products))
}

test weighted_score for score {
    given x = [1, 2]
    given w = [3, 4]
    assert result == 11
    assert grad(w) == [1, 2]
}
```

```sh
python -m axl check examples/first_model.axl
python -m axl run examples/first_model.axl --entry score --inputs examples/vector.json --target stdlib-cpu
```

The result is `11.0`. The dimension `N` binds to 2 for both inputs. The multiplication produces `[3,8]`. The sum produces a rank-zero tensor, and `tensor_to_scalar` returns the declared scalar. JSON keys match argument names.

**Try an edit.** Copy the file to `my_score.axl` in the root. Change `x * w` to `x + w` and run the second command with `my_score.axl` as the source. The result becomes `10.0`. With PyTorch installed, `python -m axl test my_score.axl` catches the stale assertion. Change the expected score to `10` and the expected gradient to `[1,1]`, then rerun the test. Each weight contributes once to the sum.

## 2. Train and reload a model

The [numeric starter directory](examples/starter-numeric) contains the entire project. This is its [model.axl](examples/starter-numeric/model.axl).

```axl
module starter.regression @v0_2
model Linear {
    params { w:Tensor[2,1;f64] = zeros }
    forward[B:dim](p:Self.params,x:Tensor[B,2;f64]) { return x @ p.w }
}
fn loss[B:dim](p:Linear.params,x:Tensor[B,2;f64],target:Tensor[B,1;f64]) {
    return tensor_to_scalar(mse(Linear.forward(p,x),target))
}
training fit_data {
    dataset "dataset.json" fields { id "row" x "features" target "label" }
    parameters native loss loss trainable [p.w]
    lr 0.1 batch_size 2 epochs 10 seed 17 shuffle true
}
```

The [manifest](examples/starter-numeric/dataset.json) locates the training and validation splits. Each line of [train.jsonl](examples/starter-numeric/train.jsonl) is a record. For example, `{"row":"0","features":[1,0],"label":[2]}` supplies one pair of features and one target. The recipe maps the JSON names to the function arguments. With `B` rows, `x @ p.w` multiplies a `[B,2]` matrix by a `[2,1]` matrix to produce `[B,1]`. The stored model supplies `p` when predicting. Only `x` belongs in the [prediction inputs](examples/starter-numeric/inputs.json).

```sh
python -m axl build examples/starter-numeric/model.axl --recipe fit_data --model-out numeric.model.json --target stdlib-cpu --brief
python -m axl predict examples/starter-numeric/model.axl --entry Linear.forward --inputs examples/starter-numeric/inputs.json --model numeric.model.json --target stdlib-cpu
```

Expect 20 updates and a prediction of approximately `[[6.82836847608519]]` for `[[2,1]]`. To create an editable copy with fresh inputs, run `python -m axl init my-model --template numeric`.

## 3. Train and generate text

Open the complete [text program](examples/starter-text/model.axl) alongside its [training records](examples/starter-text/train.jsonl). Its `text` declaration defines how strings become token IDs, `training` names the parameter table and masked loss, and `generation` selects a decoder entry. With the PyTorch CPU environment, run:

```sh
python -m axl build examples/starter-text/model.axl --stream-text --model-out text.model.json --brief
python -m axl generate examples/starter-text/model.axl --model text.model.json --prompt "bin" --max-new-tokens 2
```

The starter completes 8 updates. With the tested CPU runtime it emits token IDs `[32,65]`, the continuation `" A"`.

## Authoring syntax at a glance

For the function-and-model subset, read the following grammar using brackets for optional parts, braces for repetition, and quoted characters for literal punctuation. The compiler accepts whitespace between tokens and `//` line comments.

```ebnf
header      = "module" name { "." name } "@" "v0_2" ;
dimensions  = "[" name ":" "dim" { "," name ":" "dim" } "]" ;
arguments   = "(" [ name ":" type { "," name ":" type } ] ")" ;
function    = "fn" name [ dimensions ] arguments [ "->" type ] body ;
body        = "{" { "let" name "=" expression } "return" expression "}" ;
model       = "model" name [ dimensions ] "{" "params" "{" fields "}"
              "forward" [ dimensions ] arguments [ "->" type ] body "}" ;
fields      = name ":" type [ "=" initializer ]
              { "," name ":" type [ "=" initializer ] } ;
```

The semicolons above terminate grammar rules. In the actual source above, the semicolon inside a tensor type separates its shape from its dtype. For tests, training recipes, assertions, and initializers, use the complete files below.

| When you need to… | Use this form | Complete source |
|---|---|---|
| Declare reusable shapes | `dim Width = 24` for a fixed extent or `[B:dim]` on a function for a dimension bound at a call | [Decoder building blocks](examples/order_model.axl) |
| Declare tensors and scalars | Separate axes with commas and the dtype with a semicolon, as in `Tensor[B,T;i64]`. A scalar result can be declared `-> f64` | [Linear model](examples/linear.axl), [text model](examples/starter-text/model.axl) |
| Compose expressions | Bind once with `let name = expr` and finish with `return expr`. Infix operators, in decreasing precedence, are `@`, `*`, `+`. Parentheses group explicitly. | [Vector](examples/vector.axl) |
| Use model parameters | Define a `params` record, accept `p:Self.params` inside `forward`, and call `Model.forward(p,x)` from a function accepting `p:Model.params` | [Linear](examples/linear.axl) |
| Import definitions | Place a quoted relative import after the module header. Declare callees before callers. | [Training module](examples/orders.axl) and [imported model](examples/order_model.axl) |
| Choose optimizer and metric | Put `optimizer adamw`, `trainable [p.*]`, and the metric or selection clauses in `training` | [XOR classifier](examples/xor_classifier.axl) |
| Assert behavior or gradients | Declare `test name for entry` and provide `given` inputs. Run `python -m axl test FILE` with PyTorch | [Gradient assertions](examples/job_tests.axl) |
| Define an adapter and a release workflow | Refer to declared entries, recipe names, and local assets | [Adapter workflow](examples/tiny_workflow.axl) and [its model](examples/tiny_core.axl) |

## Train the same AdamW recipe on either CPU backend

Adapt the [numeric starter](examples/starter-numeric) and add `optimizer adamw` to its training block. The [complete AdamW example](examples/jobs_adamw.axl) trains with either target. From the checkout root run:

```powershell
py -3.12 -m axl build examples/jobs_adamw.axl --recipe estimate --target stdlib-cpu --model-out jobs.model.json --brief
py -3.12 -m axl verify examples/jobs_adamw.axl --recipe estimate --backends torch-cpu stdlib-cpu
```

The first command needs only Python 3.12. The second also needs CPU PyTorch. It compares minibatch IDs, gradients, both optimizer moments, weights, losses and validation predictions, and resumes each backend in a fresh process. Use the same target to build, predict and test a saved model. On `stdlib-cpu`, `test` supports f64 numeric entries and rank-0/1/2 results with `assert result == literal` and `assert result ~= literal` (with `atol` or `rtol`). Select a case when the file names artifacts from multiple targets. Gradient assertions, reruns, and text tests use PyTorch. See the [tested three-channel project](examples/authoring-adamw/model.axl) and [reproduction commands](ADAMW_ACCEPTANCE.md).

## Train a classifier

Use the [three-class project](examples/three-class/model.axl) for both CPU targets. Define scores as floating-point rows of shape `[B,C]`. Give each row one integer class ID as `labels:Tensor[B;i64]` in the range 0 through C-1. `cross_entropy(scores,labels)` is the training loss; `accuracy(scores,labels)` is the fraction of correct rows. `argmax_class(scores)` returns one integer per row and chooses the first class on a tie.

A saved-model test can declare `assert result == [2,0,1]`. Use integer JSON labels and integer assertion literals. The dataset manifest supplies explicit starting weights. All commands below run from the repository root. Train and test one target at a time because the fixture names its saved artifact `trained.json`.

```powershell
$p = "examples/three-class"
py -3.12 -S -m axl build "$p/model.axl" --target stdlib-cpu --model-out "$p/trained.json" --brief
py -3.12 -S -m axl test "$p/model.axl" --target stdlib-cpu --case held_out
py -3.12 -m axl build "$p/model.axl" --target torch-cpu --model-out "$p/trained.json" --brief
py -3.12 -m axl test "$p/model.axl" --target torch-cpu --case held_out
py -3.12 -m axl verify "$p/model.axl" --recipe sensors --prediction-entry classify --backends torch-cpu stdlib-cpu
```

## When a new program fails

1. Run `python -m axl check FILE`. Read the JSON diagnostic code, location and expected type. A change from `Tensor[B,1;f64]` to `Tensor[B;f64]` changes the rank.
2. For a training recipe, run `python -m axl plan FILE --target stdlib-cpu` or `--target torch-cpu`. The standard-library backend covers the smaller numeric subset. Run `python -m axl capabilities` to inspect the runtime.
3. Use `preview FILE --batch 1` to inspect mapped data and `probe FILE --target torch-cpu` to inspect an update. Invoke both via `python -m axl`. For streamed text, include `--stream-text`.
4. For an unfamiliar declaration, find a complete program in [examples](examples), follow its imports, and check its [tests](tests). The [v0.2 blueprint](design/AXL_Language_Specification_v0.2.md) includes proposed features. The checked examples and [implemented reference](AXL_REFERENCE.md) describe what this checkout runs.
