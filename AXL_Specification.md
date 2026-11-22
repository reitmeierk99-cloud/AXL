# AXL — AI eXecution Language

## Core Language Specification

| Field | Value |
|---|---|
| Document | AXL Core Language Specification |
| Version | 0.1.0-draft |
| Status | Draft for review — not normative until 1.0 |
| Scope | Core language: representations, syntax, types, effects, functions, differentiation, schedules, parallelism, contracts, state, diagnostics, compiler pipeline, interoperability, conformance |
| Out of scope (separate modules) | LLM layer library, image-generation library, OS/agent integration, training-mode pipeline, bootstrapping roadmap |

---

## 0. Conventions

### 0.1 Normative keywords

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in RFC 2119 and RFC 8174 when, and only when, they appear in all capitals.

### 0.2 Requirement identifiers

Every normative requirement has a stable identifier of the form:

```text
AXL-<AREA>-<NNN>
```

| Area code | Chapter |
|---|---|
| PRIN | 1. Design principles |
| REPR | 2. Representations |
| LEX | 3. Lexical structure and token stream |
| SYN | 4. Syntax (Human Projection) |
| MOD | 5. Modules, names, content addressing |
| TYPE | 6. Type system |
| EFF | 7. Effects and capabilities |
| FN | 8. Functions, expressions, control flow |
| AD | 9. Automatic differentiation |
| SCHED | 10. Schedules |
| PAR | 11. Parallelism and sharding |
| CON | 12. Contracts and tests |
| STATE | 13. Parameters, state, and models |
| DIAG | 14. Diagnostics |
| COMP | 15. Compiler pipeline |
| INTEROP | 16. Interoperability |
| STD | 17. Standard library (core) |
| CONF | 18. Conformance and versioning |

Rules for identifiers:

- Identifiers are **never reused**. A removed requirement keeps its ID with status `withdrawn`.
- Reviewers and editing models SHOULD reference requirements by ID when proposing changes (e.g. "Change AXL-TYPE-014 from SHOULD to MUST because …").
- New requirements are appended with the next free number in their area.

### 0.3 Notation

- Grammar uses ISO-style EBNF (Section 4.1).
- Typing rules use natural-deduction notation:

```text
premise_1    premise_2
---------------------- (Rule-Name)
     conclusion
```

- `Γ` is the typing environment, `Δ` the dimension-constraint environment, `ε` an effect set.
- Code samples are in the **Human Projection** (Section 2.3) unless labelled `token-stream`.

### 0.4 Open questions and known weaknesses

Each chapter ends with a block titled **Open questions & known weaknesses**. Items are labelled `OQ-<AREA>-<N>`. These are explicit invitations for review and are not normative.

---

## 1. Introduction and design principles

### 1.1 Purpose

AXL is a programming language designed to be **written, read, executed, and optimized primarily by AI models**, for the purpose of **defining, training, quantizing, and deploying machine-learning models**. Humans interact with AXL through a lossless, automatically generated Human Projection used for review and audit.

### 1.2 Goals

1. Minimize the probability that AI-authored programs contain silent errors (shape, precision, device, effect, or semantic mismatches).
2. Minimize tokens required to express ML programs, without sacrificing unambiguity.
3. Separate mathematical meaning from execution strategy so that optimization cannot change semantics.
4. Produce machine-readable diagnostics suitable for automated repair loops.
5. Be safe to execute when authored by an untrusted or partially trusted model.
6. Compile to high-performance code on heterogeneous hardware through existing compiler infrastructure (MLIR / StableHLO).
7. Guarantee reproducibility of builds and, on request, of numerical results.

### 1.3 Non-goals

- Being pleasant to type by hand. (Being *readable* by humans is a goal; being *writable* is not.)
- General-purpose application programming (UI, web servers, etc.).
- Replacing existing serving runtimes; AXL provides building blocks and interop instead.

### 1.4 Principles

**AXL-PRIN-001 (MUST)** — Every AXL program MUST have exactly one canonical representation (the Canonical Tree). All other representations are views of it.

**AXL-PRIN-002 (MUST)** — The Human Projection MUST be lossless: converting Canonical Tree → Human Projection → Canonical Tree MUST yield a tree with an identical semantic hash.

**AXL-PRIN-003 (MUST)** — Functions MUST be pure unless they declare effects (Chapter 7).

**AXL-PRIN-004 (MUST)** — No implicit numeric type conversion is permitted (Section 6.4).

**AXL-PRIN-005 (MUST)** — Schedules MUST NOT change program semantics beyond a declared numerical tolerance (Chapter 10).

**AXL-PRIN-006 (MUST)** — Code MUST NOT obtain authority (file, network, device, clock, foreign code) except through explicitly passed capability values (Chapter 7).

**AXL-PRIN-007 (SHOULD)** — Language features SHOULD favour properties that can be checked at compile time over properties checked at runtime.

**AXL-PRIN-008 (SHOULD)** — When a design choice trades off token compactness against unambiguity, unambiguity SHOULD win.

**AXL-PRIN-009 (MUST)** — Every diagnostic MUST be emitted in the structured format of Chapter 14.

### Open questions & known weaknesses

- **OQ-PRIN-1**: Should "writable by humans" be an explicit anti-goal, or merely a non-goal? Human hand-editing of the projection is technically possible and may be useful for debugging.
- **OQ-PRIN-2**: Goal 2 (token efficiency) depends on tokenizer integration that existing models do not have; until models are trained with AXL tokens, the token stream may be *less* efficient than Python.

---

## 2. Representations

AXL defines three representations of the same program.

| Representation | Abbrev. | Purpose | Primary consumer |
|---|---|---|---|
| Canonical Tree | CT | Source of truth; hashed; stored | Compiler, tooling |
| Token Stream | TS | Compact serialization aligned to model vocabulary | AI models (read/write) |
| Human Projection | HP | Readable textual view for review and audit | Humans, general-purpose models |

```mermaid
flowchart LR
    TS[Token Stream] <-->|decode / encode| CT[Canonical Tree]
    CT <-->|project / parse| HP[Human Projection]
    CT --> H[Semantic hash]
```

### 2.1 Canonical Tree (CT)

**AXL-REPR-001 (MUST)** — The CT is a typed, ordered tree of nodes. Each node has: `kind`, `children` (ordered), `attrs` (ordered map with canonical key order), and `meta` (non-semantic metadata).

**AXL-REPR-002 (MUST)** — The CT MUST be serialized using deterministic CBOR (RFC 8949, Section 4.2 "Core Deterministic Encoding").

**AXL-REPR-003 (MUST)** — `meta` holds non-semantic information: human names, comments, `@intent` annotations, source spans. `meta` MUST be excluded from the semantic hash.

**AXL-REPR-004 (MUST)** — Local variables MUST be represented with de Bruijn-style indices in the CT so that alpha-equivalent programs have identical hashes. Human names are stored in `meta`.

**AXL-REPR-005 (MUST)** — Floating-point literals MUST be stored as exact bit patterns of their declared type (e.g. IEEE-754 binary32 hex) — never as decimal strings.

### 2.2 Token Stream (TS)

**AXL-REPR-010 (MUST)** — The TS is a pre-order serialization of the CT using the token classes of Chapter 3.

**AXL-REPR-011 (MUST)** — Encoding CT → TS → CT MUST be lossless, including `meta`.

**AXL-REPR-012 (SHOULD)** — A TS MAY omit `meta` ("stripped stream") for compactness; tooling MUST then mark the decoded CT as `meta: stripped`.

### 2.3 Human Projection (HP)

**AXL-REPR-020 (MUST)** — The HP is a textual syntax defined by the grammar in Chapter 4.

**AXL-REPR-021 (MUST)** — The projector MUST produce a single canonical formatting for any CT (no formatter options that alter output).

**AXL-REPR-022 (MUST)** — Parsing an HP that is not canonically formatted MAY succeed, but tooling MUST re-project it canonically before storage.

**AXL-REPR-023 (SHOULD)** — The HP SHOULD use only ASCII characters, with optional Unicode aliases for operators (`·` for `*`, `→` for `->`) accepted on parse but never emitted.

### 2.4 Example: one function in all three forms

Human Projection:

```axl
fn scaleN: dim (`x: Tensor[N; f32], a: f32`) -> Tensor[N; f32] {
    return x * a
}
```

Token Stream (illustrative; real streams use vocabulary IDs, see Chapter 3):

```token-stream
⟦FN ⟨dimparam N⟩ ⟨param T[N;f32]⟩ ⟨param f32⟩ ⇒T[N;f32] ⊢ MUL $1 $0 ⟧
```

Canonical Tree (CBOR diagnostic notation, abbreviated):

```text
{ "kind": "fn",
  "attrs": { "dims": [ {"sym": 0} ], "effects": [] },
  "children": [
     {"kind": "param", "attrs": {"type": {"tensor": [{"dim": 0}], "dtype": "f32"}}},
     {"kind": "param", "attrs": {"type": {"scalar": "f32"}}},
     {"kind": "ret",   "children": [ {"kind": "mul", "children": [ {"var": 1}, {"var": 0} ]} ]}
  ],
  "meta": { "name": "scale", "param_names": ["x", "a"], "dim_names": ["N"] } }
```

### Open questions & known weaknesses

- **OQ-REPR-1**: De Bruijn indices make the TS harder for models to read than named variables. Alternative: named variables in TS with canonical renaming before hashing.
- **OQ-REPR-2**: CBOR is compact but opaque; a canonical JSON variant may be preferable for debugging and for models that read CT directly.

---

## 3. Lexical structure and token stream

### 3.1 Token classes

**AXL-LEX-001 (MUST)** — The TS consists of tokens from the following classes:

| Class | Examples | Notes |
|---|---|---|
| Structural | `⟦` `⟧` `⟨` `⟩` `⊢` `⇒` | Open/close node, attribute groups, body, result type |
| Node-kind | `FN` `LET` `IF` `LOOP` `RET` `MODEL` `SCHED` | One token per CT node kind |
| Operator | `ADD` `MUL` `MATMUL` `RMSNORM` `SOFTMAX` `GRAD` | One token per standard-library primitive (Chapter 17) |
| Type | `f32` `bf16` `f8e4m3` `q4` `T` `dim` | Base types and type constructors |
| Reference | `$0` `$1` … | Local variable index (de Bruijn) |
| Global reference | `#3fa9c2…` | Content hash prefix of a definition (Chapter 5) |
| Literal | Integer, float bit-pattern, string, bool | See 3.2 |
| Meta | `@name` `@intent` `@span` | Non-semantic metadata |

**AXL-LEX-002 (MUST)** — Each node kind and each standard primitive MUST map to exactly one dedicated token.

**AXL-LEX-003 (SHOULD)** — Implementations SHOULD publish a versioned **AXL vocabulary file** mapping tokens to integer IDs so that models can include AXL tokens in their tokenizer.

### 3.2 Literals

**AXL-LEX-010 (MUST)** — Integer literals are encoded as signed base-256 varints in the TS and decimal in the HP.

**AXL-LEX-011 (MUST)** — Float literals MUST carry their dtype. In the HP, they are written in decimal and MUST round-trip exactly to the declared dtype; otherwise the parser MUST emit `E-LEX-0011` (inexact literal) and suggest the exact hex form `0x1.99999ap-4f32`.

**AXL-LEX-012 (MUST)** — String literals are UTF-8; they appear only in `meta`, capability descriptors, and diagnostic text — never in tensor computations.

### 3.3 Human Projection lexical rules

- Identifiers: `[A-Za-z_][A-Za-z0-9_]*`. Dimension names conventionally start with an uppercase letter.
- Comments: `//` to end of line; stored in `meta`.
- Intent annotations: `@intent "text"` before a definition; stored in `meta`.
- Whitespace is insignificant except as a token separator.

### Open questions & known weaknesses

- **OQ-LEX-1**: The vocabulary size of the standard library will grow; a stable policy is needed for adding operator tokens without breaking already-trained models (e.g. reserved ID ranges).
- **OQ-LEX-2**: Should hash-prefix length for global references be fixed (e.g. 12 hex chars) or variable with collision detection?

---

## 4. Syntax (Human Projection)

### 4.1 Grammar (EBNF)

```ebnf
module        = "module" qual_name version_tag { import } { item } ;
version_tag   = "@" ident ;
import        = "import" qual_name [ "as" ident ] [ "@" hash ] ;
qual_name     = ident { "." ident } ;

item          = [ intent ] ( fn_def | type_def | const_def | model_def
                | schedule_def | test_def | extern_def | mesh_def ) ;
intent        = "@intent" string ;

fn_def        = "fn" ident [ dim_params ] "(" [ params ] ")"
                "->" type [ effects ] { contract } block ;
dim_params    = "[" dim_param { "," dim_param } "]" ;
dim_param     = ident ":" "dim" [ "where" dim_constraint { "," dim_constraint } ] ;
params        = param { "," param } ;
param         = [ "own" ] ident ":" type [ "=" literal ] ;
effects       = "!" ( "pure" | "{" effect { "," effect } "}" ) ;
effect        = qual_name ;

contract      = ( "requires" | "ensures" ) bool_expr
              | "tolerance" tol_spec ;
tol_spec      = "(" "rel" "=" float "," "abs" "=" float ")" [ "vs" qual_name ] ;

block         = "{" { stmt } "}" ;
stmt          = let_stmt | return_stmt | expr_stmt | assert_stmt ;
let_stmt      = "let" pattern [ ":" type ] "=" expr ;
pattern       = ident | "(" ident { "," ident } ")" ;
return_stmt   = "return" expr ;
assert_stmt   = "assert" bool_expr [ "," string ] ;
expr_stmt     = expr ;

expr          = if_expr | loop_expr | lambda | binary ;
if_expr       = "if" expr block "else" ( block | if_expr ) ;
loop_expr     = "loop" ident "in" range "carry" "(" carry { "," carry } ")" block ;
carry         = ident [ ":" type ] "=" expr ;
range         = dim_expr ".." dim_expr ;
lambda        = "|" [ params ] "|" ( expr | block ) ;

binary        = unary { binop unary } ;
binop         = "+" | "-" | "*" | "/" | "@" | "**" | "==" | "!=" | "<" | "<="
              | ">" | ">=" | "and" | "or" ;
unary         = [ "-" | "not" ] postfix ;
postfix       = primary { call_suffix | index_suffix | member_suffix | cast_suffix } ;
call_suffix   = "(" [ args ] ")" ;
args          = arg { "," arg } ;
arg           = [ ident "=" ] expr ;
index_suffix  = "[" slice { "," slice } "]" ;
slice         = expr | [ expr ] ":" [ expr ] [ ":" expr ] | "..." ;
member_suffix = "." ident ;
cast_suffix   = "." dtype ;                     (* explicit conversion, e.g. x.f32 *)
primary       = ident | literal | "(" expr { "," expr } ")" | "#" hash ;

type          = scalar_type | tensor_type | tuple_type | record_ref | fn_type
              | cap_type | key_type | state_type ;
scalar_type   = dtype ;
tensor_type   = "Tensor" "[" [ dims ] ";" dtype { ";" tensor_attr } "]" ;
dims          = dim_expr { "," dim_expr } ;
dim_expr      = dim_term { ( "+" | "-" ) dim_term } ;
dim_term      = dim_atom { ( "*" | "/" ) dim_atom } ;
dim_atom      = int | ident | "(" dim_expr ")" | "*" ;   (* "*" = dynamic *)
tensor_attr   = ident "=" attr_value ;
attr_value    = ident | int | float | "(" attr_value { "," attr_value } ")" ;
tuple_type    = "(" type { "," type } ")" ;
fn_type       = "Fn" "(" [ type { "," type } ] ")" "->" type [ effects ] ;
cap_type      = "Cap" "[" qual_name { "," tensor_attr } "]" ;
key_type      = "Key" ;
state_type    = "State" "[" type "]" ;
record_ref    = qual_name [ "[" dims "]" ] ;

type_def      = "record" ident [ dim_params ] "{" field { "," field } "}" ;
field         = ident ":" type ;
const_def     = "const" ident ":" type "=" expr ;

dtype         = "bool" | "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
              | "f8e4m3" | "f8e5m2" | "f16" | "bf16" | "f32" | "f64"
              | quant_type ;
quant_type    = "q" "[" ( "int4" | "int8" | "ternary" | "nf4" | "fp4" ) { "," tensor_attr } "]" ;

dim_constraint = dim_expr ( "==" | "<=" | ">=" | "<" | ">" ) dim_expr
               | dim_expr "%" int "==" int ;

(* model_def, schedule_def, mesh_def, test_def, extern_def are defined in Chapters 10-13, 16 *)
```

**AXL-SYN-001 (MUST)** — Conforming parsers MUST accept every program generated by the canonical projector.

**AXL-SYN-002 (MUST)** — Operator precedence, highest to lowest: postfix; unary; `**` (right-assoc); `@` (matmul); `*` `/`; `+` `-`; comparisons; `not`; `and`; `or`.

**AXL-SYN-003 (MUST)** — There is no statement-level mutation. `let` bindings are immutable. Rebinding the same name in the same block MUST produce `E-SYN-0003`.

**AXL-SYN-004 (MUST)** — Every `if` expression MUST have an `else` branch.

### 4.2 A complete small example

```axl
module axl.examples.mlp @v0

import axl.std.nn as nn

@intent "Two-layer MLP with SiLU activation."
fn mlp[B: dim, D: dim, H: dim where H % 8 == 0](
    x:  Tensor[B, D; bf16],
    w1: Tensor[D, H; bf16],
    w2: Tensor[H, D; bf16]
) -> Tensor[B, D; bf16]
    ensures shape(result) == shape(x)
{
    let h = nn.silu(x @ w1)
    return h @ w2
}
```

### Open questions & known weaknesses

- **OQ-SYN-1**: Lambdas capturing tensors complicate schedule application and sharding; should lambdas be restricted to scalar/elementwise bodies?
- **OQ-SYN-2**: The grammar has no pattern matching on records or tuples beyond flat destructuring. Is that sufficient?
- **OQ-SYN-3**: `@` for matmul conflicts with `@intent` and `@v0` visually (though not grammatically). Consider `⊗`/`mm(...)`.

---

## 5. Modules, names, and content addressing

**AXL-MOD-001 (MUST)** — Every definition (function, record, constant, model, schedule, test, extern) has a **semantic hash**: BLAKE3-256 over the deterministic CBOR encoding of its CT with `meta` removed and all global references replaced by their hashes.

**AXL-MOD-002 (MUST)** — Definitions reference each other by hash in the CT. Human names are aliases stored in a module's **namespace table** (`name → hash`).

**AXL-MOD-003 (MUST)** — A definition is immutable once hashed. "Editing" a definition creates a new hash; namespace tables are updated to point to it.

**AXL-MOD-004 (MUST)** — Imports MAY pin a hash (`import axl.std.nn @3fa9c2`). Unpinned imports MUST be resolved and recorded as pinned in the build lock (`axl.lock`).

**AXL-MOD-005 (MUST)** — Two definitions with identical semantic hashes MUST be treated as the same definition by all tooling (compilation caches, autotuning caches, test results).

**AXL-MOD-006 (SHOULD)** — Tooling SHOULD warn (`W-MOD-0006`) when a namespace update changes the hash of a definition that has downstream dependents, listing affected hashes.

**AXL-MOD-007 (MUST)** — Cyclic references between definitions MUST be expressed through explicit recursion groups (`group { … }`) hashed as a unit.

### Open questions & known weaknesses

- **OQ-MOD-1**: Content addressing makes "patching a bug in the standard library" require re-hashing all dependents. Is a sanctioned "hash redirect" mechanism needed for security fixes?
- **OQ-MOD-2**: Hashing excludes `meta`, so two functions differing only in `@intent` are identical. Is that desirable when intents are used for model training data?

---

## 6. Type system

### 6.1 Overview

AXL is statically typed with:

- **Scalar dtypes** (6.2), including quantized types.
- **Tensor types** parameterized by dimensions, dtype, and attributes (6.3).
- **Dimension polymorphism** with symbolic dimensions and constraints (6.5).
- **Refinement attributes** for value range, encoding, device, layout, and sharding (6.6).
- **Linear ownership** for in-place updates (6.8).
- **Records, tuples, function types, capability types, keys, and state types**.

### 6.2 Scalar dtypes

| Family | Types | Notes |
|---|---|---|
| Boolean | `bool` | |
| Signed int | `i8` `i16` `i32` `i64` | |
| Unsigned int | `u8` `u16` `u32` `u64` | |
| Float | `f8e4m3` `f8e5m2` `f16` `bf16` `f32` `f64` | IEEE-754 / OCP FP8 semantics |
| Quantized | `q[int4, …]` `q[int8, …]` `q[nf4, …]` `q[fp4, …]` `q[ternary, …]` | Storage types; see 6.7 |

**AXL-TYPE-001 (MUST)** — Arithmetic operators are defined only on numeric dtypes (ints and floats). Quantized dtypes are not arithmetic types (6.7).

### 6.3 Tensor types

```axl
Tensor[d1, d2, …, dn; dtype; attr1 = v1; attr2 = v2]
```

- `n = 0` denotes a 0-d tensor; scalars `f32` and `Tensor[; f32]` are distinct types with an explicit conversion.
- Each `di` is a **dimension expression** (6.5).

**AXL-TYPE-010 (MUST)** — Two tensor types are equal iff they have the same rank, provably equal dimensions (under Δ), equal dtype, and equal attributes (with defaults filled in).

**AXL-TYPE-011 (MUST)** — Default attributes: `layout = row_major`, `device = any`, `shard = replicated`, `range = unbounded`, `encoding = none`.

### 6.4 No implicit conversion

**AXL-TYPE-020 (MUST)** — Binary operators require both operands to have identical dtypes. Mixed-dtype expressions MUST be rejected with `E-TYPE-0020`, and the diagnostic MUST suggest explicit casts.

**AXL-TYPE-021 (MUST)** — Explicit conversion uses the cast suffix `x.f32` or `cast(x, f32, rounding = nearest_even)`. Narrowing casts (e.g. `f32 → bf16`, `f32 → i8`) MUST specify rounding when the default (`nearest_even`) is not desired, and integer narrowing MUST specify `overflow = (wrap | saturate | trap)`.

**AXL-TYPE-022 (MUST)** — Untyped numeric literals adopt the dtype of the other operand if they are exactly representable in it; otherwise `E-LEX-0011`.

Typing rule for addition:

```text
Γ;Δ ⊢ a : Tensor[S; t; A]    Γ;Δ ⊢ b : Tensor[S'; t; A']    t ∈ Numeric
Δ ⊢ broadcast(S, S') = S''    A ⊔ A' = A''
------------------------------------------------------------------------ (T-Add)
Γ;Δ ⊢ a + b : Tensor[S''; t; A'']
```

### 6.5 Dimensions

Dimension expressions:

| Form | Meaning |
|---|---|
| `128` | Static size |
| `N` | Symbolic dimension bound in `dim_params` |
| `N * 4`, `S / 2`, `H + 1` | Affine and exact-division expressions |
| `*` | Dynamic dimension (known only at runtime) |

**AXL-TYPE-030 (MUST)** — Division in dimension expressions is exact. The checker MUST prove divisibility from Δ (e.g. `where S % 2 == 0`) or reject with `E-TYPE-0030`.

**AXL-TYPE-031 (MUST)** — The dimension checker MUST decide equality and inequality for linear integer arithmetic over symbolic dimensions (Presburger fragment). Non-linear expressions (e.g. `N * M` compared with `K`) MUST be accepted only when provable by normalization or by an explicit `where` constraint.

**AXL-TYPE-032 (MUST)** — Dynamic dimensions `*` MUST NOT unify with any other dimension statically. Operations requiring equality with a `*` dimension MUST insert a runtime check, and the compiler MUST emit `W-TYPE-0032` noting the runtime check.

**AXL-TYPE-033 (SHOULD)** — Programs SHOULD prefer symbolic over dynamic dimensions. Symbolic dimensions enable compile-time checking and shape-specialized compilation with bucketing (Section 15.5).

Matrix multiplication typing:

```text
Γ;Δ ⊢ a : Tensor[P..., M, K; t; A]    Γ;Δ ⊢ b : Tensor[P'..., K', N; t; A']
Δ ⊢ K ≡ K'    Δ ⊢ broadcast(P, P') = P''    t ∈ Float ∪ Int
-------------------------------------------------------------------------- (T-MatMul)
Γ;Δ ⊢ a @ b : Tensor[P''..., M, N; acc(t); A ⊔ A']
```

where `acc(t)` is `t` unless the operation specifies `accumulate = f32` (Section 17.2).

### 6.6 Broadcasting

**AXL-TYPE-040 (MUST)** — Broadcasting aligns dimensions from the right. Two aligned dimensions are compatible iff they are provably equal, or one is the literal `1`.

**AXL-TYPE-041 (MUST)** — A symbolic dimension MUST NOT broadcast against a different symbolic dimension even if they might be equal at runtime. The program must add a `where` constraint or explicit `reshape`/`expand`.

**AXL-TYPE-042 (MAY)** — Tensors MAY use **named axes** via the attribute `axes = (batch, seq, model)`. Operations on named-axis tensors align by name rather than position; mixing named and positional alignment in one expression MUST be rejected (`E-TYPE-0042`).

### 6.7 Refinement attributes

| Attribute | Values | Checked rules |
|---|---|---|
| `range` | `(lo, hi)`, `unit`, `nonneg`, `prob` | Producers must establish; consumers may require (e.g. `log` requires `range = positive` or emits a contract obligation) |
| `encoding` | `srgb`, `linear_rgb`, `bgr`, `latent(scale = s)`, `token_ids(vocab = V)`, `none` | Mixing different encodings is a type error |
| `device` | `any`, `cpu`, `gpu`, `gpu(k)`, `npu`, `host_pinned` | Cross-device operations require explicit `transfer` |
| `layout` | `row_major`, `col_major`, `tiled(…)`, `nhwc`, `nchw` | Layout conversion requires explicit `relayout` in the program **or** may be chosen by the schedule (Chapter 10) if the attribute is `any` |
| `shard` | `replicated`, `(axis_or_underscore, …)` over a mesh | Chapter 11 |

**AXL-TYPE-050 (MUST)** — Operations on tensors with different `encoding` attributes MUST be rejected (`E-TYPE-0050`) unless the operation is declared as an encoding converter in the standard library (e.g. `srgb_to_linear`).

**AXL-TYPE-051 (MUST)** — A value with `range = (lo, hi)` MUST be produced either by an operation whose result range is provably within `(lo, hi)`, or by `clamp`, or by an explicit `assume_range` that creates a **runtime contract** (Chapter 12).

### 6.8 Quantized types

```axl
q[int4, group = 128, scale = f16, zero = none, axis = -1]
```

**AXL-TYPE-060 (MUST)** — Quantized tensors are storage types. Only operations explicitly declared quantization-aware in the standard library (e.g. `matmul_q`, `embedding_q`, `dequant`) accept them.

**AXL-TYPE-061 (MUST)** — `dequant(x)` returns the declared `scale` dtype by default, or a requested float dtype.

**AXL-TYPE-062 (MUST)** — Quantization parameters (`group`, `scale`, `zero`, `axis`) are part of the type; two quantized tensors with different parameters are different types.

**AXL-TYPE-063 (MUST)** — For a quantized tensor with `group = g` along `axis = a`, the size of dimension `a` MUST be provably divisible by `g`.

### 6.9 Records, tuples, functions

**AXL-TYPE-070 (MUST)** — Records are nominal (identified by their hash) and may be dimension-polymorphic: `record Linear[I: dim, O: dim] { w: Tensor[I, O; bf16], b: Tensor[O; bf16] }`.

**AXL-TYPE-071 (MUST)** — Function types include effects: `Fn(Tensor[N; f32]) -> Tensor[N; f32] ! pure`. A function with effects ε is a subtype of a function type with effects ε' iff ε ⊆ ε'.

### 6.10 Linear ownership and in-place updates

**AXL-TYPE-080 (MUST)** — A parameter marked `own` transfers ownership of the argument to the callee. After passing a value to an `own` parameter, the caller MUST NOT use it again (`E-TYPE-0080`).

**AXL-TYPE-081 (MUST)** — Owned buffers MAY be updated in place by the compiler (buffer donation). This is an optimization only; semantics remain purely functional.

**AXL-TYPE-082 (SHOULD)** — Large state values (KV caches, recurrent states, optimizer state) SHOULD be passed as `own` to enable in-place update.

### 6.11 Keys and randomness

**AXL-TYPE-090 (MUST)** — Randomness is pure and explicit: random functions take a `Key` and return values deterministically. `split(key, n)` returns `n` independent keys.

**AXL-TYPE-091 (MUST)** — A `Key` MUST NOT be used twice (linearity), preventing accidental correlated randomness (`E-TYPE-0091`).

### Open questions & known weaknesses

- **OQ-TYPE-1**: Presburger-complete dimension checking can be expensive; is a bounded solver with "unknown → require explicit constraint" sufficient?
- **OQ-TYPE-2**: Named axes (AXL-TYPE-042) are OPTIONAL; making them mandatory would remove more bugs but increase verbosity.
- **OQ-TYPE-3**: The `range` refinement can produce many proof obligations; a policy is needed for when they become runtime checks versus compile errors.
- **OQ-TYPE-4**: Quantized formats evolve quickly (new FP4/MX formats). Should `q[...]` be an open, extensible family defined by library declarations?
- **OQ-TYPE-5**: Linear `Key` usage conflicts with ergonomic patterns such as dropout inside loops; a `fold_in(key, i)` primitive is assumed but not yet specified.

---

## 7. Effects and capabilities

### 7.1 Effects

| Effect | Meaning |
|---|---|
| `pure` | No observable effects (default) |
| `io.read` | Reads from files or datasets |
| `io.write` | Writes to files |
| `net` | Network access |
| `clock` | Reads wall-clock or monotonic time |
| `log` | Emits logs, metrics, or traces |
| `device.alloc` | Explicit device memory management beyond compiler-managed buffers |
| `ffi` | Calls foreign code (Section 16.4) |
| `diverge` | May not terminate |

**AXL-EFF-001 (MUST)** — Every function's effect set MUST be declared or inferred and MUST be a superset of the union of the effect sets of everything it calls.

**AXL-EFF-002 (MUST)** — Inferred effects MUST be written into the CT; a definition's declared effect set is part of its hash.

**AXL-EFF-003 (MUST)** — Functions declared `! pure` (or with no effect annotation) MUST be rejected if their body performs any effect (`E-EFF-0003`).

**AXL-EFF-004 (MUST)** — `log` effects MUST NOT alter the results of computation; the compiler MAY reorder or drop log emissions in optimized builds only if `log` is declared `log.lossy`.

### 7.2 Capabilities

A capability is an unforgeable value granting authority for an effect over a specific resource.

```axl
fn load_shard(
    cap: Cap[io.read, path = "/data/train/*.axd"],
    idx: i64
) -> Tensor[*, 2048; i32; encoding = token_ids(vocab = 64000)] ! {io.read}
```

**AXL-EFF-010 (MUST)** — Any function with effect `io.read`, `io.write`, `net`, `clock`, `device.alloc`, or `ffi` MUST receive a corresponding `Cap[...]` parameter (directly or inside a record) whose descriptor covers every resource accessed.

**AXL-EFF-011 (MUST)** — Capabilities MUST NOT be constructible in AXL code. They are created only by the host runtime at program entry, based on a host-side policy.

**AXL-EFF-012 (MUST)** — Capabilities MAY be **attenuated** (narrowed) by code, e.g. `restrict(cap, path = "/data/train/shard_0*.axd")`, but MUST NOT be widened.

**AXL-EFF-013 (MUST)** — Every capability use MUST be recordable in an audit log by the runtime, including definition hash, resource, and timestamp.

**AXL-EFF-014 (SHOULD)** — Capability descriptors SHOULD include quotas (`max_bytes`, `max_requests`, `max_seconds`) enforced by the runtime.

### 7.3 Data provenance

**AXL-EFF-020 (MUST)** — Datasets read via `io.read` MUST carry provenance attributes on their element types: `provenance = (source, license, pii_status)`.

**AXL-EFF-021 (MUST)** — Training entry points MAY declare provenance requirements (e.g. `requires provenance.license in {owned, cc_by, apache2}`); the checker MUST reject data flows that cannot satisfy them (`E-EFF-0021`).

### Open questions & known weaknesses

- **OQ-EFF-1**: Provenance attributes are only as trustworthy as the host that assigns them; AXL can enforce tags but cannot verify their truth.
- **OQ-EFF-2**: Effect polymorphism (functions generic over effects, e.g. a `map` that preserves the callee's effects) is not yet specified.
- **OQ-EFF-3**: Should `log` be pure-with-side-channel (like tracing) rather than an effect, to avoid effect annotations propagating everywhere in training code?

---

## 8. Functions, expressions, and control flow

### 8.1 Functions

**AXL-FN-001 (MUST)** — Functions are first-class values with types as in Section 6.9.

**AXL-FN-002 (MUST)** — Parameters with default values MUST have literal or constant defaults (no computed defaults).

**AXL-FN-003 (MUST)** — Function bodies consist of immutable `let` bindings ending in a `return`. The last statement of a block MUST be `return` or an expression of the block's type.

### 8.2 Conditionals

**AXL-FN-010 (MUST)** — `if c { a } else { b }` requires `c : bool` (scalar) and both branches of identical type.

**AXL-FN-011 (MUST)** — Elementwise selection on tensors uses `select(mask, a, b)`, not `if`.

**AXL-FN-012 (SHOULD)** — The compiler SHOULD lower data-dependent scalar `if` to conditional execution and MAY lower it to `select` when both branches are cheap and pure.

### 8.3 Loops

```axl
loop i in 0..L carry (h = x, acc: f32 = 0.0) {
    let h2 = layer(params.layers[i], h)
    return (h2, acc + norm(h2))
}
```

**AXL-FN-020 (MUST)** — `loop` is a structured scan: the range bounds are dimension expressions; carries have fixed types across iterations; the body returns the next carry tuple. The loop expression evaluates to the final carry.

**AXL-FN-021 (MUST)** — Loops with static or symbolic bounds are total. Unbounded iteration requires `while_loop(cond, body, init)` and the `diverge` effect, unless the call supplies `max_iters = n`, in which case it is total.

**AXL-FN-022 (MUST)** — General recursion requires the `diverge` effect unless the checker proves structural termination on a dimension argument.

**AXL-FN-023 (MAY)** — `loop` MAY specify `collect = (y)` to stack per-iteration outputs into a tensor with leading dimension `L`.

### 8.4 Vectorization

**AXL-FN-030 (MUST)** — `vmap(f, axis = k)` lifts `f` over a new leading (or specified) dimension. Its type rule adds the mapped dimension to all mapped inputs and outputs.

### 8.5 Assertions

**AXL-FN-040 (MUST)** — `assert expr` statements are contracts (Chapter 12) and follow contract checking modes; they MUST NOT have effects.

### Open questions & known weaknesses

- **OQ-FN-1**: Early exit (`break`) in loops is not supported; is `while_loop` sufficient for beam search, speculative decoding acceptance loops, and similar algorithms?
- **OQ-FN-2**: Ragged / variable-length batches (common in serving) are not first-class; they currently require padding plus masks or dynamic dimensions.

---

## 9. Automatic differentiation

### 9.1 Primitives

| Primitive | Type (simplified) | Meaning |
|---|---|---|
| `grad(f, wrt = k)` | `Fn(A…) -> f32` ⇒ `Fn(A…) -> A_k` | Gradient of a scalar-valued function with respect to argument `k` |
| `value_and_grad(f, wrt = k)` | ⇒ `Fn(A…) -> (f32, A_k)` | Value and gradient together |
| `vjp(f, x)` | ⇒ `(y, Fn(dy) -> dx)` | Reverse-mode vector–Jacobian product |
| `jvp(f, x, dx)` | ⇒ `(y, dy)` | Forward-mode Jacobian–vector product |
| `stop_grad(x)` | `T -> T` | Identity in value; zero gradient |
| `custom_vjp(f, fwd, bwd)` | | User-defined backward rule |

**AXL-AD-001 (MUST)** — Differentiation is a compile-time program transformation over the CT. The result is an ordinary AXL function with its own hash.

**AXL-AD-002 (MUST)** — Only float dtypes are differentiable. Gradients with respect to integer, boolean, quantized, `Key`, or `Cap` values MUST be rejected (`E-AD-0002`). Records containing such fields are differentiated field-wise; non-differentiable fields receive the unit tangent type `Zero`.

**AXL-AD-003 (MUST)** — `grad` requires the differentiated output to be a 0-d float tensor or float scalar.

**AXL-AD-004 (MUST)** — Functions with effects other than `pure` and `log` MUST NOT be differentiated (`E-AD-0004`).

**AXL-AD-005 (MUST)** — `custom_vjp` declarations MUST be accompanied by a gradient-check test (Section 12.4) comparing against finite differences or the automatic rule; the compiler MUST emit `W-AD-0005` if none exists.

**AXL-AD-006 (MUST)** — Gradient dtypes equal primal dtypes unless the program specifies `grad_dtype = f32` (e.g. for bf16 weights with f32 gradient accumulation).

### 9.2 Interaction with schedules and precision

**AXL-AD-010 (MUST)** — Rematerialization (recompute versus store activations) is a schedule decision (Section 10.3), never a semantic one.

**AXL-AD-011 (SHOULD)** — The standard library SHOULD supply numerically stable backward rules for softmax, log-sum-exp, norms, and attention.

### Open questions & known weaknesses

- **OQ-AD-1**: Higher-order derivatives through `custom_vjp` are undefined unless `bwd` is itself differentiable; this should be specified.
- **OQ-AD-2**: Straight-through estimators for quantization-aware training need a standard pattern (currently expressible with `custom_vjp`, but error-prone).

---

## 10. Schedules

### 10.1 Separation of algorithm and schedule

A **schedule** describes *how* a function is executed without changing *what* it computes.

```axl
schedule mlp for target gpu.sm90 {
    fuse silu into matmul(x @ w1) as epilogue
    tile B by 128, H by 256
    accumulate f32
    vectorize H by 8
    remat none
}
```

**AXL-SCHED-001 (MUST)** — A schedule is a separate definition referencing a function hash and a target. It has its own hash. Changing a schedule MUST NOT change the function's hash.

**AXL-SCHED-002 (MUST)** — Applying a schedule MUST preserve semantics exactly, except where the schedule changes floating-point association or accumulation, in which case the function's `tolerance` contract (Section 12.3) MUST be satisfied. If the function declares no tolerance, schedules altering association MUST be rejected (`E-SCHED-0002`).

**AXL-SCHED-003 (MUST)** — Functions without a schedule for the current target MUST be compiled with a default schedule chosen by the compiler.

### 10.2 Schedule primitives

| Primitive | Effect |
|---|---|
| `fuse a into b [as prologue/epilogue]` | Combine operations into one kernel |
| `tile D by n` | Block a dimension |
| `split D by n into (Do, Di)` | Split a loop dimension |
| `reorder (D1, D2, …)` | Loop order |
| `vectorize D by n` | SIMD/vector lanes |
| `unroll D [by n]` | Loop unrolling |
| `parallel D over (threads/blocks/warps)` | Map to hardware parallelism |
| `place x in (registers/shared/global/host)` | Memory placement |
| `layout x as L` | Choose layout for tensors with `layout = any` |
| `accumulate dtype` | Accumulator precision for reductions |
| `remat (none/all/selective(policy))` | Activation rematerialization |
| `use_kernel #hash` | Bind an extern kernel with matching type (Section 16.4) |
| `search { … }` | Declare a tunable search space (Section 10.4) |

**AXL-SCHED-010 (MUST)** — Schedule primitives MUST be checked for legality: tile sizes MUST divide dimensions or the schedule MUST specify a remainder policy (`pad`, `mask`, `peel`).

**AXL-SCHED-011 (MUST)** — `accumulate` MUST NOT reduce precision below the function's declared minimum (`requires accum >= f32` style contract) when such a contract exists.

### 10.3 Rematerialization and memory

**AXL-SCHED-020 (MUST)** — `remat` decisions apply only to differentiated programs and MUST NOT change gradient values beyond tolerance.

**AXL-SCHED-021 (SHOULD)** — The compiler SHOULD report peak memory per schedule in its build report (Section 15.6).

### 10.4 Autotuning

```axl
schedule attention for target gpu.* {
    search {
        tile Q by {64, 128, 256}
        tile K by {64, 128}
        stages in {2, 3, 4}
    } objective latency budget 120s
}
```

**AXL-SCHED-030 (MUST)** — Search results MUST be cached keyed by `(function hash, schedule hash, target descriptor, shape bucket)`.

**AXL-SCHED-031 (MUST)** — Each candidate selected by search MUST pass the function's tolerance contract on a validation input before being cached as valid.

**AXL-SCHED-032 (SHOULD)** — AI agents SHOULD modify schedules rather than functions when optimizing performance.

### Open questions & known weaknesses

- **OQ-SCHED-1**: Cross-function fusion (e.g. fusing the end of layer *i* with the start of layer *i+1*) requires schedules over call graphs; scope is not yet defined.
- **OQ-SCHED-2**: Target descriptors (`gpu.sm90`, `npu.*`) need a formal taxonomy.
- **OQ-SCHED-3**: Validating tolerance on one validation input is weak evidence; a statistical validation policy may be needed.

---

## 11. Parallelism and sharding

### 11.1 Meshes

```axl
mesh Train8x2 { data = 8, tensor = 2 }
```

**AXL-PAR-001 (MUST)** — A mesh is a named, logical grid of devices with named axes. Physical device assignment is provided by the host runtime.

### 11.2 Sharding annotations

```axl
w1: Tensor[D, H; bf16; shard = (_, tensor)]       // H split across 'tensor'
x:  Tensor[B, D; bf16; shard = (data, _)]         // batch split across 'data'
```

**AXL-PAR-010 (MUST)** — `shard = (a1, …, an)` assigns each tensor dimension either a mesh axis or `_` (not sharded). Each mesh axis MUST appear at most once per tensor.

**AXL-PAR-011 (MUST)** — A sharded dimension's size MUST be provably divisible by the mesh axis size, or the annotation MUST specify `pad`.

**AXL-PAR-012 (MUST)** — Sharding is semantic-preserving: a program's results MUST be identical (within tolerance) regardless of sharding annotations.

**AXL-PAR-013 (MUST)** — The compiler MUST insert required collectives (all-reduce, all-gather, reduce-scatter, all-to-all) automatically and MUST report them in the build report.

**AXL-PAR-014 (MAY)** — Programs MAY call explicit collectives (`all_reduce(x, axis = data)`) inside `shard_map` regions for manual control.

### 11.3 Pipeline parallelism

**AXL-PAR-020 (SHOULD)** — Pipeline stages SHOULD be expressed by annotating `loop` iterations or model blocks with `stage = k`, with the micro-batch schedule (`1f1b`, `interleaved`, `gpipe`) chosen in the schedule definition.

### Open questions & known weaknesses

- **OQ-PAR-1**: Expert parallelism for MoE (token routing with capacity limits) involves data-dependent communication; it is not yet expressible without `shard_map`.
- **OQ-PAR-2**: Fault tolerance (device loss during training) is a runtime concern but may need language-level checkpoint semantics.

---

## 12. Contracts and tests

### 12.1 Contract forms

| Form | Where | Meaning |
|---|---|---|
| `requires P` | Function header | Precondition on inputs |
| `ensures P` | Function header | Postcondition on `result` |
| `assert P` | Body | Intermediate condition |
| `tolerance (rel, abs) [vs ref]` | Function header | Numerical tolerance vs. a reference function (or vs. the unscheduled program) |
| `invariant P` | Model or loop | Holds before and after every iteration/step |

**AXL-CON-001 (MUST)** — Contract expressions MUST be pure and MUST NOT allocate tensors larger than their arguments.

### 12.2 Checking modes

| Mode | Behaviour |
|---|---|
| `static` | Proven at compile time; failure is a compile error |
| `compile_eval` | Evaluated at compile time on constants |
| `runtime` | Checked at runtime; failure raises a structured error |
| `sampled(p)` | Checked at runtime with probability `p` per call |
| `off` | Not checked (release builds); still documented |

**AXL-CON-010 (MUST)** — The compiler MUST attempt `static` checking first and MUST report, per contract, the mode actually used.

**AXL-CON-011 (MUST)** — Shape, dtype, dimension and effect contracts MUST be `static`.

**AXL-CON-012 (MUST)** — Release builds MAY set value contracts to `off` only by explicit build flag; the build report MUST list every disabled contract.

### 12.3 Numerical tolerance

**AXL-CON-020 (MUST)** — A tolerance contract `tolerance (rel = r, abs = a) vs ref` is satisfied on input `x` iff for all elements `|f(x) - ref(x)| <= a + r * |ref(x)|`.

**AXL-CON-021 (MUST)** — Without `vs ref`, the reference is the function evaluated by the reference interpreter (Section 15.3) in `f64` where possible.

**AXL-CON-022 (SHOULD)** — Training-relevant contracts SHOULD include finiteness checks (`ensures is_finite(result)`) on losses and gradients.

### 12.4 Tests

```axl
test mlp_shapes {
    let k = Key(0)
    let x = random.normal(k, Tensor[4, 64; bf16])
    let y = mlp(x, init.w1(64, 256), init.w2(256, 64))
    assert shape(y) == (4, 64)
}

test property rms_norm_scale_invariant(x: Tensor[8, 128; f32], c: f32 where c > 0) {
    assert allclose(rms_norm(x * c, ones(128)), rms_norm(x, ones(128)), rel = 1e-5)
}

test gradcheck my_custom_op samples 32 eps 1e-3 rel 1e-2
```

**AXL-CON-030 (MUST)** — Tests are definitions with hashes. Test results MUST be cached keyed by `(test hash, dependency hashes, target)`.

**AXL-CON-031 (MUST)** — Property tests MUST draw inputs from types and `where` constraints using a deterministic seeded generator; failures MUST report the minimized counterexample.

**AXL-CON-032 (MUST)** — `gradcheck` tests compare analytical gradients with central finite differences in `f64`.

### Open questions & known weaknesses

- **OQ-CON-1**: Element-wise tolerance is too strict for some operations (e.g. attention with near-zero probabilities); distribution-level metrics (KL divergence, top-k agreement) may be needed as built-in tolerance kinds.
- **OQ-CON-2**: Static checking of value-range contracts may require an abstract-interpretation engine whose precision is not yet specified.

---

## 13. Parameters, state, and models

### 13.1 Model declarations

```axl
model TinyLM[V: dim, D: dim, L: dim, H: dim where D % H == 0] {
    config {
        vocab: V, d_model: D, layers: L, heads: H,
        ffn: dim = D * 4,
        tie_embeddings: bool = true
    }
    params {
        embed:  Tensor[V, D; bf16]
        blocks: Block[D, H, ffn] × L
        norm:   Tensor[D; bf16]
        head:   Tensor[D, V; bf16] if not tie_embeddings
    }
    init(key: Key) -> Self.params { … }
    forward(p: Self.params, tokens: Tensor[B, S; i32; encoding = token_ids(vocab = V)])
        -> Tensor[B, S, V; f32] { … }

    contract param_count(Self) in [1.0e9, 1.4e9]
    invariant is_finite(p)
}
```

**AXL-STATE-001 (MUST)** — A model is a record of `config`, `params`, optional `buffers` and `states`, plus pure functions (`init`, `forward`, and any others). Models have no hidden mutable state.

**AXL-STATE-002 (MUST)** — Config fields are compile-time values. Contracts over config MUST be checked statically.

**AXL-STATE-003 (MUST)** — `× L` repetition declares a stacked parameter array with leading dimension `L`, iterable with `loop`.

**AXL-STATE-004 (MUST)** — Conditional parameters (`if not tie_embeddings`) MUST depend only on config values.

**AXL-STATE-005 (MUST)** — The compiler MUST be able to compute `param_count` and `param_bytes` statically and include them in the build report.

### 13.2 Runtime state (caches)

```axl
state KVCache[B: dim, S_max: dim, Hkv: dim, Dh: dim] {
    k:   Tensor[B, S_max, Hkv, Dh; bf16]
    v:   Tensor[B, S_max, Hkv, Dh; bf16]
    len: Tensor[B; i32]
}

fn decode_step(p: TinyLM.params, own cache: KVCache[...], tok: Tensor[B; i32])
    -> (Tensor[B, V; f32], KVCache[...])
```

**AXL-STATE-010 (MUST)** — Runtime states (KV caches, recurrent states, optimizer moments) are ordinary values passed in and returned. In-place updates are enabled by `own` (Section 6.10).

**AXL-STATE-011 (SHOULD)** — States SHOULD declare their memory footprint as a function of their dimensions so that serving runtimes can plan capacity.

### 13.3 Training steps

**AXL-STATE-020 (MUST)** — A training step is a pure function `(params, opt_state, batch, key) -> (params, opt_state, metrics)`. Optimizers are pure functions in the standard library (Section 17).

**AXL-STATE-021 (MUST)** — Checkpoints are serialized `(model hash, params, opt_state, step, key state, data cursor)` and MUST restore training bit-exactly in `strict` determinism mode (Section 15.4).

### Open questions & known weaknesses

- **OQ-STATE-1**: Paged KV caches (non-contiguous blocks) are a serving-runtime concept; should AXL offer a `PagedState` type or leave it to the runtime?
- **OQ-STATE-2**: Adapter (LoRA) composition over a base model is a very common pattern and may deserve first-class syntax (e.g. `adapter on TinyLM targets [...]`).

---

## 14. Diagnostics

### 14.1 Format

**AXL-DIAG-001 (MUST)** — Every diagnostic MUST be emitted as a JSON object conforming to this schema:

```json
{
  "code": "E-TYPE-0020",
  "severity": "error",
  "message": "Mixed dtypes in binary '+': bf16 and f32.",
  "requirement": "AXL-TYPE-020",
  "location": {
    "definition": "#3fa9c2d1e0b4",
    "node_path": [2, 0, 1],
    "hp_span": { "line": 14, "col": 17, "end_line": 14, "end_col": 29 }
  },
  "expected": { "dtype": "bf16" },
  "actual":   { "dtype": "f32" },
  "fixes": [
    { "description": "Cast right operand to bf16", "patch": { "node_path": [2, 0, 1, 1], "replace_with_hp": "y.bf16" } },
    { "description": "Cast left operand to f32",   "patch": { "node_path": [2, 0, 1, 0], "replace_with_hp": "x.f32" } }
  ],
  "related": []
}
```

**AXL-DIAG-002 (MUST)** — `location.node_path` MUST be a path in the CT; `hp_span` is OPTIONAL.

**AXL-DIAG-003 (MUST)** — Where a mechanical fix exists, the diagnostic MUST include at least one `fixes` entry with a patch applicable without human interpretation.

**AXL-DIAG-004 (MUST)** — Runtime failures (contract violations, NaN detection, device errors) MUST use the same schema, with `location` pointing to the CT node and an additional `runtime` object (step, device, input summary).

### 14.2 Code ranges

| Prefix | Area |
|---|---|
| `E/W-LEX-0xxx` | Lexical and literal errors |
| `E/W-SYN-0xxx` | Syntax |
| `E/W-MOD-0xxx` | Modules and hashing |
| `E/W-TYPE-0xxx` | Types and dimensions |
| `E/W-EFF-0xxx` | Effects, capabilities, provenance |
| `E/W-AD-0xxx` | Differentiation |
| `E/W-SCHED-0xxx` | Schedules |
| `E/W-PAR-0xxx` | Parallelism |
| `E/W-CON-0xxx` | Contracts and tests |
| `E/W-RT-0xxx` | Runtime |

**AXL-DIAG-010 (MUST)** — Diagnostic codes are stable and MUST NOT be reassigned.

### Open questions & known weaknesses

- **OQ-DIAG-1**: Should diagnostics include a model-oriented `explanation` field optimized for repair (e.g. minimal context needed), separate from the human `message`?

---

## 15. Compiler pipeline

### 15.1 Stages

```mermaid
flowchart TB
    A[TS or HP input] --> B[Decode / parse to CT]
    B --> C[Name resolution and hashing]
    C --> D[Type, dimension and effect checking]
    D --> E[Capability and provenance checking]
    E --> F[Static contract checking]
    F --> G[AD transformation]
    G --> H[AXL-HIR optimizations: CSE, DCE, algebraic simplification]
    H --> I[Schedule application and autotuning]
    I --> J[Sharding propagation and collective insertion]
    J --> K[Lowering to AXL-MIR]
    K --> L[Lowering to MLIR: StableHLO, linalg, gpu, vector dialects]
    L --> M[Backend codegen: CUDA, ROCm, Metal, CPU, NPU]
    M --> N[Artifact + build report]
```

**AXL-COMP-001 (MUST)** — Stages B–F MUST complete without errors before any code generation.

**AXL-COMP-002 (MUST)** — Every stage MUST be deterministic: identical inputs, compiler version, target, and flags MUST yield byte-identical artifacts.

### 15.2 Intermediate representations

| IR | Level | Contents |
|---|---|---|
| AXL-HIR | High | Typed CT after AD; tensor operations, loops, contracts |
| AXL-MIR | Mid | Scheduled loop nests, explicit buffers, collectives |
| MLIR | Low | StableHLO / linalg / gpu / vector dialects for backend reuse |

**AXL-COMP-010 (SHOULD)** — Implementations SHOULD target MLIR rather than custom backends.

### 15.3 Reference interpreter

**AXL-COMP-020 (MUST)** — Every conforming implementation at Level L1 or above (Section 18) MUST include a reference interpreter that executes the HIR without schedules, in `f64` where types permit (or exact dtype semantics otherwise). It is the semantic reference for tolerance contracts.

### 15.4 Determinism modes

| Mode | Guarantees |
|---|---|
| `strict` | Fixed reduction order, deterministic kernels, bit-identical results across runs on the same target |
| `reproducible` | Bit-identical across runs on the same target, possibly slower algorithms excluded from search |
| `fast` | Results within tolerance contracts; no bit-identity guarantee |

**AXL-COMP-030 (MUST)** — The determinism mode MUST be recorded in the build report and in checkpoints.

### 15.5 Shape specialization

**AXL-COMP-040 (MUST)** — Functions with symbolic dimensions MAY be compiled once generically or specialized per **shape bucket**. Bucket policies (e.g. powers of two for sequence lengths) are declared in the schedule.

**AXL-COMP-041 (SHOULD)** — The compiler SHOULD cache specializations keyed by `(function hash, schedule hash, target, bucket)`.

### 15.6 Build report

**AXL-COMP-050 (MUST)** — Each build MUST produce a machine-readable report including: definition hashes, target, determinism mode, parameter counts and bytes, peak memory estimates, inserted collectives, contract checking modes, disabled contracts, autotuning selections, and warnings.

### Open questions & known weaknesses

- **OQ-COMP-1**: Compile times for large models with many shape buckets may be significant; incremental compilation guarantees are not yet specified.
- **OQ-COMP-2**: `strict` determinism across *different* hardware targets is generally infeasible; the spec currently makes no cross-target guarantee.

---

## 16. Interoperability

### 16.1 Weight import and export

**AXL-INTEROP-001 (MUST)** — Implementations MUST support importing and exporting parameters in the safetensors format, using a declarative **mapping file** from external tensor names to AXL parameter paths, including transposition and dtype conversion rules.

```axl
mapping from hf "Qwen3_5ForConditionalGeneration" to MyModel {
    "model.embed_tokens.weight"                 -> params.embed
    "model.layers.{i}.mlp.up_proj.weight"       -> params.blocks[i].ffn.up    transpose
    "model.layers.{i}.input_layernorm.weight"   -> params.blocks[i].norm1
}
```

**AXL-INTEROP-002 (MUST)** — Import MUST fail (`E-INTEROP-0002`) if any mapped tensor's shape or dtype is incompatible with the target type, or if unmapped tensors remain without an explicit `ignore` rule.

**AXL-INTEROP-003 (SHOULD)** — Implementations SHOULD support export to: Hugging Face layout (`config.json` + safetensors), GGUF, ONNX, and StableHLO.

### 16.2 Config import

**AXL-INTEROP-010 (SHOULD)** — Importers SHOULD read external configuration files (e.g. `config.json`) into typed AXL `config` blocks so that config contracts are checked on import.

### 16.3 Parity testing

**AXL-INTEROP-020 (MUST)** — Every imported model MUST ship with a parity test suite comparing AXL outputs with the source framework on recorded inputs, using tolerance kinds from Section 12.3 (and, where specified, distribution-level metrics).

### 16.4 Foreign kernels and functions

```axl
extern kernel flash_attn_v3 #9c41e7
    (q: Tensor[B, S, H, 128; bf16], k: Tensor[B, S, Hkv, 128; bf16], v: Tensor[B, S, Hkv, 128; bf16])
    -> Tensor[B, S, H, 128; bf16] ! {ffi}
    where H % Hkv == 0
    reference nn.attention
    tolerance (rel = 2e-2, abs = 2e-3)
```

**AXL-INTEROP-030 (MUST)** — An `extern` declaration MUST specify a full AXL type signature, effects (including `ffi`), a binary artifact hash, and a pure AXL `reference` implementation.

**AXL-INTEROP-031 (MUST)** — Externs bound via `use_kernel` in schedules MUST pass the tolerance contract against their reference before use.

**AXL-INTEROP-032 (MUST)** — The `ffi` effect requires a `Cap[ffi, artifact = #hash]` capability granted by the host.

### 16.5 Host-language bridges

**AXL-INTEROP-040 (SHOULD)** — Implementations SHOULD provide a Python bridge to load compiled AXL artifacts, pass tensors (via DLPack), and grant capabilities from host policy.

### Open questions & known weaknesses

- **OQ-INTEROP-1**: Transpilers from PyTorch/JAX to AXL are essential for bootstrapping training data but are out of scope for the core spec; their correctness criteria should still be defined here.
- **OQ-INTEROP-2**: GGUF export of models whose architecture is unknown to llama.cpp is not possible without upstream runtime support.

---

## 17. Standard library (core)

The core standard library defines primitive operators, each with a dedicated token (AXL-LEX-002).

### 17.1 Module overview

| Module | Contents |
|---|---|
| `axl.std.math` | Elementwise arithmetic, `exp`, `log`, `rsqrt`, `tanh`, `erf`, comparisons, `select`, `clamp` |
| `axl.std.tensor` | `reshape`, `transpose`, `expand`, `concat`, `split`, `slice`, `gather`, `scatter`, `pad`, `cast`, `transfer`, `relayout` |
| `axl.std.reduce` | `sum`, `mean`, `max`, `min`, `logsumexp`, `argmax`, `topk`, `cumsum` |
| `axl.std.linalg` | `matmul`, `einsum`, `batched_matmul`, `matmul_q` |
| `axl.std.nn` | `linear`, `conv1d/2d`, `rmsnorm`, `layernorm`, `groupnorm`, `silu`, `gelu`, `softmax`, `attention`, `rope`, `embedding`, `dropout` |
| `axl.std.random` | `Key`, `split`, `fold_in`, `uniform`, `normal`, `bernoulli`, `categorical` |
| `axl.std.quant` | `quantize`, `dequant`, `fake_quant` (QAT), calibration observers |
| `axl.std.optim` | `sgd`, `adamw`, `lion`, LR schedules (`cosine`, `wsd`, `linear_warmup`), gradient clipping |
| `axl.std.loss` | `cross_entropy`, `mse`, `kl_div`, `z_loss` |
| `axl.std.data` | Dataset types with provenance, sharded readers (capability-gated), batching, bucketing |
| `axl.std.metrics` | Accuracy, perplexity, numeric health (NaN/Inf counters, norms) |
| `axl.std.collective` | `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `shard_map` |

### 17.2 Requirements

**AXL-STD-001 (MUST)** — Every standard-library operator MUST have: a type signature with dimension rules, effect set, a reference implementation, a gradient rule (if differentiable), and a declared numerical stability note.

**AXL-STD-002 (MUST)** — `matmul`, `einsum`, and reductions MUST accept `accumulate = dtype`; the default accumulator for `bf16`/`f16`/`f8` inputs MUST be `f32`.

**AXL-STD-003 (MUST)** — `softmax` and `logsumexp` reference implementations MUST be max-subtracted (numerically stable).

**AXL-STD-004 (MUST)** — `attention` MUST take explicit mask and scale arguments, support grouped-query layouts with `where Hq % Hkv == 0`, and define its behaviour for fully masked rows.

**AXL-STD-005 (SHOULD)** — The standard library SHOULD be versioned independently of the core language with semantic versioning and hash-pinned releases.

### Open questions & known weaknesses

- **OQ-STD-1**: Should newer layer types (linear attention, gated delta rules, state-space scans) be core primitives or library compositions of `loop`? Core status enables dedicated tokens and kernels; library status keeps the core small.
- **OQ-STD-2**: Image-specific operators (resampling, colour-space conversion, VAE-related scaling) are deferred to the image module but some may belong in core.

---

## 18. Conformance and versioning

### 18.1 Conformance levels

| Level | Name | Required capabilities |
|---|---|---|
| L0 | Representation | CT, TS, HP round-trip; hashing; type, dimension, effect checking; diagnostics |
| L1 | Reference execution | L0 + reference interpreter; contracts in `runtime` mode; AD; tests |
| L2 | Optimizing compiler | L1 + schedules, autotuning, MLIR lowering, at least one accelerator backend, build reports |
| L3 | Distributed | L2 + meshes, sharding, collectives, pipeline parallelism, deterministic checkpoints |

**AXL-CONF-001 (MUST)** — Implementations MUST declare their conformance level and pass the corresponding public conformance test suite.

**AXL-CONF-002 (MUST)** — Conformance tests are AXL `test` definitions identified by hash and published per specification version.

### 18.2 Versioning

**AXL-CONF-010 (MUST)** — The specification uses semantic versioning. Before 1.0, minor versions MAY introduce breaking changes.

**AXL-CONF-011 (MUST)** — Modules MUST declare the specification version they target (`module x @v0` maps to spec `0.x`).

**AXL-CONF-012 (MUST)** — Experimental features MUST be enabled per module with `feature <name>` declarations and MUST be marked as such in the CT.

**AXL-CONF-013 (MUST)** — Token vocabulary versions (AXL-LEX-003) MUST be backward compatible within a major version: existing token IDs MUST NOT change meaning.

### Open questions & known weaknesses

- **OQ-CONF-1**: A governance model (who approves changes to requirement IDs and vocabulary) is undefined.

---

## Appendix A — Complete example: model, training step, schedule, and test

```axl
module axl.examples.tiny_train @v0

import axl.std.nn as nn
import axl.std.loss as loss
import axl.std.optim as optim
import axl.std.data as data
import axl.std.random as random

record Block[D: dim, F: dim] {
    norm: Tensor[D; bf16],
    up:   Tensor[D, F; bf16],
    gate: Tensor[D, F; bf16],
    down: Tensor[F, D; bf16]
}

@intent "Pre-norm SwiGLU feed-forward residual block."
fn block[B: dim, S: dim, D: dim, F: dim](
    p: Block[D, F],
    x: Tensor[B, S, D; bf16]
) -> Tensor[B, S, D; bf16]
    tolerance (rel = 1e-2, abs = 1e-3)
{
    let h = nn.rmsnorm(x, p.norm, eps = 1e-6)
    let u = nn.silu(h @ p.gate) * (h @ p.up)
    return x + u @ p.down
}

model TinyFF[V: dim, D: dim, L: dim] {
    config { vocab: V, d_model: D, layers: L, ffn: dim = D * 4 }
    params {
        embed:  Tensor[V, D; bf16]
        blocks: Block[D, D * 4] × L
        norm:   Tensor[D; bf16]
    }
    forward(p: Self.params, tokens: Tensor[B, S; i32; encoding = token_ids(vocab = V)])
        -> Tensor[B, S, V; f32]
    {
        let x0 = nn.embedding(p.embed, tokens)
        let x  = loop i in 0..L carry (h = x0) { return block(p.blocks[i], h) }
        let xn = nn.rmsnorm(x, p.norm, eps = 1e-6)
        return matmul(xn, transpose(p.embed), accumulate = f32).f32   // tied head
    }
    contract param_count(Self) <= 2.0e8
}

@intent "One AdamW training step with next-token cross-entropy."
fn train_step[B: dim, S: dim](
    own p:   TinyFF.params,
    own opt: optim.AdamWState[TinyFF.params],
    batch:   Tensor[B, S + 1; i32; encoding = token_ids(vocab = 32000)],
    lr:      f32
) -> (TinyFF.params, optim.AdamWState[TinyFF.params], f32)
    ensures is_finite(result.2)
{
    let inputs  = batch[:, 0:S]
    let targets = batch[:, 1:S + 1]
    let lossfn  = |q: TinyFF.params| loss.cross_entropy(TinyFF.forward(q, inputs), targets)
    let (l, g)  = value_and_grad(lossfn, wrt = 0)(p)
    let g2      = optim.clip_global_norm(g, max_norm = 1.0)
    let (p2, o2) = optim.adamw(p, opt, g2, lr = lr, betas = (0.9, 0.95), weight_decay = 0.1)
    return (p2, o2, l)
}

schedule block for target gpu.sm90 {
    fuse rmsnorm into matmul(h @ gate) as prologue
    fuse silu, mul into matmul(h @ up) as epilogue
    accumulate f32
    search { tile S by {64, 128}, tile F by {128, 256} } objective latency budget 60s
}

test train_step_reduces_loss {
    let k = random.Key(42)
    let (p, opt) = TinyFF[32000, 256, 2].init_with_opt(k)
    let batch = random.randint(random.fold_in(k, 1), Tensor[8, 65; i32], 0, 32000)
    let (p1, o1, l0) = train_step(p, opt, batch, 1e-3)
    let (p2, o2, l1) = train_step(p1, o1, batch, 1e-3)
    assert l1 < l0, "loss should decrease on a repeated batch"
}
```

## Appendix B — Glossary

| Term | Definition |
|---|---|
| Canonical Tree (CT) | The single source-of-truth representation of an AXL program |
| Token Stream (TS) | Model-vocabulary-aligned serialization of the CT |
| Human Projection (HP) | Lossless, canonically formatted text view of the CT |
| Semantic hash | BLAKE3-256 over the CT without metadata |
| Dimension expression | Static, symbolic, affine, or dynamic size of a tensor axis |
| Capability | Unforgeable host-granted value authorizing an effect over a resource |
| Schedule | Execution strategy for a function, separate from its semantics |
| Contract | Machine-checkable condition (`requires`, `ensures`, `assert`, `tolerance`, `invariant`) |
| Shape bucket | Range of concrete shapes sharing one compiled specialization |
| Build report | Machine-readable summary of a compilation |

## Appendix C — Guidance for reviewers and editing models

When proposing changes, please:

1. Reference requirement IDs (`AXL-<AREA>-<NNN>`) and open-question IDs (`OQ-<AREA>-<N>`).
2. Classify each proposal as **add**, **modify**, **withdraw**, or **clarify**.
3. State the motivating failure mode (what bug, inefficiency, or ambiguity it addresses).
4. Note interactions with other chapters (e.g. a type-system change affecting schedules or AD).
5. Keep new requirements testable: each MUST-level requirement should be checkable by a conformance test.
