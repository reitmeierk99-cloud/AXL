# AXL 0.2 — AI eXecution Language

**Integrated language specification and implementation blueprint · 18 November 2026 · Proposed draft**

AXL is a programming language for an AI that designs, trains, evaluates, and deploys other AI models. The AI reads a typed program, proposes edits, asks what will change, and executes experiments using authority granted by a host. A human can read the same program and inspect the exact change, the reason the agent gave, the tests that ran, and the evidence for a decision.

This document supersedes the **design** of the 0.1.0 draft for purposes of this proposal. It incorporates the core specification, *AXL Proposed Improvements*, *AXL Proposals for AI-Driven Model Design*, and the subsequent design review. Version 0.2 identifies a proposed specification. Appendix A contains an executable bootstrap for a small, explicitly identified subset. The conformance levels below describe what a full implementation must demonstrate. Speed, token savings, and improved model quality are targets for measurement.

**Reading guide.** Start with §§1–4 for the language and editing protocol, §§5–9 for execution and interoperability, and §§10–11 for AI-driven model design. §§12–14 provide a worked end-to-end case, a build sequence, and acceptance tests. Appendix A can be run independently.

| Area | Design question |
|---|---|
| [Contract](#axl-1) · [Representation](#axl-2) · [Editing](#axl-3) · [Syntax](#axl-4) | How can a model edit a program and a person review exactly the same change? |
| [Types](#axl-5) · [Authority and randomness](#axl-6) · [Derivatives and evidence](#axl-7) | What can be established before execution, and what must be tested? |
| [Models and checkpoints](#axl-8) · [Compilation and targets](#axl-9) | Which weights change, what runs on the device, and what is needed to replay or export it? |
| [Architecture search](#axl-10) · [Experiments](#axl-11) | Which changes can an agent try, and what conclusions do the results support? |
| [Worked designs](#axl-12) · [Build sequence](#axl-13) · [Acceptance](#axl-14) · [Runnable interpreter](#axl-code) | What is the first useful system, and how do we know it works? |

<a id="axl-1"></a>

## 1. Language contract

### 1.1 One program, two interfaces

The **Canonical Tree** (CT) defines the program. Its ordered syntax nodes plus resolved value references describe a computation graph. A graph editor presents the references and dependencies directly. The **Token Stream** (TS) serializes the tree for machines, and the **Human Projection** (HP) renders it as parseable text. A compatible model may use a dedicated AXL vocabulary or a typed editing interface. Human-authored corrections pass through the same parser, checker, and transaction rules as agent-authored changes.

A program graph records operations and dependencies. Trained weights, run manifests, validation evidence, and host permissions have separate identities. A review view joins them by recorded identifiers. Two runs of the same source can therefore have different weights, different evidence, and different permission histories.

### 1.2 Responsibility and trust

| Component | Owns | Observable output |
|---|---|---|
| Language front end | Canonicalization, symbol resolution, type/effect checking, stable diagnostics, edits and projections | Program identity, human-readable change, obligations and diagnostics |
| Reference executor | Declared numerical semantics, reference gradients, tests | Expected outputs, counterexamples and scoped evidence |
| Optimizing backend | Scheduling, kernel selection, allocation, device code | Build identity, target requirements, estimates and measured parity results |
| Experiment host | Dataset access, split assignment, actual budget enforcement, durable trial state, final evaluation | Run manifest, access record, measured consumption, evaluation results |
| Authoring agent | Design hypothesis, candidate graph, proposed remediation, interpretation | Reviewable proposal linked to results |
| Reviewer | Review of source and evidence, authorized changes to policy or evaluation | Decision tied to the reviewed revisions |

The host must enforce resource grants when an experiment runs. Programs may request fewer permissions or smaller budgets. A submitted program, a checkpoint, and an agent's explanation confer no authority by themselves. Diagnostic suggestions and free-text intent are recorded as claims. An independent check supplies evidence.

### 1.3 Reading normative rules

**Must** denotes a requirement within a claimed conformance level or profile. **Should** denotes a default that an implementation can depart from if it documents the behavior. **May** marks an option. Examples marked *illustrative*, *schema*, or *algorithm* describe data or behavior. Fenced HP examples use the syntax in §4 unless a section identifies a smaller or diagnostic notation. Schema field names in different host protocols may be mapped through an explicit versioned adapter.

Implementations must declare the specification version, supported levels and profiles, operator registry versions, target descriptors, and limitations. A missing mandatory capability produces a structured diagnostic before the dependent action starts. The system must preserve the distinction between a program being well-typed, a prediction matching a test, and an experiment demonstrating an improvement.

### 1.4 Boundaries

The core addresses tensor and model programs, including pure numerical functions, training state, derivatives, and constrained effects. It can describe a new architecture as a composition of existing operations. New primitives require a registered definition and an explicit execution path. External data curation, natural-language user interfaces, cluster provisioning, and general-purpose application programming belong to the host or its integrations. The core remains usable on a CPU before any accelerator, private vocabulary, or architecture-search service exists.

<a id="axl-2"></a>

## 2. Program representation and identity

### 2.1 Canonical Tree

The Canonical Tree (CT) is the source of program meaning. A function body is a lexical tree. References to earlier bindings and imported definitions induce a dataflow graph. A shared value appears once as a binding and can have many consumers. An implementation must preserve that distinction for effects, ownership and randomness. Two separately written calls must not be merged during canonicalization.

**AXL2-REP-01.** A portable node has the ordered wire form `[kind, attrs, children]`. `kind` is a registered text tag, `attrs` is a map with text keys, and `children` is an array of nodes in schema order. The portable value subset comprises null, booleans, signed or unsigned integers in the CBOR basic integer range, byte strings, UTF-8 text, arrays and maps. Semantic identifiers use ASCII. Strings retain their exact Unicode code points. Floating literals use a dtype and a fixed-width big-endian byte string containing their exact bits, including signed zero and NaN payloads. The versioned node registry specifies required attributes, defaults, child roles, arities, binder introduction rules, type rules and effects. A reader must reject duplicate keys, wrong arities, invalid literal widths and missing required fields. Readers may display unknown extension nodes as opaque data. Execution requires their registered semantics.

Core node families include definitions (`fn`, `record`, `const`, `model`), binders (`param`, `dim_param`, `let`, `lambda`), values (`local`, `global`, `literal`, `tuple`), types, control flow and applications. Standard operators use a resolved declaration and ordered operands. Distinct argument labels are normalized to parameter order after binding and any effectful operand evaluation order must be preserved through explicit lets. Local references carry a zero-based de Bruijn distance to the binding, with zero denoting the innermost binding. Value and dimension bindings have separate stacks. Ordered lists introduce bindings from left to right. The initializer of a let uses its enclosing scope. A recursive binding requires an explicit group. Local display names, source spans and editor IDs occupy a separate audit record.

**AXL2-REP-02.** Before hashing, resolve globals against the lock, make defaults and inferred signature information explicit, bind names, and encode the resulting semantic tree using RFC 8949 core deterministic CBOR. Use definite lengths, shortest integer/length encodings, and bytewise lexicographic ordering of the deterministic encodings of map keys. Do not encode host floating-point values, indefinite lengths or implementation-specific tags. Compiler optimization takes place after semantic identity has been established. Reordering a sum, folding a constant or normalizing algebraically equivalent dimension expressions is outside canonicalization except where a registry entry defines one exact normalization. This deliberately limits what equality of two independently computed hashes is expected to recognize.

The following node represents a reference to the immediately enclosing value binding. Its semantic CBOR bytes give a small independent encoder test.

```text
Node       ["local", {"depth": 0}, []]
CBOR hex   83 65 6c 6f 63 61 6c a1 65 64 65 70 74 68 00 80
```

For the scalar function subset the following registry rows are normative. All listed attributes must appear, including zeros, false and empty lists. No other attributes are permitted on these rows. A type child carries no runtime evaluation.

| Kind | Attributes | Ordered children and binding |
|---|---|---|
| `scalar` | `dtype` (registered dtype name) | None |
| `param` | `own` (boolean) | Declared type. Function signatures place default argument expressions in the optional default child after the type |
| `fn` | `dims`, `params`, `contracts` (counts), `effects` (sorted list of effect names) | Dimension binders, parameters, result type, contracts, body expression. Earlier parameters are visible to later parameter types. All are visible to the body |
| `local` | `depth` (unsigned integer) | None. Index into value stack |
| `let` | `annotated` (boolean) | Optional declared type if annotated, initializer, continuation expression. Only the continuation receives the new binding |
| `literal` | `dtype`, `value` | None. `value` is a byte string for a float, an integer for a declared integer, and a boolean for `bool` |
| `global` | `digest` (32 bytes) | None |
| `call` | Empty map | Callee, then arguments in positional order. Lower any reordered effectful arguments to ordered `let` bindings first |

For example, `fn identity(x: f32) -> f32 { return x }` has the following semantic tree. `return` in a tail position selects the block result. The function name is an export alias. API parameter labels used for named calls are read from the pinned export interface before normalization; changing those labels changes that interface and its clients' source compatibility. After name resolution, the compiled call uses positions. Record field labels and named axes carry semantic meaning and enter their respective nodes.

```json
["fn", {"dims":0,"params":1,"contracts":0,"effects":[]}, [
  ["param", {"own":false}, [["scalar", {"dtype":"f32"}, []]]],
  ["scalar", {"dtype":"f32"}, []],
  ["local", {"depth":0}, []]
]]
```

### 2.2 Four identities and their uses

Define `H(domain, value)` as 32 BLAKE3 output bytes for the ASCII bytes of `AXL/0.2/`, the ASCII domain, one zero byte and the canonical CBOR encoding of `value`, concatenated in that order. Full binary digests occupy 32 bytes in portable references. A display digest uses 64 lowercase hexadecimal digits. Diagnostic UIs may abbreviate one if they can resolve it uniquely in the displayed scope.

| Identity | Hashed contents | Use |
|---|---|---|
| Definition | `H("definition", semantic_node)` with semantic imports identified by digest | Name-independent identity of executable code or a contract |
| Audit | `H("audit", [definition_digest, review_metadata])` | Identifies display names, intent, review notes and other retained metadata for the corresponding definition |
| Workspace revision | `H("revision", [parents, namespace, lock, audit_index])` | Names one committed snapshot. Parents are ordered, the namespace maps qualified names to definitions, and the index maps each qualified name to an audit digest |
| Build or run | A domain-separated hash of its canonical build or run manifest | Identifies the target, backend, flags, data or other conditions relevant to that artifact or piece of evidence |

**AXL2-REP-03.** Code caches may use a definition digest as one component of a key. They must include every other input which can alter the cached result. Empirical evidence binds to the run conditions and evaluator as well. Changing a comment creates new audit and revision identities, with no need to recompile. Changing a behavior threshold creates a new contract digest. The former numerical observations may still be cited with their original scope. The new threshold requires its own evaluation decision. A hash provides identity; release signatures and host authorization are separate records.

Mutual recursion uses an explicit ordered group. Encode intra-group references as zero-based group slots, encode external references by full digest, and compute `g = H("group", ordered_member_nodes)`. A member's identity is `H("member", [g, slot])`. A change to a group invalidates every member identity. Changing the user-chosen slot order is observable in the hash. This construction avoids circular hash computation.

### 2.3 Two external representations

**Human Projection (HP).** A human-readable view shows definitions, references, contracts and effects. For every supported node, parsing the complete canonical projection with its exported namespace and lock must reconstruct the same semantic identity. Portable HP bundles carry optional review metadata, keyed by definition alias and by ordered node path. Full bundles preserve both semantic and audit identities. Stripped bundles mark the audit record absent. A reader must neither invent the omitted record nor claim its hash was verified. The display may offer a summary or diff; it must identify that view and provide access to the complete projection.

**Token Stream (TS).** Serialize the same CT in preorder. The interoperable fallback is a deterministic CBOR array `[0, vocabulary_digest_or_null, root_event_stream, audit_or_null]`. Each consecutive node event is `[kind_or_id, attrs, child_count]`. Decode exactly one root, consuming child counts recursively. Reject extra events or premature end. With a null vocabulary, kinds are their text tags. A vocabulary maps stable unsigned IDs to kind tags and may map IDs to a registered operator application shorthand with a fixed expansion. A writer expands shorthands for hashing; a reader requires the exact vocabulary digest whenever IDs are present. Absent audit metadata is explicitly detectable. A model-specific tokenizer may map frequent events to dedicated tokens. Implementations must measure token savings and repair success against the fallback and graph edits before claiming an authorship advantage.

<a id="axl-3"></a>

## 3. Agent read and edit protocol

### 3.1 Inspect a bounded part of a model

**AXL2-EDIT-01.** Every request names a protocol version, workspace and base revision. An inspection returns scoped node handles, their definition and role, and enough binding/type context to interpret them. An opaque handle is valid only for its issuing revision and workspace. An implementation can represent it by a definition digest and child path. Local handles should remain stable for the duration of a transaction even if a prior edit inserts a sibling. Modules and exported declarations can additionally be addressed by qualified name. An editor must resolve that name using the request's pinned namespace.

| Query | Minimum returned information |
|---|---|
| Inspect a node or region | Node kind, declared and inferred type, operands, users, effects, required capabilities, source projection and contracts |
| Trace dependencies | Upstream or downstream handles by requested edge class, including data, state, control, parameter, gradient or contract dependencies |
| Inspect change impact | Affected exports, shared parameters, invalidated checks and references to evidence that remains applicable |
| Inspect supported edits | Available operation schemas and versions, editable roles, required capabilities, and constraints on the proposed replacement |

Queries accept depth and item limits and return continuation cursors bound to the revision and options. Truncation, insufficient authority or an opaque external operation must be visible in the result. Structural reachability answers identify **possible** influence. An observed zero gradient or a single runtime trace is evidence for the stated input and execution. A query must indicate which method produced its answer. Redacted data is never presented as proof that a dependency is absent.

### 3.2 Transactions and dry runs

The core edit operations are `insert_binding`, `replace`, `connect_operand`, `remove`, `set_review_metadata` and `update_export`. A request includes the base revision, a client-chosen idempotency key and an ordered list of typed edit payloads. Payloads use scoped handles for existing nodes and transaction-local IDs for newly created nodes. Typed extension operations, including model surgery, expand to operations with equivalent validation and audit obligations.

**AXL2-EDIT-02.** Apply all edits to an isolated candidate snapshot. Resolve temporary handles, check the resulting graph, then validate affected definitions, effects, capability requirements and required policies. Intermediate states may be incomplete. Committed states must satisfy the receiving workspace profile. Replacing a shared producer changes all its uses only when the request identifies that shared declaration or binding. Replacing a single consumer operand changes that edge alone. Removing a node that still has users fails with their handles. A pending runtime guard or a stale measurement is reported explicitly. A successful static check confers no runtime grant.

A dry run uses the same validator with no commit. It returns the base identity, a candidate digest, edit diff, affected declarations, introduced or discharged obligations, cost estimates with assumptions and structured diagnostics. Dry runs do not reserve machine resources, execute user kernels or consume a held-out evaluation. Empirical requests run separately with the relevant authorization. A commit request may pin the expected candidate digest; the system rejects a changed candidate.

**AXL2-EDIT-03.** Commit with an atomic compare-and-swap on the expected revision. A concurrent winner causes `E-EDIT-CONFLICT`; return the new head and the affected references the requester may inspect. Never silently move the edit to a different expression. An idempotency record binds workspace, authenticated principal and key to the canonical request digest and committed result within an advertised retention window. A retry of the same commit within the window returns its original receipt, even after head advances. Reusing the key with a different payload fails. Persist the resulting revision and idempotency record atomically. A revert creates a new, checked transaction and preserves the original evidence trail.

For example, widening a hidden layer changes the producer's output width and the consumer's input width. The agent stages both edits against one revision. The dry run reports the changed shapes and checkpoint-migration obligations. A commit updates both weights' declared shapes together. Building, migrating stored weights and launching a training run remain separately identifiable events.

### 3.3 Human audit of agent decisions

The change view must distinguish the agent's stated rationale, the deterministic program diff, checks actually performed, conditions left to runtime and observed measurements. It must expose the input revision, resulting revision and evidence identifiers. A reviewer should be able to select a displayed claim and find the exact edit, contract, observation or external authorization supporting it. Free-text explanations may aid navigation but do not count as evidence. Artifact readers should retain canonical units and full numeric precision in the underlying data even when the human display rounds a value.

### 3.4 Diagnostic and edit-response format

The versioned diagnostic envelope is shared by parsing, type checking, compilation, execution, training and evaluation. A receiver must preserve an unfamiliar code and its details. A client branches on the stable code and structured fields. Display text may be localized. A host may redact input values or protected examples under its evidence policy and must mark the redaction.

| Field | Contract |
|---|---|
| `version`, `code`, `severity`, `phase`, `message` | Protocol version, permanent symbolic code, severity (`error`, `warning`, `info`), producing phase, and human-readable explanation. |
| `location`, `rule` | A persisted diagnostic names the revision and definition when available, plus a canonical child path. A pre-graph parse error uses source ID and byte offsets. A rule reference identifies the versioned spec section or registry rule. |
| `expected`, `actual`, `obligations` | Machine-readable types, shapes, permissions, costs, predicates or metric observations applicable to this event. Unknown values carry a reason. |
| `fixes`, `related` | Zero or more candidate edit transactions with preconditions and expected change in obligations, plus linked nodes, events, or evidence IDs. A mechanical fix must include its replayable patch. |
| `runtime`, `evidence` | For a runtime event include trial, step and target when known. Link observations, counterexamples or a disclosure-limited receipt. |

For a mixed-dtype addition the checker can report `E-TYPE-0020`, `expected={"dtype":"f32"}` and `actual={"dtype":"bf16"}`. It may propose promoting one operand or narrowing the other, recording the changed precision and any affected tolerance checks for each option. A repair that compiles still needs the evidence required by its use site.

Core v0.2 retains published codes whose meaning is unchanged. Required diagnostic families cover parse/literals, unresolved names or locks, shapes/types/ownership, effects/capabilities, differentiation, scheduling/sharding, contracts, runtime, interop, edit/revision conflicts, experiments and evaluation access. Codes have one meaning per published registry and cannot be reassigned. The bootstrap emits its own `BOOT-*` codes to make its smaller protocol identifiable.

<a id="axl-4"></a>

## 4. Human syntax, names and versioning

### 4.1 Surface rules

Identifiers match `[A-Za-z_][A-Za-z0-9_]*`. Keywords are reserved in their grammatical positions. Strings are double-quoted UTF-8 with JSON escapes. `//` starts a line comment outside strings. Decimal integers, decimal floating literals with optional exponents, and `0x` hexadecimal integer literals are accepted. Numeric typing and rounding follow §5. The exact form `bits_f32(0x3dcccccd)`, for example, constructs the specified 32-bit float pattern. Canonical output uses ASCII operators and explicit parentheses wherever associativity would otherwise change the tree. Whitespace separates tokens. Statements are keyword-delimited or terminated by a line boundary outside grouping; semicolon statement terminators are optional. Within `Tensor[...]`, semicolons separate shape, dtype and attributes.

The following EBNF defines the common executable surface. `type`, `effect_set`, `predicate` and registered declaration payloads take their meaning from their respective semantic sections. The complete projection supports a generic node spelling so a new feature need not introduce a second grammar before independent tools can display or parse it.

```ebnf
module      = "module" qname version, { import }, { declaration } ;
version     = "@v0_2" ;
import      = "import" qname, [ "as" ident ], [ "@" digest ] ;
declaration = [ "@intent" string ],
              ( function | record | constant | extension | bound_node ) ;
bound_node  = "export", ident, "=", node_form ;
function    = "fn" ident, [ dims ], "(", [ params ], ")", "->", type,
              [ "!" effect_set ], [ "where" predicate ], { contract }, block ;
dims        = "[", dimparam, { "," dimparam }, "]" ;
dimparam    = ident, ":", "dim", [ "where" predicate ] ;
params      = param, { "," param } ;
param       = [ "own" ], ident, ":", type, [ "=", literal ] ;
contract    = ( "requires" | "ensures" ), predicate | tolerance_clause ;
record      = "record", ident, [ dims ], "{", [ fields ], "}" ;
fields      = ident, ":", type, { ",", ident, ":", type }, [ "," ] ;
constant    = "const", ident, ":", type, "=", expr ;
block       = "{", { let_stmt | assert_stmt }, ( "return", expr | expr ), "}" ;
let_stmt    = "let", pattern, [ ":", type ], "=", expr ;
assert_stmt = "assert", predicate, [ ",", string ] ;
expr        = precedence_expr | if_expr | loop_expr | lambda | node_form ;
if_expr     = "if", expr, block, "else", ( block | if_expr ) ;
loop_expr   = "loop", ident, "in", dim_expr, "..", dim_expr, "carry",
              "(", carry_binding, { ",", carry_binding }, ")", block ;
lambda      = "|", [ params ], "|", ( expr | block ) ;
extension   = extension_keyword, registered_payload ;
node_form   = "@node", "(", portable_node_literal, ")" ;
```

An extension keyword such as `model`, `test`, `schedule`, `mesh` or `experiment` selects its registered declaration schema. A domain example using a readable shorthand must either declare its schema/profile or identify the example as illustrative. The portable fallback `@node(...)` uses JSON arrays for nodes, objects for attribute maps, and JSON scalar syntax for strings, booleans, null and integer tokens. A reserved single-key object `{"$bytes":"<even lowercase hex>"}` represents bytes. Registry attribute keys cannot begin with `$`. Integers must parse exactly; a reader that uses binary64 to parse arbitrary integer tokens must reject any input it cannot preserve. An implementation must run the same node validator and name, effect and capability checks after reading this form.

Expressions include ordered tuples, variable/global references, calls, named arguments, field selection, slices, dtype suffixes and lambda application. Patterns admit immutable names and flat tuple destructuring; no name can be rebound in the same block. From tightest to loosest, operators are postfix (call, indexing, field, explicit cast), power `**` (right associative), unary `+` and `-`, matrix multiplication `@`, multiplication/division, addition/subtraction, a single comparison, `not`, `and`, `or`. Other binary operators associate left. `-x ** 2` means `-(x ** 2)`. Parenthesize a negative exponent. Write chained comparisons as separate comparisons joined by `and`. Named arguments are unique and follow positional arguments. Calls evaluate operands in source order. A missing effect annotation on a function signature means pure. Data-dependent loops, effects and shape guards obey the restrictions of the semantic profile.

```axl
module tutorial.scale @v0_2

@intent "Scale each feature by one scalar."
fn scaleB: dim (`x: Tensor[B; f32], a: f32`) -> Tensor[B; f32] {
    return x * a
}
```

In the body, `a` has local distance 0 and `x` distance 1. Renaming `a` and updating its uses preserves the definition hash. Adjusting the scalar's dtype changes the signature and the hash. Replacing only the intent annotation changes the audit record.

### 4.2 Modules, registry and lock

Top-level names are workspace aliases for immutable definitions. Imports may name an exact digest or resolve a qualified name through an authorized registry. An unlocked resolution creates a lock entry recording module identity, complete digest, schema/vocabulary versions and transitive dependencies. A reproducible build requires this resolved lock and must fail on a missing digest or incompatible schema. A namespace change creates a new revision and a downstream impact report. Patch updates never redirect an already pinned reference.

Core semantics, standard libraries, edit protocols and backends declare versions independently. Published schemas identify which changes preserve wire compatibility. A reader must reject unknown execution-affecting fields outside a declared extension, including fields silently discarded by an older serializer. Feature declarations and semantic extension versions enter the corresponding definition or module identity. An implementation may provide a versioned migration which outputs a new revision and a report of changed identities, assumptions and required parity checks. Historical evidence stays bound to the release on which it was obtained.

### 4.3 Registered declarations and extension compatibility

A schema registration includes a namespace, semantic version, pinned definition or schema digest, node tags, exact field encodings and defaults, binding and evaluation order, type/effect rules, reference behavior, and public positive/negative fixtures. New operations declare gradients or declare that differentiation is unsupported. All behavior-affecting input must enter the semantic node or its pinned dependencies. Readers may retain and display an unknown node with its opaque contents. They must decline execution, proof or optimization that would depend on unknown semantics. For a user-authorized experimental region, evidence propagates as `unchecked` through dependent claims until a trusted implementation or external check discharges the obligation.

The standard declaration profiles have these payloads. Required fields are interpreted in canonical order by the pinned schema. A compiler must lower compact HP shorthands and an equivalent generic node to the same CT.

| Declaration | Logical payload and validation |
|---|---|
| `model` | Configuration, parameter/buffer/state schemas, declared methods and contracts. Resolve the concrete configuration before type checking conditional fields and method bodies (§8). |
| `test` | Subject and dependency digests, inputs or generator, mode, assertion or scoring predicate, associated policy. A property test records its seed and a minimized failing fixture where disclosure is permitted. |
| `schedule` | Referenced function, target selector, ordered directives or bounded alternatives, preconditions, remainder rules, objective and validation contract (§9). |
| `mesh` | Distinct axis names and positive extents; the host supplies a physical mapping. Partitioned axes require proof of divisibility or a specified padding policy. |
| `extern` | Signature, effects, argument ownership, pinned binary and ABI, supported targets, reference or explicit unknowns, and derivative availability. An executable foreign kernel needs a host grant for that binary. |
| `experiment` | Baseline, variants, grant references, comparison and stage policies, and evidence obligations. The E1 host resolves grants at admission (§11). |

The standard library should publish portable modules for tensor/linear algebra, numerics, reductions, neural-network layers, randomness, data, optimization, losses, metrics, quantization, and collectives. Independent extension packages may publish additional operators, samplers and model families on the same terms. An old runtime must fail visibly when a new execution requirement exceeds its declared capabilities.

### 4.4 Canonical text and export names

An exported generic declaration uses `export name = @node(...)`. Its export interface carries the alias, any public named-argument labels, the definition digest, and the audit reference when present. For an exchange that must preserve review metadata, export the complete bundle. Plain expression form `@node(...)` appears inside an enclosing declaration. A referenced definition with no local alias can be printed as a fully qualified locked name or full digest under the selected projector profile.

A released projector profile must specify a unique default rendering for a given CT, namespace, lock and audit input. Use UTF-8 with LF line endings, four-space block indentation, one statement per line, ASCII operators, trailing newline, and no trailing whitespace. Print available valid and unambiguous display names. For missing or colliding local names, assign `v0`, `v1`, … in lexical introduction order, skipping names already reserved in the enclosing scope; dimensions use `D0`, `D1`, …. A canonical exact float can always be printed with its typed bit constructor; a projector using shorter decimals must pin its shortest-round-trip algorithm. A projector version must ship golden text fixtures for syntax, spacing, binder collisions and precedence. Human editors may display other layouts and summaries. Machine identity is computed from the CT.

Rules are cited by specification version and their printed identifier or numbered subsection, such as `0.2/AXL2-EDIT-03` or `0.2/7.3`. Published identifiers remain reserved after retirement. A release maintains an identifier index linking changed rules to their successors, with fixtures and compatibility notes. This permits a 0.1 diagnostic or migration report to retain its original meaning.

<a id="axl-5"></a>

## 5. Values, tensors, dimensions, and ownership

### 5.1 Value types and conversions

AXL has booleans, signed and unsigned integers of widths 8, 16, 32, and 64, and floating types `f16`, `bf16`, `f32`, and `f64`. An implementation advertises executable dtypes per operation and target. The extended formats `f8e4m3`, `f8e5m2`, and quantized formats require pinned format descriptors. An unsupported dtype can still be represented and diagnosed. Tuples are ordered products. Records are nominal types associated with their definition identity and any dimension arguments. Functions include parameter types and ownership, result type, and effect set. `Key` and host capabilities have restricted construction and use as defined in §6.

`Tensor[B, S, D; bf16]` has rank three. A scalar `f32` and a rank-zero `Tensor[; f32]` have distinct types. Explicit `scalar_to_tensor` and `tensor_to_scalar` operations connect them. Numeric operators accept the overloads in their registered signatures. Arithmetic on two already-typed numeric operands requires a common element dtype supplied explicitly by the author when they differ. A scalar–tensor overload can replicate the scalar across the result shape. Binary integer arithmetic uses modular addition, subtraction, and multiplication at the declared width. Integer division truncates toward zero and signals an arithmetic error for zero divisors or an unrepresentable quotient. Dimension arithmetic uses mathematical integers with separate domain checks.

Ordinary decimal floating literals denote exact decimal values until type resolution. With a floating context, round once to the destination format, nearest with ties to even. Without context, integer literals default to `i64` and decimal floating literals to `f32`. Assigning an integer literal to an integer dtype requires representability. Reject finite source literals that overflow to an infinity. The typed bit constructor `bits_f32(0x3dcccccd)` denotes exactly those 32 bits. Each registered floating dtype has a corresponding constructor requiring its exact width in hex digits. For example, both that constructor and `0.1` in an `f32` context denote the same value. Bit constructors also represent signed zero, infinities, and NaN payloads unambiguously. Casts are explicit. Floating narrowing defaults to nearest-even. A conversion to integer that can overflow must specify `trap`, `saturate`, or `wrap`. Float-to-integer casts must specify rounding and trap on NaNs and infinities.

### 5.2 Shapes, broadcasting, and refinements

A tensor dimension is a nonnegative integer literal, a bound symbol, a supported integer expression, or `*` for a runtime size. Each occurrence of `*` initially denotes its own unknown. Rank is always known in the core. A `where` clause declares relations such as equality, a bound, or divisibility. Division in dimensions is exact and requires a positive divisor. The checker normalizes constants and affine expressions and must support equality by substitution, explicit bounds, and constant divisibility supplied by declared constraints. Implementations can discharge additional obligations with a solver. A contradiction is an error.

Each operation identifies which properties must be settled at build time and which may be checked against concrete shapes at execution. A rank, dtype, effect, or statically required configuration value cannot be deferred. For an unresolved, guardable shape requirement, emit a structured runtime guard identifying the operation, required predicate, and source of each dimension. On failure, report concrete values before any affected buffer access or mutation. Under a static-only policy, reject that program and identify the constraint or check it would require. A semantic constraint added by an agent becomes a caller obligation. A compiler cannot assume it merely because it appears in a suggested repair.

Positional broadcasting aligns trailing axes. Two concrete extents match if equal or one is 1. The result is the other extent when one is 1, including when that extent is zero. Unrelated symbols do not silently acquire an equality constraint. The author may supply the relation, use explicit expansion, or request a guardable broadcast with a declared runtime result. With named axes, align by distinct axis names and retain the specified output order. Mixing named and positional operands requires an explicit conversion. Matrix multiplication contracts the final axis of the left tensor with the penultimate axis of the right, broadcasts preceding batch axes, and retains the two free matrix axes. For `f16`, `bf16`, and the supported 8-bit floating formats the default accumulator is `f32`. The operation returns the operand dtype after rounding unless its signature explicitly requests another result dtype. An accumulator setting alone never changes the output type.

Tensor refinements can include value range, axis names, encoding, layout, device, and sharding. Preserve a refinement only through operations whose transfer rules establish it. Combining incompatible encodings requires an explicit converter. For example, two image tensors with identical shape may carry different color spaces. A range assumption introduces a checked precondition. A runtime check establishes that range for the values it examined. Device transfers and fixed-layout conversions are explicit or part of an authorized schedule where layout is unconstrained.

For variable-length sequences, a ragged batch can be represented by flat values of shape `[N, ...]` plus integer offsets of length `B + 1`. Offsets start at zero, are nondecreasing, and end at `N`. Consecutive equal offsets denote an empty sequence. Validate these conditions on construction or import. Conversion to a padded batch produces a validity mask alongside the data. Reductions, losses, and attention that claim ragged equivalence must exclude padded positions and define the empty-sequence or fully masked outcome. A shape bucket selects an executable specialization. Bucket selection must preserve logical sizes and masks.

### 5.3 Quantized data and ownership

A quantized type identifies its storage format, group size, grouping axis, scale dtype, and zero-point convention. The quantized value carries the actual codes and its scale and optional zero-point tensors. For an affine group, the decoded floating value for code `q` is `scale[group] * (q − zero[group])`. Scales must be finite and strictly positive. Symmetric integer formats specify zero offset. Codebook formats pin a decode table or format definition. Packing order, signedness, rounding, clipping, calibration method, and tail-group behavior must be explicit in a conversion or format descriptor. The default grouped format requires exact divisibility. A padded format records logical lengths and its masking convention. Generic arithmetic on quantized storage is ill-typed. Use a registered quantized kernel or explicitly dequantize. Quantization-aware training requires a declared differentiable surrogate and a separately reported test of the actual quantized model.

An `own` parameter moves a value into its callee. A subsequent read, second move, or use of an overlapping live mutable alias is invalid. Tuples and records containing owned resources carry the same obligations. Implementations may donate a buffer once independent observability of the old contents has ended. Programs retain functional value semantics. A host exposing borrowed tensors across a bridge must track outstanding borrows or copy before donation. A tied parameter refers to one logical parameter identity even when multiple graph edges read it.

<a id="axl-6"></a>

## 6. Effects, capabilities, provenance, and randomness

### 6.1 Host authority

An omitted effect annotation on a public function means pure. A declared effect set must cover all effects reachable from its body, including invoked callbacks. Local helper inference computes a conservative union. A function may stand in for another with the same input and output contract when its effects are a subset of those allowed. Core effect names include `io.read`, `io.write`, `net`, `clock`, `log`, `device.alloc` for explicit allocations, `ffi` for foreign execution, and `diverge` for potentially unbounded execution.

Each privileged operation requires a host-granted capability covering its resource and operation. Code may narrow a grant and cannot mint or widen one. Derived grants share the parent's quota accounting, so splitting a grant cannot multiply a budget. The host checks actual resource identity and remaining allowance at use time, meters concurrent spending against the same authority, and records the grant, action, outcome, and use against a quota. A budget failure is a typed result or structured runtime failure. A run record includes partial expenditure. Data written before a failure must be identified as partial unless explicitly committed as a complete artifact. Native extensions require an approved artifact identity and an enforceable host boundary or explicit trust in that implementation. A signature alone supplies no isolation.

Numeric probes inside a pure computation may emit diagnostic measurements through a host-installed observer at designated boundaries. The observer cannot feed values back into the program. It obeys host permissions and the run's logging policy. User-directed external logging is an effect. Mandatory evidence, quota accounting, and audit records must survive optimization.

Datasets carry a host-attested identity, version, provenance, and declared role such as train, validation, or sealed test. Derived data retains lineage through filtering, preprocessing, batching, and joins. A mixed-role dataset must expose all contributing roles. An evaluation protocol declares what its scoring operation may read and how many accesses it receives. Record each authorized sealed evaluation. Role and provenance checks depend on accurate source assignment. Content overlap, preprocessing fitted on the wrong split, and repeated tuning require independent data or evaluation checks.

### 6.2 Random streams

A random operation consumes a `Key`. This includes sampling, deriving a child with `fold_in`, and `split(key, n)`, which consumes the parent and returns distinct child streams. A key may be moved, stored for a later step, split, sampled, or explicitly discarded once on a given execution path. The same key cannot flow to two consumers on that path. Exclusive control-flow branches may each consume the incoming key if ownership agrees at the join. A loop threads its next key in the carry. A checkpoint may serialize an unconsumed continuation key. Resuming branches from one checkpoint intentionally starts corresponding streams at the same position and must be recorded.

The reference uniform stream profile `axl.key.blake3.v1` fixes the following byte rules. `H` is unkeyed BLAKE3 with a 32-byte result, `||` concatenates, labels are the literal ASCII bytes shown between quotes, and `u64` uses eight unsigned little-endian bytes. A seed becomes `H("AXL/key/seed/v1" || u64(seed))`. The zero-indexed child number `i` from a split is `H("AXL/key/split/v1" || parent || u64(i))`. Folding a 64-bit identifier uses the distinct label `"AXL/key/fold/v1"` with the same layout. Uniform sample element `i` derives its bits from `H("AXL/key/u01/v1" || key || u64(i))`, taking the first four bytes as an unsigned little-endian word. Its exact `f32` value is the high 24 bits of that word multiplied by `2^(-24)`. Indices follow logical row-major order before physical sharding. Additional samplers and faster profiles publish versioned algorithms and vectors. Manifests pin the profile and sampler versions. A key type check cannot establish independence of two separately recreated identical seeds.

<a id="axl-7"></a>

## 7. Functions, derivatives, and numerical evidence

### 7.1 Evaluation and control flow

Local `let` bindings are immutable. Evaluate operands in source order for effects. Pure computations may be reordered only when doing so preserves observable results, including required failures. An `if` condition is a scalar boolean. Exactly one branch executes, and both branches must agree on result type and resource ownership. Elementwise `select` operates on tensor values using an explicit predicate and broadcast rules. It does not conditionally authorize effects. A bounded `loop` has inclusive lower and exclusive upper bounds and fixed carried types. Zero iterations return the initial carry. Early termination in a bounded loop returns the latest completed carry and, when requested, the completed iteration count. Collected variable-length outputs must expose their valid prefix or mask. An unbounded `while_loop` or recursive call requires `diverge` unless termination is established. With an explicit iteration limit, the caller declares whether reaching it yields a marked incomplete result or an error. `vmap` introduces an axis through an eligible function. Stateful or random lanes require disjoint resources or explicit lane keys.

### 7.2 Automatic differentiation

`grad` and `value_and_grad` transform a function with a scalar floating output or a rank-zero floating tensor output. `jvp` and `vjp` expose forward and reverse products with tangent types derived from input and output structures. A record tangent mirrors its differentiable leaves. Other leaves carry a distinguished `Zero` tangent. Requesting a gradient with respect to an integer, key, or capability as the selected target is an error. Gradients use the declared primal dtype unless a supported gradient dtype override is specified. `stop_grad` defines zero derivative while preserving the forward value. The transformed computation obeys the same shape, effect, alias, and resource rules as an authored program.

Differentiate pure numeric computations. Observers may follow the transformed program without entering the derivative. Differentiate the declared path of an executed conditional and bounded loop. Predicates, indices, and stopping decisions receive no gradients. Each differentiable primitive must declare its behavior at nondifferentiable points and nonfinite inputs. A custom backward rule declares primal and tangent signatures, supported derivative orders, and its evidence. Development profiles may execute a registered rule with missing numerical tests and an explicit `unchecked` label. A profile demanding tested gradients rejects it until its gradient check passes. The harness uses independent analytic rules or central finite differences on suitable high-precision, smooth inputs and reports step size, seed, coverage, and tolerance. For a deliberately surrogate gradient, check the stated surrogate rule and label its relationship to the forward operation.

### 7.3 Reference semantics and evidence

Each numerical contract names its reference. **Declared precision** follows the specified operation, intermediate dtype, accumulator, rounding points, exceptional values, and reduction order in the applicable profile. **High precision** uses a pinned higher-precision evaluation to assess error relative to a mathematical target and records its limits. For reductions whose order affects a claim, the operator profile defines the reference order. Hardware-specific flush-to-zero, fused rounding, or reassociation must satisfy the selected profile and be recorded. Arithmetic comparisons involving NaN fail by default. A contract may explicitly permit corresponding NaNs or same-sign infinities. A bitwise contract compares bits, including signed zeros and NaN representations.

An elementwise tolerance requires `abs(actual - ref) <= atol + rtol * abs(ref)` for every finite element. The contract identifies the domain, aggregation rule, and exceptional-value policy. Rank agreement, ranking, distributional, loss, and gradient comparisons require named metrics with defined thresholds. Separate forward agreement from backward agreement and training outcomes. A `strict` run claims bitwise replay only for its pinned execution envelope. A `reproducible` run declares a metric, variation allowance, and scope. A `fast` run remains accountable for its declared contracts.

Preconditions, postconditions, assertions, and invariants are pure predicates. Check them statically, on constants, at runtime, or under a recorded sampling policy. Explicitly disabling a permitted check produces an `unchecked` record. Required runtime guards, host grants, quotas, and evaluator access policy cannot be disabled by a program or an unchecked region.

| Evidence status | Required meaning |
|---|---|
| `proven` | A trusted checker or proof verifier established the exact predicate under recorded assumptions and within a stated domain. |
| `tested` | The named observations passed the declared procedure. Record sample count, input identity or generator, conditions, reference, tolerance, and observed error or metric. |
| `unchecked` | No sufficient proof or passing observation exists for the requested claim and scope. Record the reason, including unsupported operations, skipped checks, or changed dependencies. |
| `failed` | A check produced a counterexample or unmet threshold. Record a reproducible witness when permitted, plus the affected operation or result. |

A single validation input supplies one passing observation. A proof of shape safety does not promote a numerical or behavioral test to a proof. When a reference, assumption, implementation, or data dependency changes, determine which claims can be reused and mark the others stale pending revalidation.

<a id="axl-8"></a>

## 8. Models, training state and artifacts

### 8.1 Model identity and execution

A model declaration describes a configuration schema, a parameter tree, optional buffers and runtime state, an initializer, and a forward function. Config fields such as vocabulary size, hidden width and whether the output head shares the input embedding are fixed for a particular instantiation. The checker resolves conditional fields and layer repetitions against that configuration before checking the forward function. Input-dependent sequence lengths can remain dynamic. A model instance carries the definition identity, concrete configuration and tensor values. Two checkpoints of the same architecture can contain different learned functions.

**AXL-STATE-101.** Every persistent tensor has a stable parameter or buffer path, logical shape, element type and role. A shared parameter has one storage identity and may have multiple paths. A transpose used at an output head can be a view of an embedding matrix. The parameter count and optimizer state count the underlying trainable elements once. Gradients from all uses accumulate into that parameter. Serialization preserves sharing explicitly. Per-parameter trainability belongs to the training configuration and appears in the audit view. Omitting a tensor from one optimizer call does not establish that it is globally frozen.

**AXL-STATE-102.** A forward invocation consumes parameters, inputs and any declared state, and returns outputs and successor state. A stochastic forward also consumes the declared random-key input according to §6. Training and inference modes are explicit inputs or separate entry points. An inference cache, normalization statistics and optimizer moments each have a declared owner, lifetime and update rule. Buffer donation may reuse storage when the ownership rules allow it. Mutating an alias observable by another valid caller changes program behavior and is illegal.

### 8.2 A training step and a resumable run

The logical interface of a training step is a function from a complete step state and a batch to a successor state and metrics. A deterministic step may omit a random key. For stochastic steps the run driver splits its current key before the step, passes a fresh subkey, and retains a distinct continuation key. Initialization and sampling the first batch likewise receive separate keys. The model, optimizer, accumulation policy, master-weight dtype, loss scaling, clipping and update order are part of the training configuration. The following algorithm gives the ordinary single-batch case.

1. Evaluate the declared scalar loss in training mode. Record its reduction, mask, valid example or token count, and any state produced by the forward pass.
2. Differentiate the loss with respect to the designated trainable parameters. If mixed precision uses loss scaling, unscale before the configured clipping and finite-gradient check. Record the behavior for overflow, empty masks and skipped updates.
3. Advance the optimizer once using those gradients and the scheduled step size. Return weights, buffers, optimizer state, counters, random continuation and metrics. A skipped update distinguishes data consumed from optimizer updates applied.

**AXL-STATE-103.** Gradient accumulation declares the effective batch and normalization rule. For token-mean loss on unequal microbatches, summing token losses and dividing by the total valid-token count reproduces the full-batch objective. An unweighted mean of the microbatch means represents a different objective. Checkpointing mid-accumulation requires the partial sums, counts, accumulation position and relevant gradients. Implementations may instead advertise checkpoint boundaries restricted to completed updates.

**AXL-STATE-104.** A run manifest links the model/configuration, data identity and split, preprocessing/tokenizer, initialization, optimizer and schedule, random algorithm and streams, precision/determinism settings, compiler and executable, target, driver and runtime, plus all produced artifacts and diagnostics. Sensitive source material follows host policy. A digest can identify a dataset even when a reviewer cannot retrieve it. The manifest must expose any missing or mutable dependency and the resulting limit on replay.

A checkpoint adds tensor payloads and alias metadata, optimizer moments and counters, model buffers, precision-scaler state, learning-rate scheduler state, random stream states, and the data cursor including any shuffle or sampler state. Stateful preprocessing, distributed rank-specific state and external readers require restorable state or an explicitly weaker resume guarantee. Writers publish the checkpoint index as complete only after all payload digests verify. Interrupted writes cannot supersede the last complete checkpoint. A load checks schema, shapes, aliases and digests before exposing the restored state. A conformance fixture compares an uninterrupted run with a save-and-resume run across a stochastic step and a shuffled batch boundary under the declared replay mode.

### 8.3 Adapters, surgery and migration

**AXL-STATE-105.** Every structural edit to a live training model emits a migration record. The record binds the source checkpoint, destination model/configuration, edit identity and operator version. Every old and new parameter, alias set, buffer and optimizer-state field receives a disposition: retained, copied, transformed, initialized, or dropped. Transformed fields name the source paths and transformation. Newly randomized fields identify the initialization rule and random substream. The preflight checks total coverage, the destination shapes, legal sharing and expected trainable paths before executing the change. A failed migration leaves the source checkpoint available.

For a low-rank adapter on a linear layer with a row-vector input and weight of shape `[in, out]`, the basic additive convention is

\[
  y=xW+s(xA)B,\qquad A\in\mathbb{R}^{in\times r},\quad B\in\mathbb{R}^{r\times out}.
\]

An adapter record stores the base model and weight identity, target path and orientation, rank, scale formula and its arguments, dtypes, casting point, initialization, trainability and composition rule. A supported merge computes the declared effective weights and handles any shared base aliases explicitly. It produces a new artifact. Parallel additive adapters can be summed when the specified operator supports it. Composition involving dropout, sequential modifications or quantization requires its own specified semantics.

Increasing rank illustrates why migration deserves explicit rules. With a fixed effective scale, keeping the existing columns of `A` and rows of `B`, initializing the new columns of `A`, and setting the new rows of `B` to zero preserves the mathematical contribution of the old adapter at the edit boundary. If the scaling rule is `alpha/r`, doubling the rank with unchanged `alpha` halves the old contribution. A preservation claim must address the change in scale, rounding and inference mode. The migration record separately specifies how old optimizer moments are carried over and new ones initialized. A passing output comparison establishes agreement on its covered cases; a later training trajectory needs a separate experiment.

Surgery operations such as widening, pruning, insertion or weight merging declare a preservation target and scope, an approximation tolerance, or an intended behavior change. Relevant checks can cover forward outputs, gradients, state updates, alias identity and convergence at a stated budget. On a frozen-base adapter fixture, the trainer verifies that the intended trainable tensors change after a nonzero update and that the frozen base retains its identity and values.

### 8.4 Quantization, foreign weights and export

A deployment quantizer records the quantized representation from §5, calibration procedure and dataset identity where applicable, packing layout, rounding, clipping and exceptional-value policy, and minimum consumer capabilities. Operations consuming packed weights identify the accumulation and result dtypes. Quantization-aware training must name its surrogate gradient and its domain. Numerical comparison includes declared-precision forward checks and agreed task-level metrics on identified data. A reduced file size is recorded separately from quality and speed.

**AXL-INTEROP-101.** Import mappings identify the external format/version, exact source tensor names or defined expansion rules, destination paths, axis permutations, dtype conversions, shared weights and exclusions. The importer rejects missing required weights, accidental duplicates, incompatible shapes, and unaccounted source tensors. Explicit ignore rules remain visible. A target runtime's choice to duplicate shared tensors must be declared, especially for continuing training. An export report distinguishes three independently verifiable claims.

| Claim | Required evidence |
|---|---|
| Tensor interchange | Parse the artifact in the named format and verify expected names, shapes, packing, dtypes and values or conversion tolerances. |
| Model parity | Reconstruct the architecture and preprocessing in the comparison framework. Compare outputs on identified fixtures, including relevant masks, shapes and state. Training parity also compares gradients and at least one parameter and optimizer-state update. |
| Target execution | Load the emitted artifact in the named runtime and version, execute representative inputs, and record observed results against declared criteria. |

The report allows each claim to succeed or fail independently and names unsupported features. An implementation may support safetensors and mappings first. GGUF, ONNX or another deployment format is a separately declared capability. A GGUF writer can produce a valid tensor container for an architecture the selected consumer cannot execute. Claiming target execution requires a successful reload and run, including the runtime's architecture, preprocessing and operator requirements.

### 8.5 A concrete model declaration and training graph

The following compact model-declaration surface is defined for the core model profile. A `model` introduces a nominal parameter-tree type, `Self.params`. A `params` block declares immutable paths. Methods take the current parameter tree explicitly. A dimension introduced on `forward` is local to the call. Initialization, training and optimization are separately typed functions. A host may import checked initial parameters through the same tree schema. The example's one weight matrix is sufficient to test a complete model forward and training path.

```axl
module tutorial.linear @v0_2

model Linear[I: dim, O: dim] {
    params { w: Tensor[I, O; f64] }
    forwardB: dim (`p: Self.params, x: Tensor[B, I; f64]`) -> Tensor[B, O; f64] {
        return x @ p.w
    }
}
```

The portable declaration schema for this form contains ordered dimension binders, named config fields, ordered parameter/buffer/state declarations with dtype, shape and optional alias/view, and method declarations. A method is a core function with access to model scope. Parameter repetition takes a compile-time count. Conditional inclusion takes a boolean configuration predicate. The projection either emits the registered surface form or a lossless `@node` carrying the registry fields. A basic model has empty config, buffer and state lists; an external loader must still validate every required parameter.

For a language-agnostic integration fixture instantiate `I=2`, `O=1`, `B=2`. Set `w=[[1],[2]]`, `x=[[1,0],[0,1]]`, and targets `[[0],[0]]`. Use f64 forward execution, mean squared error over both outputs, and one zero-momentum SGD update with learning rate `0.25`. The predicted values are `[[1],[2]]`, loss is `2.5`, and the gradient of the mean loss with respect to `w` is `[[1],[2]]`. The update produces `w=[[0.75],[1.5]]`, and reevaluating the loss gives `1.40625`. These are exact binary64 fixtures for independent executors. The host records that both outputs, the gradient, and the updated checkpoint were checked. This small example is suitable for differential tests of the bridge as well as the reference interpreter.

<a id="axl-9"></a>

## 9. Compilation, targets and execution

### 9.1 Reference path and lowering

**AXL-COMP-101.** The executable path resolves and validates the canonical program and its dependencies, checks types, shapes, ownership, effects, capability requirements and static contracts, and records deferred checks. It elaborates model definitions and applies differentiation as required. It then either runs the reference interpreter or lowers the checked graph through a supported backend. A build that fails a required check cannot publish a runnable artifact as successful.

The first implementation can use one CPU backend through a restricted PyTorch bridge or a StableHLO-based compiler path. A feature registry declares the supported operators, dtypes, shapes, state behavior, derivative rules and target restrictions. Unsupported cases return structured diagnostics identifying the offending node and feature. Declared-precision execution provides the reference for conformance to the specified arithmetic. Separate high-precision evaluation, where defined, measures numerical error against a higher-precision approximation. Extern calls, approximations and implicit host/device copies must be visible in build or run reports.

### 9.2 Schedules, autotuning and replay

A schedule is a versioned definition linked to a function and target. Tiling, fusion, layout choice, vectorization, recomputation, placement, sharding and kernel selection are possible schedule features. The function retains its own identity. A schedule declares its constraints, including divisibility or the policy for a remainder tile (padding, masked execution or a separate tail). It must preserve effects, alias and ownership behavior, explicit precision minima and the program's numerical contracts. Recomputing a random operation must reproduce the same draws or preserve the saved value and linear-key behavior. A low-precision matmul defaults to the specified f32 accumulator with result rounded to the operation's declared result dtype; schedules cannot silently redefine it.

**AXL-SCHED-101.** A search specifies inputs or shape buckets, objective, measurement method and budget. Runtime grants constrain the actual resources consumed. The tuning record retains candidate schedule identities and reasons for rejection, the chosen configuration, measurement conditions, validation settings, and evidence for each selected candidate. Validation should cover boundary shapes, representative values, relevant gradients and exceptional cases. A test on one input only supports a claim about that input. Replaying a search that used wall-clock measurements uses its locked winner for deterministic compilation. Starting a fresh search creates a new tuning record.

| Mode | Scope of the execution claim |
|---|---|
| `strict` | Bit-identical results or checkpoint continuation for declared operations in a matching, pinned environment. The runtime rejects unsupported deterministic operations or incompatible restarts. |
| `reproducible` | Repeat measurements satisfy explicitly specified metrics, tolerances, trial protocol and supported environment range. Report the observations and any failure. |
| `fast` | Optimization may select faster implementations within the mandatory numerical and behavioral contracts. Report the active checks, tolerances and determinism limitations. |

Compilation replay and numerical replay are separate claims. Reusable compiled artifacts include the code and dependency identities, schedule and tuning lock, compiler/backend and ABI versions, target features, mode and flags, plus applicable shape specialization. Validation evidence also binds reference implementation, fixtures or generator/seed, thresholds, and relevant environment. Reusing measurements additionally requires compatible measurement conditions. A blank field cannot silently stand for all devices, versions or workloads.

### 9.3 Resource planning and enforcement

**AXL-SCHED-102.** A target descriptor identifies device classes and counts, supported operator/dtype combinations, memory spaces and capacities, transfer paths, layout constraints and available runtime enforcement. Reported free memory is time-stamped. Preflight reports specify their shape assumptions or buckets and separate parameter bytes, optimizer and gradient storage, retained activations, transient workspaces, input buffers, reserves and expected transfers. A plan should include simultaneous lifetimes and sharing when available. The sum of independent maxima can overestimate a peak, while omitting allocator workspaces can underestimate it. Unknown or data-dependent costs carry an explanation.

Fixed dense parameter counts may be exact. Arithmetic counts require a stated convention for a multiply-add, masks and sparsity. Peak memory and latency estimates identify their source, uncertainty and target. An estimate may prioritize a variant. A mandatory budget requires an enforcing host/runtime or a justified conservative bound covering every allowed path. If enforcement is unavailable the host must decline the hard-budget run or obtain a revised budget policy. The preflight can offer smaller batches, bounded shapes, supported precision changes, adapters, recomputation or host offload, with a new estimate and a description of changed experiment conditions.

### 9.4 Interoperability, distributed execution and library surface

The Python bridge exposes checked functions and model entry points, explicit host capability grants, and tensor exchange with device, dtype, layout, ownership, lifetime and synchronization rules. An implementation may use DLPack for compatible tensor exchange. Unsupported layout or device transfer either produces a diagnostic or performs an explicitly authorized conversion that appears in the report. A foreign kernel declares its signature, effects, artifact identity, target/ABI requirements, differentiation behavior and pure AXL reference where it claims numerical parity. The host controls admission and isolation. A declared capability cannot attest to the behavior of arbitrary native code.

Distributed execution extends the same semantics with a logical mesh, explicit mapping to physical workers, per-axis partition or replication, divisibility/padding policy and reported collectives. A plan declares collective order, reduction precision, synchronization and checkpoint boundaries. A distributed checkpoint includes shard placement, participating workers, random streams and the consistent global step. A restore to a different topology requires an explicit remapping with a separately validated replay claim. A reference implementation may reject distributed execution while accepting a portable unsharded model.

| Library family | Required declarations for implemented operations |
|---|---|
| Scalar, tensor, reduction and linear algebra | Shape and dtype rule, broadcasting, accumulator and result types, alias/effects, reference and exceptional cases. |
| Neural network, loss and optimization | Above rules plus mask and empty-input behavior, differentiability, numerical stability, trainability, state updates and reduction/normalization policy where relevant. |
| Random, data and metrics | Key consumption, data provenance, determinism, applicable capabilities, and the meaning and scope of reported measurements. |
| Quantization, adapters and collectives | Format and packing or composition rules, target requirements, reference or declared approximation, and any communication or synchronization. |

The bootstrap path needs tensor construction, scalar arithmetic, reshape/transpose, a reduction, matmul, a differentiable loss and one optimizer. Add embedding lookup, a context-mixing operation or its lower-level building blocks, masking, and evaluation metrics for the sequence-model experiment. Version and lock implemented operation definitions independently; a library addition does not require a dedicated vocabulary token. A build report lists all resolved definitions and active features so a second implementation can determine whether it can replay, interpret, or only inspect the model.

### 9.5 Portable operator profile and backend reports

The L1 baseline includes binary64 elementwise addition and multiplication, reduction, rank-two matmul, reshape/transpose, scalar extraction, mean squared error over nonempty inputs, and SGD as exercised in §§12–13. Float operations in the binary64 reference baseline round to nearest with ties to even after each specified operation; reductions visit logical row-major order starting from positive zero. The baseline matmul visits each inner index in ascending order, multiplying and adding as separate operations. Other supported dtypes use their registered accumulator and rounding points. An optimized target using fusion or a reordered reduction reports its reference and acceptable deviation. Elementwise transcendental operations and the distribution samplers must pin a reference and exceptional-case policy in their own profiles.

A model-design implementation should also provide embedding/gather, stable softmax and cross-entropy, a causal scan or masked attention, and deterministic evaluation metrics. For the standard masked-attention profile a boolean true entry means eligible, normalization operates over eligible keys only, and a fully masked query returns a zero context vector with zero derivative to the masked keys/values. The stable definition subtracts the maximum eligible finite logit before exponentiation. An empty set of eligible keys takes the explicit zero-context branch before a maximum or division. Specify a separate policy for exceptional unmasked logits. This makes the outcome for left padding and empty sequences testable. A model can choose another behavior by importing a different declared operator.

A build report records front-end and registry versions, model/function identities, target features, shape bucket and guards, schedule and physical placement, inserted transfers/collectives, contract modes, rematerialization and buffer-donation choices, resource estimate and assumptions, locked tuning results, unsupported operations, and artifact identities. Runtime measurement adds observed allocations/peak, device and time interval, execution or fallback path, and relevant uncertainty. Automatic fallback to a different device or numerical mode requires the run policy to authorize it and must be visible in the manifest.

<a id="axl-10"></a>

## 10. Architecture search and behavioral contracts

An architecture search starts with a model revision, a component the agent may replace, and a description of the behavior the resulting model should exhibit. The S1 architecture-search profile builds on E1 experiments and the graph editing API. It adds records and checker operations over the canonical program. The tables below define their logical fields. Human Projection syntax may use the general record and extension forms.

### 10.1 Declare a design region

| Field of `DesignRegion` | Required meaning |
|---|---|
| Anchor | Baseline revision and component reference. The region has one boundary with named input, output and state ports. |
| Interface | Tensor types, axes and dimension constraints, effects, ownership, state inputs/outputs and their initializers. Time-dependent models may declare batch-forward and single-step interfaces with an agreement contract. |
| Obligations | References to type, resource, numerical or behavioral contracts. Each specifies where and when evidence is due. |
| Variation | Permitted operations, fixed components, bounds on the size of a replacement and any parameter-sharing constraints. A region may allow composition from approved primitives as well as named candidates. |
| Search space | Discrete choices, bounded integer ranges, conditional choices or a supplied proposal generator. Record the generator version, seed and candidate limit for reproducible searches. |

**DES-01.** A candidate is an atomic graph-edit transaction against the region's baseline. Resolving the anchor, binding its ports, checking captures and computing affected dependents happen before commit. Immutable values may enter through declared ports. An undeclared capture of state, effects or trainable parameters fails the boundary check. If the agent changes a shared definition, every use outside the region must continue to refer to the original definition unless the experiment authorizes the broader edit. The report identifies all affected uses.

**DES-02.** A dry run returns the candidate's canonical identity when derivable, interface checks, unresolved obligations, requested external resources, estimated cost with its assumptions, and the change in existing evidence. An unmet mandatory structural constraint makes the candidate ineligible. A deferred training-quality test makes it eligible for the stage authorized to collect that evidence. Unsupported analysis returns an explicit unknown with the missing information. Host policy decides whether a bounded trial is feasible. An estimate alone cannot certify that memory or time will stay below a hard limit.

**DES-03.** Finite enumeration requires bounded choices, a deterministic enumeration order and a policy for canonical duplicates. Deduplicate equivalent canonical candidates under the same baseline and experiment context while preserving the history of proposals. Algebraic equivalence or equivalent training behavior requires separate evidence. Generator-based search must have a host-enforced stopping budget. A search report must identify which candidates the generator visited and the conditions under which it stopped.

For a sequence mixer, the interface might accept `Tensor[B,T,D; f32]` and return the same type, allow access to earlier positions, forbid dependence on later positions and impose a memory budget. A masked attention block, a recurrent block or an agent-authored subgraph can occupy that region. An incremental decoder adds explicit cache ports and a test comparing stepwise output against batch-forward output. Preserving shape alone supplies no evidence of causality or cache agreement.

### 10.2 Model surgery and analysis boundaries

**DES-04.** A surgery operation declares its preconditions, changed components, migration record (Section 8), affected contracts and claim class. The classes are function-preserving at initialization, approximate within a declared comparison, and intentionally behavior-changing. A preservation claim names the input domain, execution mode, state, numeric policy, time of comparison and supporting proof or tests. Agreement before the first optimizer update gives no evidence about later updates. A composition of approximate operations must derive a bound for the composition or measure the composite candidate.

**DES-05.** New components may use the same core primitives as existing library components. An external operation or a region whose numerical behavior the checker cannot analyze must identify the unknowns and propagate them into dependent reports. Capability, budget and data-access checks apply at every boundary. A permission grant for foreign code alone supplies no facts about its numeric behavior or internal data dependencies. A strict stage requiring such facts must decline execution or use a supported implementation whose obligations can be discharged.

### 10.3 Define behavior through related inputs and outputs

**DES-06.** A `BehaviorContract` records an ID, target output or model region, applicable stage and execution mode, input domain or fixture generator, intervention, relation or scorer, numerical/statistical policy, failure criterion and evidence access policy. A property that should hold by construction can be checked before training. A learned capability names the training conditions and the evaluation stage at which it is meaningful. Empirical results record sample counts, seeds or protected dataset references, score, uncertainty where applicable and the exact evaluated artifact. A finite test earns a `tested` label only for its declared scope.

The two contracts below exercise complementary properties of a causal sequence model. Index positions from zero and hold preprocessing and inference mode fixed.

| Contract | Input generation and observation | Acceptance rule |
|---|---|---|
| Future-token invariance | Generate paired sequences of equal length with identical tokens and positions through index `t` and varied tokens after it. Evaluate logits through `t` with deterministic inference or explicitly paired randomness. | All observed pairs meet the declared numeric tolerance. Record tested lengths and boundary indices. A structural proof may establish a larger scope for supported operations. |
| Prefix recall | Use sequences containing an earlier value and a fixed final query token. Draw the value uniformly from a declared set. Construct paired cases with different values and identical distractors and query. The final prediction should recover the earlier value. Supply labels only to the scorer during evaluation. | On fresh evaluation cases, meet the predeclared accuracy threshold and paired-case criterion. Record the number of value choices, chance baseline and uncertainty under the sampling plan. |

A positionwise model can satisfy future-token invariance while producing identical final predictions for both members of each recall pair. A failed development probe should return a small reproducible input pair where policy permits, the changed positions, target outputs and observed discrepancy. Preserve relevant failures as versioned regression fixtures. For sealed evaluation cases, the evaluator releases only the results permitted by the experiment.

### 10.4 Give the agent a bounded view of the graph

**DES-07.** Queries for input dependencies, possible gradient paths, shared state and invalidated checks return a revision-scoped graph slice, stable references within that revision, analysis assumptions and unresolved boundaries. A structural gradient path establishes reachability. A claim about a nonzero gradient for a specific input requires an observation or a stronger proof. For example, a zero observed gradient is consistent with a reachable parameter on an inactive branch.

**DES-08.** Record proposed edits, rejected edits, diagnostics, repairs and subsequent run outcomes as linked events under the trace policy. A trace distinguishes successful validation, measured improvement, failed hypothesis and missing outcome. The host controls export and permitted content. Repair suggestions and agent-supplied explanations remain attributable statements. Reviewers can inspect supporting observations separately. Index events by baseline, transaction and candidate so authorized clients can retrieve failure fixtures and compare repairs. Reusing an observation requires a matching artifact, evaluated dependencies, test definition and execution conditions, or an explicit transfer proof with its scope. Keep invalidated observations in history and mark them stale for the new candidate. Reuse traces for training only under the applicable data grants and exclude protected evaluation examples and outputs that would reveal them.

<a id="axl-11"></a>

## 11. Experiments and evidence

The E1 profile defines an experiment as a versioned comparison specification. A trial is one execution of one candidate under stated conditions. The experiment may be rerun, reviewed or replayed against pinned artifacts. A fresh run receives its own trial identifier.

### 11.1 Experiment and trial records

| Record | Required fields |
|---|---|
| `Experiment` | Version and identity, baseline revision, allowed variants or design regions, stated hypothesis, training and evaluation configuration, capabilities, stage policy, comparison plan, stopping rules, permitted evidence disclosures. |
| `Stage` | Role, eligibility checks, scope of training and evaluation data, starting state, resource allowance, promised outputs, advance/stop rule and disposition of unused budget. |
| `Trial` | Experiment, candidate and stage references, attempt identity, resolved configuration, initialization or parent checkpoint, state migration, seeds, input order, target, artifact identities and event sequence. |
| `Observation` | Metric or contract, artifact and inputs evaluated, comparator if any, statistics, scope, evidence label, collection method, environment and observed resource consumption. Cost estimates and measurements carry their own classification. |
| `Decision` | Inputs considered, declared rule and its version, resulting action, reason, responsible actor, scope of any authorized exception and evidence visible to the reviewer. |

**EXP-01.** Freeze the meaning of the baseline, metric, data splits, comparison plan and decision rules when the experiment is registered. An amendment creates a new revision and records whether relevant results were visible when it was made. A traceable trial proceeds from proposed to admitted, running and a terminal status of completed, failed, cancelled or budget-exhausted. Admission may instead reject a proposal with a diagnostic. Retrying records a new attempt linked to the previous one. Resuming must record the checkpoint and consumed resources. Retain failure records even when another attempt succeeds.

### 11.2 Host-enforced budgets and evaluation integrity

**EXP-02.** Compute, time, storage and data-access limits refer to host-issued capability values with units, owner, accounting rule and scope. Admission reserves budget across concurrent attempts atomically. Settlement charges actual usage according to the declared accounting rule and releases unused reservations. Crashes require reconciliation before the reservation is reused. Count tuning, failures and discarded candidates according to the registered budget. Declare any meter resolution and enforcement latency. A backend that cannot enforce a requested hard bound must reject the request for that execution profile or obtain a revised policy from the authority. An agent cannot increase its allocation by creating a child experiment.

**EXP-03.** Each split carries a dataset identity, version, role, provenance and access policy. Training may consume the training split. Selection may use authorized validation observations. A final evaluator operates on the sealed test split and records every access, artifact and result disclosure, including repeated accesses across linked experiments under the same policy. Declare training-set diagnostics explicitly so they can be reported under their proper scope. Host-assigned labels establish access boundaries. Independence between examples requires additional evidence. Record preprocessing fit inputs, deduplication method, near-duplicate or group overlap checks where appropriate, and known limitations.

Keep evaluator code, acceptance thresholds, grants, scoring data and budget accounting under a separately authorized identity. A proposal to revise them is auditable and takes effect through a new authorized revision. References or hashes can replace sensitive data in manifests. Underlying access and retention policies apply to fixtures, traces, checkpoints and telemetry.

### 11.3 Compare variants and attribute results

**EXP-04.** The comparison engine computes the actual differences between resolved trial inputs. It reports changes in model, trainable parameters and migration, initial weights, optimizer, data and ordering, tokenizer or preprocessing, stopping rules, backend, numeric mode and compute allowance. Record intentionally varied factors, matched factors, observed nuisance differences and unknowns. A paired plan specifies which components share data order and random streams, how independent repetitions are sampled, and how dispersion and uncertainty are calculated. Equal nominal seeds across architectures need explicit stream mapping to support claims about matched randomness.

If a trial widens a model and changes its tokenizer, the observed difference applies to the combined intervention. A design with original and widened models crossed with old and new tokenizers can estimate each contribution and their interaction, when the runs are comparable and the metric is meaningful under both tokenizers. The plan must define the unit of comparison and budget, since equal token counts under different tokenizers may represent different amounts of source text. Token-level perplexity with incompatible units requires an explicitly shared normalization or another agreed metric.

**EXP-05.** Every comparative claim links to its underlying trials, repetitions, scoring policy, uncertainty and any selection or early-stopping rule. Incomplete outcomes, timeouts and failed seeds must be visible. Confounded comparisons remain reportable with the appropriate joint scope. A formal claim that one edit caused a gain requires the experiment's stated design assumptions and supporting comparisons to be visible for review.

### 11.4 Stage budgets, telemetry and evidence promotion

**EXP-06.** A stage may authorize a bounded forward/backward probe, a short warm-start run, longer fresh training or independent final evaluation. Stage transitions cite the deciding observations. Evidence includes checkpoint inheritance, dataset fraction, count and unit of training, evaluation conditions and numeric mode. A warm-start probe may justify more compute. A claim about fresh training requires matching evidence. When early elimination is used, record all eliminations and, if specified by policy, reevaluate a sample of discarded candidates to measure how often the shortcut misses stronger ones.

**EXP-07.** Health telemetry records a metric, window, trigger, step, target, affected tensor or region and checkpoint reference when available. Examples include nonfinite loss, gradient overflow, inactive units and divergence from a baseline. Observable changes to training, such as applying clipping, restoring weights or changing the learning rate, create recorded interventions and count against the budget. Routine observation may use a host-managed side channel under a declared policy. Its availability, overhead and effect on replay claims must be reported.

**EXP-08.** The run manifest binds program execution and audit identities, dependency lock, toolchain, backend, hardware and driver, schedule and tuning choices, data and preprocessing identities, stream allocation, starting state, checkpoints and cursor, precision and determinism policies, migration record, budget ledger, logs, observations and artifacts. Include all material unknowns and declared omissions. The audit view shows each edit, rationale, measured and estimated costs, changed obligations, evidence and its scope, unresolved issues and final disposition. A reviewer must be able to follow an accepted claim back to the evaluated artifact and distinguish a replayable observation from a proposed next trial.

**Conformance cases for the design and experiment profiles.** Reject an undeclared write outside a region. Identify exactly which recall pair a positionwise model fails on a development split. Carry unknown dependency information across an opaque operator. Reject a request to release a sealed example to an unauthorized agent. Preserve a concurrent reservation after an ambiguous worker failure until reconciliation. Label the joint model/tokenizer result with both factors. Reject a fresh-training claim supported solely by warm-start evidence. Each case should assert the diagnostic or observation and the resulting durable state.

<a id="axl-12"></a>

## 12. Worked design from model to evidence

### 12.1 A small computation with known answers

This is valid HP in the bootstrap subset as well as in the proposed core. It is useful for checking parser, binder, elementwise rules, evaluator and error reporting before implementing learning.

```axl
module demo.vector @v0_2
fn stepN: dim (`x: Tensor[N; f64], w: Tensor[N; f64]`) -> Tensor[N; f64] {
    let p = x * w
    return p + x
}
```

For `x = [1, 2]` and `w = [3, 4]`, the output must be `[4, 10]`. With the scalar loss equal to the sum of this output, the gradients are `dw = [1, 2]` and `dx = [4, 5]`. A gradient-descent step with step size `0.25` and only `w` trainable gives `w_new = [2.75, 3.5]` and a new loss of `12.75`, down from `14`. These values are exactly representable in binary64. They provide a small L1 test whose expected answers are independent of the backend. The bootstrap in Appendix A implements the forward calculation and shape checks. AD and optimizer checks belong to the subsequent L1 implementation.

A valid call may bind `N` to zero; the forward result then has zero elements. If `x` has two elements and `w` has one, entry-point binding fails before arithmetic. If the declaration changes only `w` to an independent symbolic dimension `M`, the addition/multiplication path cannot assume `M = N` from one coincidentally matching call.

### 12.2 An agent designs a model that uses context

**Task.** A query token must recall a bit encoded earlier in a sequence. Generate inputs in pairs. In each pair the first input token encodes 0 or 1, and all intervening distractors and the final query token are identical. The corresponding labels are 0 and 1. Keep the label in a separate scoring field, outside the model's inputs. Define the task generator, vocabulary, training budget, trials and pass criterion before comparing candidates.

**Baseline model.** Token embedding → positionwise feed-forward block with a residual connection → two-class readout at the query position. By construction the baseline sees identical input at that position in both members of each pair. A deterministic, positionwise model evaluated on complete balanced pairs can answer at most one member of each pair correctly, hence at most 50% accuracy. It can still compile, differentiate, and reduce a training loss. This provides a diagnostic with a known cause.

**Editable region.** Allow the agent to replace the positionwise block while retaining its input/output shape `[batch, time, width]`, causal information flow, and declared parameter and compute budgets. Legal candidates include a causal recurrent scan and masked attention. A newly composed AXL function with the same interface is eligible. The host supplies the sealed evaluator, while the agent can inspect development cases and dry-run its proposed edits.

| Step | Agent or host action | Evidence visible to the reviewer |
|---|---|---|
| Inspect | Query which input positions can reach the query readout. | The baseline path is positionwise. If analysis of a later candidate reaches an opaque operation, that dependency is marked unknown. |
| Propose | Replace the block, record a hypothesis, and ask for a dry run. | Typed edit, changed paths, shape obligations, parameter delta, estimated memory, and checks invalidated by the replacement. |
| Probe | Test earlier logits while perturbing only future tokens. Test recall on fresh development pairs after training. | A failure supplies the input pair, query position and discrepant outputs. Invariance alone also passes for a constant model, so the recall check is essential. |
| Compare | Train candidate and baseline under the declared comparison policy. Fix data streams where appropriate and record the actual resource use. | Per-run identities, seed-level differences, failures and uncertainty. |
| Decide | Select via development evidence and evaluate under the protected final protocol. | Held-out score, total spend including discarded candidates, migrations and audit record. |

For the future-token perturbation test, include a query at an interior position or append a controlled suffix and observe the earlier prediction. Comparing the last position of a sequence with no following tokens would make this test vacuous. The experiment must also check that changing suffixes did not change input length, mask, mode, or random draws in ways that confound the comparison.

One possible acceptance policy is to set a development quality threshold and a minimum improvement over the paired baseline before running any trials. Exact thresholds, split sizes, budgets and uncertainty methods are experiment parameters. Record them with their version. A review may say that the trained candidate solved the specified generator at the stated budget. A claim about long-context natural language requires a different evaluation.

### 12.3 A hardware-constrained fine-tuning task

A second acceptance task starts with a frozen base model and an adapter. The agent selects target layers and proposes increasing rank. A dry run reports added trainable parameters, changed scaling, optimizer-state growth, expected activation/workspace demand, and any unsupported kernels. Measured memory from an earlier configuration is identified as such. It cannot certify the new configuration.

Check the base digest and alias map before and after a nonzero update; check that at least one intended trainable value changed. Reload the checkpoint, merge only under the declared merge rules, and evaluate a representative input before and after each conversion. A GGUF export only earns the target-execution claim after the named consumer loads the exported architecture and produces results under the comparison policy. This single task exercises search, static checking, actual training, state preservation, and interoperability on a constrained device.

<a id="axl-13"></a>

## 13. Building an implementation

### 13.1 Conformance levels and profiles

Levels are cumulative. Optional profiles add orthogonal capabilities. A build must advertise its supported dtypes, operators, layouts, shape forms, devices and profile versions. A vendor extension must have a namespaced schema and an observable unsupported-feature response. A small implementation can implement and honestly identify a subset before it qualifies for a level.

| Claim | Minimum deliverable |
|---|---|
| L0 · Representation and checking | CT/TS/HP round trips, deterministic identity and lock resolution; core scope, type, shape, ownership and effect checks; read/query and atomic edit validation; structured diagnostics. Operates without a device backend. |
| L1 · Reference execution | L0 plus the specified reference arithmetic for a published baseline operator set, pure function/control execution, forward/reverse AD for its differentiable operations, runtime checks and test records. |
| L2 · Optimizing backend | L1 plus at least one optimized target, checked schedules, bounded autotuning, shape/target planning, locked replay, numerical parity tests, and machine-readable build reports. |
| L3 · Distributed execution | L2 plus meshes, sharding, collectives, declared pipeline support, consistent distributed checkpoint/resume, and tests on the claimed topology. |
| E1 · Experiments | L1 or higher plus a host implementing protected split access, persisted manifests, budget accounting/enforcement, comparison policies and scoped evidence. |
| S1 · Architecture search | E1 plus typed replaceable regions, dry runs, intervention and migration records where applicable, behavioral checks, and promotion between declared trial stages. |
| A1 / Q1 · Adapters / quantization | Independently declared. A1 identifies base weights, trainability, composition and migration. Q1 identifies supported storage/compute formats, quantizers, conversion policies, parity evidence and consumer capabilities. Execution claims also require an executor. |
| X1 · Exchange / foreign interfaces | Versioned bridge and tensor mapping; advertise import, export, foreign kernels and runtime reload separately. The first practical reference distribution should implement a Python bridge and safetensors mapping. |

### 13.2 Build order and exit criteria

| Milestone | Components to build | Exit criterion |
|---|---|---|
| 1. One real function | Source reader, name resolver, tensor checker, CPU evaluator and diagnostic serializer. | Run the Appendix A program and distinguish a static type conflict from a runtime input-shape conflict. |
| 2. One common representation | Core node registry, deterministic encoder, parser/projector, symbol and lock tables; immutable revision store, queries, atomic edits and edit traces. | Two equivalent projections produce the same semantic digest. A stale edit fails without changing the published revision. |
| 3. One real training step | Declared-dtype interpreter, differentiable operator registry, AD, SGD, parameter store, test runner; one Python bridge for comparison. | Match the exact outputs, gradients, weight update and new loss in §12.1. Replay checkpoint/resume on a separately seeded stochastic fixture. |
| 4. One architecture experiment | Experiment host, split grants, masks or scan, region editing, cost reports, behavioral tests, paired comparison and review projection. | Detect the baseline's failure in §12.2 and run a candidate under the same policy. A disappointing score is a valid recorded outcome. |
| 5. One optimized and one exported model | First backend lowering, kernel registry, target descriptor, locked schedules, migration, adapter packaging and named consumer reload. | Meet parity on declared shapes; report measured memory; produce separate interchange, model-parity, and target-execution outcomes for §12.3. |
| 6. Wider deployments | Expand dynamic/ragged support and operator profiles; add other accelerators, distributed execution and optional tokenizer integration. | Pass profile-specific fixtures, publish unsupported cases and reproduce the declared cross-implementation interchange results. |

Recommended internal interfaces are a registry lookup, a parse/project/encode service, a checker, an immutable graph store, an interpreter with a replaceable backend, and a separate experiment host. A minimal host can persist immutable files and a small transaction database. It should write artifacts under temporary identities, validate all referenced digests, and publish a complete revision or trial exactly once. An interrupted run retains its last completed checkpoint and a distinct interrupted status.

A useful first command-line surface is `check`, `project`, `inspect`, `edit --dry-run`, `run`, `test`, `experiment`, and `replay`. Each should offer machine-readable output. A command that executes code must use the same host grants and checks as the API. CLI spelling is an implementation choice. The underlying outcomes and artifact identities must agree.

### 13.3 Minimum reference operators for the first training milestone

These contracts define a small interoperable training fixture. A full registry also records signature, dtype constraints, dimension rule, effects, differentiability, reference implementation, exceptional cases and revision for each operation.

| Operation | Reference behavior and derivative |
|---|---|
| Elementwise `add`, `mul` | On equal shapes and float dtypes, compute elementwise. For a cotangent `g`, gradients are `(g, g)` and `(g*b, g*a)`. Extended broadcasting reduces gradients along axes expanded in the forward pass. |
| `sum_all` | Sum elements into a rank-zero tensor. An empty sum has the additive identity. Broadcast its cotangent back to the input shape. Make scalar extraction explicit at an interface expecting a scalar. |
| Two-dimensional `matmul` | Contract the shared inner dimension. With upstream `G`, the gradients are `G @ transpose(B)` and `transpose(A) @ G`. Apply declared accumulator, result and gradient dtypes. |
| `reshape` and `transpose` | Reshape preserves logical element order and element count. Transpose names a permutation. Backward uses the original shape or inverse permutation. |
| Mean squared error fixture | In the f64 fixture, take the mean of squared prediction errors over a nonempty identified set of elements. Reference gradient w.r.t. prediction is `2*(prediction-target)/count`. Empty selection is a structured error under this fixture. |
| SGD | For each trainable weight, compute `w_next = w - lr*g` at the declared update precision. The baseline has no momentum or decay. Preserve frozen tensors and tied references. |

<a id="axl-14"></a>

## 14. Acceptance, compatibility and open work

### 14.1 Release fixtures

Each conformance release should package the input program or graph, lock, capability grants or denials, inputs, expected value or diagnostic, reference mode and comparison policy. Exact tests use fixed expected values. Statistical tests publish their protocol. A release must distinguish tests passed, skipped with a reason, and unsupported by the claimed profile.

| Fixture | Expected observation |
|---|---|
| Identity and round trip | Renaming a local or editing intent preserves the semantic identity; an audit-relevant change alters the audit identity. Changing a used constant changes the semantic identity. Full TS preserves metadata. |
| Transaction and concurrent writers | A valid multi-edit publishes one revision. Replaying the same successful request returns the recorded result. An edit based on a stale revision cannot overwrite another writer's work. |
| Shape and authority | A dynamic guard failure identifies its node and observed extents. A forbidden resource access fails at the boundary. An unchecked extension cannot grant itself access. |
| Precision and reference | An explicitly rounded lower-precision operation can pass its declared-dtype reference and show a measurable difference against a high-precision reference. Both facts remain visible. |
| Key consumption and AD | Reusing a consumed key is rejected. Separately split model and data keys pass. Check the exact gradients in §12.1 and a finite-difference fixture for a user-defined backward rule. |
| Scheduling and cache | Lock the selected winner before deterministic rebuild. Changing an operator revision, reference policy, target ABI, or test generator invalidates the dependent artifacts or evidence. |
| Training and surgery | Resume from a complete checkpoint, account for shared tensors once, and detect an adapter rank change that alters the old contribution through rescaling. |
| Search and budget | Reject prohibited test access and stop or decline work beyond the host's enforceable cap. A cheap warm-start result remains distinguishable from a full-budget cold-start result. |
| Behavioral evidence | In §12.2 a positionwise baseline can pass future invariance and still fail recall. A deliberately future-reading variant should fail the interior-position perturbation test. |
| Interchange | A valid weight container can earn tensor-interchange success while target execution remains unchecked or fails with a named unsupported feature. |

### 14.2 Measuring whether AXL helps an AI author

Give the same authoring model equivalent development data, backend, hardware, time and experiment budgets. Compare ordinary Python/PyTorch, Python/PyTorch with comparable structured edits/checks, AXL through text, and AXL through the graph interface. Include a dedicated token vocabulary only when the evaluating model supports it. Publish any differences in training exposure, prompt guidance, tool-call overhead, and compiler caching. Use held-out tasks and repeat across seeds.

Score repair, architecture design, and deployment separately. Record task success, wrong-but-type-correct repairs, total input and output tokens, tool calls, human review time, elapsed time, GPU-minutes including failed trials, budget overruns, and held-out quality. Compare time and spend to the same quality target and report failures to reach it. For verifier-trace training, evaluate against the same unadapted base model on unseen task families; keep protected examples out of the trace corpus. The result may favor different interfaces for different jobs.

### 14.3 Migration and decisions intentionally left to measurement

| Earlier design question | Resolution in this draft |
|---|---|
| Must every operation be a tokenizer token? | Version the machine representation independently. Offer dedicated vocabulary entries as a measured optimization. |
| How does a human audit AI edits? | Provide parseable HP, an audit identity, an exact change view, and links from claims to the evidence and its scope. |
| Can all dimension obligations be static? | Separate provable symbolic conditions, guardable runtime conditions and unresolved obligations; surface the outcome. |
| Can a single tolerance test justify optimization? | Bind evidence to its numerical reference, shapes, coverage, gradients where applicable and target. |
| Can a program hash reproduce a training run? | Record build, schedule, checkpoint, data, environment and experiment identities separately. |
| How should the agent design a different model? | Declare editable regions, behavioral goals, migration policies, comparison conditions, and the evidence required to promote a candidate. |
| What can remain experimental? | Choice of dedicated vocabulary, solver sophistication, statistical stopping policy, additional quantization families and cross-device optimization. Each extension requires a declared version and testable behavior. |

A 0.1 reader should import the original artifact under its original semantics, retain its digest, and emit a migration report. The report must identify changes in literal handling, inferred or declared precision, key consumption, shape guards, determinism claims, token vocabulary, and any run whose evidence needs renewal. Imported artifacts receive 0.2 identities only after re-elaboration and validation. Extension registries and a public conformance corpus should be versioned alongside the specification before claiming independent interoperability.

<a id="axl-code"></a>

## Appendix A. Runnable bootstrap interpreter

Save the Python listing below as `axl_bootstrap.py`. It uses the Python 3 standard library. To run a file, save the program from §12.1 as `step.axl` and the following input as `inputs.json`.

```json
{"x":[1,2],"w":[3,4]}
```

```text
python axl_bootstrap.py --self-test
{"passed": 3}

python axl_bootstrap.py step.axl inputs.json
[4.0, 10.0]
```

The bootstrap compiles one named function to an ordered list of typed arithmetic instructions and executes it. It accepts finite f64 scalars or rank-one tensors with named dimensions, immutable bindings, parentheses, and same-type addition and multiplication. Its self-tests cover successful evaluation, a mismatch between declared symbolic dimensions, and incompatible concrete inputs. The listing makes the first implementation milestone reproducible. The registry, canonical encodings, audit protocol, AD, training and accelerator execution remain implementation work beyond this subset.

```python
"""AXL 0.2 teaching subset. Run with --self-test or SOURCE.axl INPUT.json."""
import json
import math
import operator
import re
import sys
from pathlib import Path

IDENT = r"[A-Za-z_][A-Za-z_0-9]*"
LEXER = re.compile(r"//[^\n]*|\s+|->|" + IDENT + r"|[\[\]{}():;,.@=+*]|.")
RESERVED = {"module", "fn", "dim", "Tensor", "f64", "let", "return"}
OPS = {"+": operator.add, "*": operator.mul}


class Fault(Exception):
    def __init__(self, code, message):
        self.diagnostic = {"code": code, "severity": "error", "message": message}
        super().__init__(message)


class Reader:
    def __init__(self, source):
        self.tokens = [t for t in LEXER.findall(source)
                       if not t.isspace() and not t.startswith("//")]
        self.i = 0
        self.dims = set()
        self.names = {}
        self.types = []
        self.instructions = []

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else "<end>"

    def take(self, word):
        if self.peek() != word:
            raise Fault("BOOT-PARSE", f"token {self.i}: expected {word}, got {self.peek()}")
        self.i += 1

    def name(self):
        word = self.peek()
        if not re.fullmatch(IDENT, word) or word in RESERVED:
            raise Fault("BOOT-PARSE", f"token {self.i}: expected an identifier")
        self.i += 1
        return word

    def read_type(self):
        if self.peek() == "f64":
            self.take("f64")
            return None  # Scalar; a tensor type is represented by its dimension name.
        self.take("Tensor")
        self.take("[")
        dim = self.name()
        if dim not in self.dims:
            raise Fault("BOOT-TYPE", f"undeclared dimension {dim}")
        for word in (";", "f64", "]"):
            self.take(word)
        return dim

    def bind(self, name, slot):
        if name in self.names:
            raise Fault("BOOT-NAME", f"duplicate binding {name}")
        self.names[name] = slot

    def atom(self):
        if self.peek() == "(":
            self.take("(")
            result = self.expr()
            self.take(")")
            return result
        name = self.name()
        if name not in self.names:
            raise Fault("BOOT-NAME", f"unbound name {name}")
        return self.names[name]

    def expr(self, minimum=0):
        left = self.atom()
        precedence = {"+": 1, "*": 2}
        while self.peek() in OPS and precedence[self.peek()] >= minimum:
            op = self.peek()
            self.take(op)
            right = self.expr(precedence[op] + 1)
            if self.types[left] != self.types[right]:
                raise Fault("BOOT-TYPE", f"operands of {op} require identical declared types")
            self.instructions.append((op, left, right))
            self.types.append(self.types[left])
            left = len(self.types) - 1
        return left

    def compile(self):
        self.take("module")
        self.name()
        while self.peek() == ".":
            self.take(".")
            self.name()
        for word in ("@", "v0_2", "fn"):
            self.take(word)
        self.name()
        if self.peek() == "[":
            self.take("[")
            while True:
                dim = self.name()
                if dim in self.dims:
                    raise Fault("BOOT-NAME", f"duplicate dimension {dim}")
                self.dims.add(dim)
                self.take(":")
                self.take("dim")
                if self.peek() != ",":
                    break
                self.take(",")
            self.take("]")
        self.take("(")
        params = {}
        if self.peek() != ")":
            while True:
                name = self.name()
                self.bind(name, len(self.types))
                self.take(":")
                params[name] = self.read_type()
                self.types.append(params[name])
                if self.peek() != ",":
                    break
                self.take(",")
        self.take(")")
        self.take("->")
        output = self.read_type()
        self.take("{")
        while self.peek() == "let":
            self.take("let")
            name = self.name()
            self.take("=")
            self.bind(name, self.expr())
        self.take("return")
        result = self.expr()
        self.take("}")
        if self.peek() != "<end>":
            raise Fault("BOOT-PARSE", "unexpected trailing input")
        if self.types[result] != output:
            raise Fault("BOOT-TYPE", "return value differs from the declared result type")
        return params, self.instructions, result


def number(value):
    if type(value) not in (int, float):
        raise Fault("BOOT-INPUT", "expected a JSON number")
    try:
        value = float(value)
    except OverflowError:
        raise Fault("BOOT-NUMERIC", "outside the finite f64 subset") from None
    if not math.isfinite(value):
        raise Fault("BOOT-NUMERIC", "outside the finite f64 subset")
    return value


def run(source, inputs):
    params, instructions, result = Reader(source).compile()
    if not isinstance(inputs, dict) or inputs.keys() != params.keys():
        raise Fault("BOOT-INPUT", "input keys must match the declared parameters")
    sizes, slots = {}, []
    for name, dim in params.items():
        value = inputs[name]
        if dim is None:
            slots.append(number(value))
            continue
        if not isinstance(value, list):
            raise Fault("BOOT-INPUT", f"{name} must be a vector")
        if sizes.setdefault(dim, len(value)) != len(value):
            raise Fault("BOOT-SHAPE", f"inconsistent runtime extent for {dim}")
        slots.append([number(item) for item in value])
    for op, left, right in instructions:
        a, b = slots[left], slots[right]
        if isinstance(a, list):
            slots.append(number(OPS[op (`x, y`)) for x, y in zip(a, b)])
        else:
            slots.append(number(OPSop (`a, b`)))
    return slots[result]


DEMO = """module demo.vector @v0_2
fn stepN: dim (`x: Tensor[N; f64], w: Tensor[N; f64]`) -> Tensor[N; f64] {
    let p = x * w
    return p + x
}"""


def self_test():
    inputs = {"x": [1, 2], "w": [3, 4]}
    if run(DEMO, inputs) != [4.0, 10.0]:
        raise RuntimeError("unexpected positive test result")
    mismatch = DEMO.replace("N: dim", "N: dim, M: dim").replace("w: Tensor[N", "w: Tensor[M")
    for source, values, expected in ((mismatch, inputs, "BOOT-TYPE"),
                                     (DEMO, dict(inputs, w=[3]), "BOOT-SHAPE")):
        try:
            run(source, values)
        except Fault as error:
            if error.diagnostic["code"] == expected:
                continue
            raise
        raise RuntimeError(f"expected {expected}")
    return {"passed": 3}


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--self-test"]:
            value = self_test()
        elif len(sys.argv) == 3:
            source, data = (Path(arg).read_text(encoding="utf-8-sig") for arg in sys.argv[1:])
            value = run(source, json.loads(data))
        else:
            raise Fault("BOOT-USAGE", "use --self-test or SOURCE.axl INPUT.json")
        print(json.dumps(value, allow_nan=False))
    except (Fault, OSError, ValueError) as exc:
        diag = exc.diagnostic if isinstance(exc, Fault) else Fault("BOOT-INPUT", str(exc)).diagnostic
        print(json.dumps(diag), file=sys.stderr)
        sys.exit(1)
```

## Appendix B. Design lineage and dependencies

| Source | Material integrated here |
|---|---|
| *AXL Core Language Specification 0.1.0-draft* | Canonical program identity, machine and human forms, type/effect system, ownership, explicit random state, differentiation, schedules, contracts, sharding, interop and conformance ladder. |
| *AXL Proposed Improvements* | Atomic changes, two numerical references, evidence labels, dynamic/ragged inputs, manifests, hardware preflight, adapter and quantization semantics, separate audit identity and export verification. |
| *AXL Proposals for AI-Driven Model Design* | Experiments and budgets, dry runs, verifier traces, typed surgery, health monitoring, split controls, protected evaluation, backend reuse and explicit unchecked regions. |
| Subsequent design review | Behavioral contracts, typed regions for new architectures, complete state migration, matched interventions and ablations, trial-stage promotion and dependency queries. |

The on-wire design adopts the core deterministic encoding rules for CBOR and the BLAKE3 hash function. The AXL domain prefixes, registry layouts, key derivation, and conformance fixtures are choices of this proposal. [RFC 8949, §4.2.1](https://www.rfc-editor.org/rfc/rfc8949.html#section-4.2.1) · [BLAKE3 specification](https://github.com/BLAKE3-team/BLAKE3-specs)
