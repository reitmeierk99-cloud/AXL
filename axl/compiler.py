"""Recursive descent from the Appendix A bootstrap, extended to typed calls and models."""
import json
import math
import re
from pathlib import Path

from .ir import Fault, Function, Instruction, OPS, Record, Quotient, IndexTensor, NamedExtent, axis_name, specialize_shape, parameter_axes
from .ir import compatible_extent, compatible_shape

IDENT = r"[A-Za-z_][A-Za-z_0-9]*"
NUMBER = r"-?(?:[0-9]+(?:\.[0-9]+)?)(?:[eE][+-]?[0-9]+)?"
LEXER = re.compile(r'"(?:[^"\\\r\n]|\\.)*"|//[^\n]*|\s+|->|==|~=|>=|' + IDENT + "|" + NUMBER + "|.", re.S)
RESERVED = set("module fn model params forward Self dim Tensor f64 let return".split())
INFIX = {"+": (1, "add"), "*": (2, "mul"), "@": (3, "matmul")}


def match_type(formal, actual, mapping):
    if isinstance(formal, Record):
        if not isinstance(actual, Record) or formal.name != actual.name:
            raise Fault("E-TYPE", "Incompatible parameter record.")
        for (_, f), (_, a) in zip(formal.fields, actual.fields, strict=True):
            match_type(f, a, mapping)
        return
    if (isinstance(actual, Record) or (formal is None) != (actual is None)
            or isinstance(formal,IndexTensor) != isinstance(actual,IndexTensor)):
        raise Fault("E-TYPE", "Incompatible scalar, tensor or parameter record.")
    if formal is None:
        return
    if len(formal) != len(actual):
        raise Fault("E-SHAPE", "Incompatible argument rank.")
    for dim, extent in zip(formal, actual):
        expected = mapping.setdefault(dim, extent) if isinstance(dim, str) else dim
        if not compatible_extent(expected,extent):
            raise Fault("E-SHAPE", "Inconsistent dimension in call.",
                        expected=str(expected) if isinstance(expected,Quotient) else axis_name(expected),
                        actual=str(extent) if isinstance(extent,Quotient) else axis_name(extent))


class Reader:
    def __init__(self, source, filename, *, ancestors=(), cache=None, sources=None,asset_sources=None):
        self.source = source
        self.sources = sources
        self.assets = {}
        self.precision = 'f64'
        self.requested_device = 'cpu'
        self.asset_sources = asset_sources or {}
        self.config = None
        self.filename = str(filename)
        self.ancestors = (*ancestors, Path(filename).resolve())
        self.module_cache = {} if cache is None else cache
        self.direct_imports = []
        self.dependencies = {}
        self.owners = {}
        self.tokens = [(m.group(), m.start()) for m in LEXER.finditer(source)
                       if not m.group().isspace() and not m.group().startswith("//")]
        self.tokens.append(("<end>", len(source)))
        self.i = 0
        self.functions = {}
        self.models = {}
        self.stacks = {}
        self.model_dims = {}
        self.constants = {}
        self.dimension_rules = []
        self.targets = {}
        self.recipe_fields = {}
        self.recipe_parents = {}
        self.recipe_offsets = {}
        self.precision_offset = 0
        self.recipes = {}
        self.studies = {}
        self.experiments = {}
        self.tool_contracts = {}
        self.tool_fixtures = {}
        self.model_specs = {}
        self.adapters = {}
        self.merges = {}
        self.suites = {}
        self.behaviors = {}
        self.workflows = {}
        self.corpora = {}
        self.conversations = {}
        self.generations = {}
        self.text_specs = {}
        self.initializers = {}
        self.evaluations = {}
        self.comparisons = {}
        self.benchmarks = {}
        self.deployments = {}
        self.weight_imports = {}
        self.bindings = {}
        self.tests = {}
        self.test_spans = {}
        self.test_entry = None
        self.dims = set()
        self.active = None

    @property
    def token(self):
        return self.tokens[self.i][0]

    def export_names(self):
        return self.constants.keys() | self.functions.keys() | self.models.keys() | self.text_specs.keys()

    def source_digest(self):
        from .cli import digest
        from .modules import dependencies
        return digest([self.source, dependencies(self)]) if self.dependencies else digest(self.source)

    def location(self, offset=None, *, function=None):
        if function in self.owners:
            return self.owners[function].location(offset)
        k = self.tokens[self.i][1] if offset is None else offset
        return dict(source=self.filename, byte=len(self.source[:k].encode()),
                    line=self.source.count("\n", 0, k)+1, column=k-self.source.rfind("\n",0,k),
                    definition=self.active)

    def take(self, word):
        if self.token != word:
            raise Fault("E-PARSE", f"Expected {word}, found {self.token}.", "parse")
        self.i += 1

    def accept(self, word):
        if self.token == word:
            self.take(word)
            return True
        return False

    def name(self):
        word = self.token
        if not re.fullmatch(IDENT, word) or word in RESERVED:
            raise Fault("E-NAME", f"Expected identifier, found {word}.", "parse")
        self.i += 1
        return word

    def dim_params(self, outer=()):
        dims = list(outer)
        if self.accept("["):
            while True:
                name = self.name()
                if name in dims or name in self.constants:
                    raise Fault("E-NAME", f"Duplicate dimension {name}.")
                self.take(":")
                self.take("dim")
                dims.append(name)
                if not self.accept(","):
                    break
            self.take("]")
        return dims

    def extent(self):
        value = self.token
        if value.isascii() and value.isdigit():
            self.i += 1
            return int(value)
        value = self.name()
        if value in self.constants:
            return self.constants[value]
        if value not in self.dims:
            raise Fault("E-DIM", f"Undeclared dimension {value}.")
        return value

    def read_type(self, owner=None):
        if self.accept("f64"):
            return None
        if self.accept("Tensor"):
            self.take("[")
            shape = []
            if self.token != ";":
                while True:
                    shape.append(self.extent())
                    if not self.accept(","):
                        break
            self.take(";")
            integer = self.accept("i64")
            if not integer:
                self.take("f64")
            self.take("]")
            if integer and len(shape) not in (1,2) or len(shape)>4:
                raise Fault("E-RANK", "i64 supports ranks 1-2 and f64 supports ranks 0-4.")
            return IndexTensor(tuple(shape)) if integer else tuple(shape)
        key = owner if self.accept("Self") else self.name()
        if key not in self.models:
            raise Fault("E-MODEL", f"Unknown parameter type {key}.")
        formals = self.model_dims[key]
        if self.accept("["):
            actuals = [self.extent()]
            while self.accept(","):
                actuals.append(self.extent())
            self.take("]")
            if len(actuals) != len(formals):
                raise Fault("E-DIM", f"{key} expects {len(formals)} dimension arguments.")
        else:
            actuals = formals
            if any(d not in self.dims for d in actuals):
                raise Fault("E-DIM", f"Bind the model dimensions for {key}.params.")
        self.take(".")
        self.take("params")
        mapping = dict(zip(formals, actuals))
        def specialize(typ):
            if isinstance(typ, Record):
                return Record(typ.name, tuple((n, specialize(t)) for n, t in typ.fields))
            return specialize_shape(typ,mapping)
        return specialize(self.models[key])

    def fields(self, end, owner=None, init_rules=None, stack_owner=None):
        fields = {}
        while self.token != end:
            name = self.name()
            if stack_owner and name == "stack" and self.token != ":":
                prefix = self.name()
                self.take("=")
                self.take("[")
                pattern = [self.name()]
                while self.accept(","):
                    pattern.append(self.name())
                self.take("]")
                self.take("*")
                count = self.extent()
                if (not isinstance(count,int) or not 1 <= count*len(pattern) <= 1024 or
                        any(m not in self.models or self.model_dims[m] for m in pattern)):
                    raise Fault("E-STACK","Use declared concrete model types and 1 to 1024 layer instances.")
                names = []
                for i, model in enumerate(pattern*count):
                    field = prefix+str(i)
                    if field in fields:
                        raise Fault("E-NAME", f"Duplicate field {field}.")
                    fields[field] = self.models[model]
                    names.append(field)
                self.stacks[stack_owner,prefix] = tuple(names)
                if self.accept(","):
                    continue
                break
            if name in fields:
                raise Fault("E-NAME", f"Duplicate field {name}.")
            self.take(":")
            fields[name] = self.read_type(owner)
            if init_rules is not None:
                from .authoring import initializer, unsigned
                if isinstance(fields[name],Record):
                    if self.accept("seed_offset"):
                        init_rules[name] = unsigned(self)
                elif self.accept("="):
                    init_rules[name] = initializer(self)
            if not self.accept(","):
                break
        self.take(end)
        return fields

    def emit(self, op, args, typ, offset, detail=None):
        self.code.append(Instruction(op, tuple(args), typ, offset, detail))
        self.types.append(typ)
        return len(self.types)-1

    def apply(self, op, args, offset):
        types = [self.types[i] for i in args]
        if op=="paired_accuracy" and len(args)==3:
            op="paired_accuracy_by_id"
        if op in OPS:
            spec = OPS[op]
            if len(args)!=spec.arity or any(isinstance(t,Record) for t in types):
                raise Fault("E-ARGS", f"{op} requires {spec.arity} numeric operands.")
            if any(isinstance(t,IndexTensor) != (i in spec.index_operands) for i,t in enumerate(types)):
                raise Fault("E-TYPE",f"Wrong operand dtype for {op}.",location=self.location(offset))
            result = spec.infer(*types)
            if op=="merge_heads":
                heads,depth = axis_name(types[0][1]),axis_name(types[0][-1])
                widths = {r["name"] for r in self.dimension_rules if r["factors"]==[heads,depth]}
                if len(widths)==1:
                    result = (*result[:-1],self.constants[widths.pop()])
        elif op in self.functions:
            fn = self.functions[op]
            if len(args)!=len(fn.params):
                raise Fault("E-ARGS", f"Wrong argument count for {op}.")
            dims = {}
            for f,a in zip(fn.params.values(), types):
                match_type(f,a,dims)
            result = specialize_shape(fn.result,dims)
        else:
            raise Fault("E-CALL", f"Unknown or forward-declared function {op}.")
        return self.emit(op,args,result,offset)

    def atom(self):
        start = self.tokens[self.i][1]
        if self.token == "[":
            from .testing import literal
            from .runtime import input_shape
            value = literal(self)
            shape = input_shape(value)
            if len(shape) > 2:
                raise Fault("E-RANK", "Tensor literals support at most two dimensions.")
            return self.emit("literal:tensor", [], shape, start, value)
        if self.accept("("):
            idx = self.expr()
            self.take(")")
            return idx
        if re.fullmatch(NUMBER, self.token):
            raw = self.token
            self.i += 1
            if not math.isfinite(float(raw)):
                raise Fault("E-LITERAL", "Literal exceeds finite f64 range.")
            return self.emit("constant:"+raw, [], None, start)
        name = self.name()
        if self.test_entry is not None and name == "rerun" and self.accept("("):
            from .testing import rerun_expression
            return rerun_expression(self,start)
        if self.test_entry is not None and name == "grad" and self.accept("("):
            from .testing import gradient_leaf
            return gradient_leaf(self, start)
        if self.accept("."):
            if name in self.names:
                idx = self.names[name]
                while True:
                    field = self.name()
                    rec = self.types[idx]
                    if not isinstance(rec,Record) or field not in dict(rec.fields):
                        raise Fault("E-FIELD", f"Unknown field {name}.{field}.")
                    idx = self.emit("field:"+field, [idx], dict(rec.fields)[field], start)
                    if not self.accept("."):
                        return idx
            self.take("forward")
            name += ".forward"
        if self.accept("("):
            if name == "stack" and name not in self.functions:
                prefix = self.name()
                self.take(",")
                params = self.expr()
                self.take(",")
                state = self.expr()
                self.take(")")
                record = self.types[params]
                layout = self.stacks.get((record.name,prefix)) if isinstance(record,Record) else None
                if not layout:
                    raise Fault("E-STACK","Use a declared parameter stack.",stack=prefix)
                fields = dict(record.fields)
                for field in layout:
                    leaf = self.emit("field:"+field,[params],fields[field],start)
                    state = self.apply(fields[field].name+".forward",[leaf,state],start)
                return state
            if name=="repeat" and name not in self.functions:
                depth = self.extent()
                if not isinstance(depth,int) or not 1<=depth<=1024:
                    raise Fault("E-REPEAT","Use a concrete repeat count from 1 to 1024.")
                self.take(",")
                callee = self.name()
                if self.accept("."):
                    self.take("forward")
                    callee += ".forward"
                if callee not in self.functions:
                    raise Fault("E-REPEAT","Declare the repeated function first.",actual=callee)
                self.take(",")
                args = [self.expr()]
                while self.accept(","):
                    args.append(self.expr())
                self.take(")")
                state = args[-1]
                for _ in range(depth):
                    state = self.apply(callee,[*args[:-1],state],start)
                    if (type(self.types[state])!=type(self.types[args[-1]]) or
                            not compatible_shape(self.types[state],self.types[args[-1]])):
                        expected,actual = self.types[args[-1]],self.types[state]
                        axis = None
                        if isinstance(expected,(tuple,IndexTensor)) and isinstance(actual,(tuple,IndexTensor)):
                            axis = next((i for i,(a,b) in enumerate(zip(expected,actual)) if not compatible_extent(a,b)),
                                        min(len(expected),len(actual)) if len(expected)!=len(actual) else None)
                        raise Fault("E-REPEAT","A repeated function must preserve the state type and axes.",
                                    expected=str(expected),actual=str(actual),axis=axis,callee=callee,location=self.location(start))
                return state
            if name in OPS and OPS[name].layout:
                operand = self.expr()
                self.take(",")
                if name in ("rope","slice_last"):
                    from .testing import number
                    first = self.extent()
                    self.take(",")
                    second = number(self) if name=="rope" else self.extent()
                    self.take(")")
                    settings = (first,second)
                    return self.emit(name,[operand],OPS[name].infer(self.types[operand],settings),start,settings)
                if name=="expand_kv_heads":
                    heads = self.extent()
                    self.take(")")
                    return self.emit(name,[operand],OPS[name].infer(self.types[operand],heads),start,heads)
                if name == "split_heads":
                    heads = self.extent()
                    depth = self.extent() if self.accept(",") else None
                    self.take(")")
                    try:
                        layout = OPS[name].infer(self.types[operand],heads)
                    except Fault as exc:
                        exc.data["location"] = self.location(start)
                        raise
                    if depth is not None:
                        if depth!=layout[-1]:
                            raise Fault("E-HEADS","Width must equal Heads * HeadWidth.",expected=layout[-1],
                                        actual=depth,location=self.location(start))
                        layout = (*layout[:-1],depth)
                    else:
                        depths = {r["factors"][1] for r in self.dimension_rules
                                  if r["name"]==axis_name(self.types[operand][-1]) and len(r["factors"])==2
                                  and r["factors"][0]==axis_name(heads) and r["factors"][1] in self.constants}
                        if len(depths)==1:
                            layout = (*layout[:-1],self.constants[depths.pop()])
                    return self.emit(name,[operand],layout,start,heads)
                if name in ("cumsum","rms_norm"):
                    if name=="rms_norm":
                        scale = self.expr()
                        self.take(",")
                    self.take("axis")
                    self.take("=")
                    symbol = self.name()
                    shape = self.types[operand]
                    labels = [axis_name(d) for d in shape] if isinstance(shape,tuple) else []
                    if labels.count(symbol)!=1:
                        raise Fault("E-AXIS",f"Axis {symbol} must occur exactly once in an f64 operand type.",
                                    actual=[str(s) for s in labels],location=self.location(start))
                    axis = labels.index(symbol)
                    if name=="rms_norm":
                        self.take(",")
                        self.take("eps")
                        self.take("=")
                        if not re.fullmatch(NUMBER,self.token) or not 0<float(self.token)<math.inf:
                            raise Fault("E-EPSILON","eps must be a positive finite f64 literal.")
                        settings = (axis,float(self.token))
                        self.i += 1
                        self.take(")")
                        result = OPS[name].infer(shape,self.types[scale],settings)
                        return self.emit(name,[operand,scale],result,start,settings)
                    self.take(")")
                    return self.emit(name,[operand],OPS[name].infer(shape,axis),start,axis)
                if name == "time_at":
                    if not re.fullmatch(r"-?[0-9]+",self.token):
                        raise Fault("E-INDEX","time_at expects a literal integer position.")
                    position = int(self.token)
                    self.i += 1
                    self.take(")")
                    return self.emit(name,[operand],OPS[name].infer(self.types[operand],position),start,position)
                self.take("[")
                axes = []
                if self.token != "]":
                    while True:
                        extent = -1 if name == "reshape" and self.accept("-1") else self.extent()
                        if isinstance(extent,str) and (name != "reshape" or extent not in self.input_axes):
                            raise Fault("E-DIM", f"{name} requires a constant or, for reshape, a bound input dimension.",
                                        location=self.location(start))
                        axes.append(extent)
                        if not self.accept(","):
                            break
                self.take("]")
                self.take(")")
                try:
                    result = OPS[name].infer(self.types[operand], axes)
                except Fault as exc:
                    exc.data["location"] = self.location(start)
                    raise
                return self.emit(name, [operand], result, start, tuple(axes))
            args = []
            if self.token != ")":
                args.append(self.expr())
                while self.accept(","):
                    args.append(self.expr())
            self.take(")")
            return self.apply(name,args,start)
        if name not in self.names:
            raise Fault("E-NAME", f"Unbound name {name}.")
        return self.names[name]

    def expr(self, minimum=0):
        left = self.atom()
        while self.token in INFIX:
            precedence, op = INFIX[self.token]
            if precedence < minimum:
                break
            start = self.tokens[self.i][1]
            self.i += 1
            right = self.expr(precedence+1)
            left = self.apply(op,[left,right],start)
        return left

    def function(self, name, owner=None, outer=()):
        self.active = name
        if name in self.functions or name in OPS or name in self.models:
            raise Fault("E-NAME", f"Duplicate definition {name}.")
        self.dims = self.dim_params(outer)
        self.take("(")
        params = self.fields(")", owner)
        self.input_axes = parameter_axes(params.values())
        annotated = self.accept("->")
        result = self.read_type(owner) if annotated else None
        self.take("{")
        self.names = {n:i for i,n in enumerate(params)}
        self.types = list(params.values())
        self.code = []
        self.statements()
        self.take("return")
        start = self.tokens[self.i][1]
        output = self.expr()
        last, offset = self.tokens[self.i - 1]
        self.targets["return:" + name] = (start, offset + len(last))
        if isinstance(self.types[output], Record) or isinstance(result, Record):
            raise Fault("E-TYPE", "Returning parameter records is unsupported.")
        if not annotated:
            result = self.types[output]
        elif not compatible_shape(self.types[output],result):
            raise Fault("E-RETURN", "Return type disagrees with declaration.",
                        expected=str(result), actual=str(self.types[output]))
        self.take("}")
        self.functions[name] = Function(name, params, result, self.code, output)
        self.bindings[name] = dict(self.names)
        self.active = None

    def statements(self):
        from .testing import assertion, verify_statement
        while self.token in ("let", "assert") or (self.token == "verify" and self.test_entry is not None):
            if self.accept("let"):
                n = self.name()
                if n in self.names:
                    raise Fault("E-NAME", f"Duplicate binding {n}.")
                self.take("=")
                self.names[n] = self.expr()
            elif self.token == "verify":
                verify_statement(self)
            else:
                assertion(self)

    def training(self):
        from .recipe import Training, validate
        name = self.name()
        self.active = name
        offsets = self.recipe_offsets[name] = {"declaration": self.tokens[self.i-1][1]}
        if name in self.recipes:
            raise Fault("E-NAME", f"Duplicate training declaration {name}.")
        parent = self.name() if self.accept("extends") else None
        if parent is not None and parent not in self.recipes:
            raise Fault("E-RECIPE", "Extend a preceding training recipe.", actual=parent)
        self.take("{")
        fields = {}
        while self.token != "}":
            offset = self.tokens[self.i][1]
            key = self.name()
            offsets[key] = offset
            if key in fields:
                raise Fault("E-RECIPE", f"Duplicate training field {key}.")
            token = self.token
            if key=="objective":
                self.take("tool_turns")
                self.take("(")
                tool = self.name()
                self.take(")")
                if tool not in self.tool_contracts:
                    raise Fault("E-OBJECTIVE","Declare the objective tool first.",actual=tool)
                fields[key] = (tool,self.tool_contracts[tool])
            elif key=="fields":
                from .testing import string
                mapping = {}
                self.take("{")
                while not self.accept("}"):
                    field = self.name()
                    if field in mapping:
                        raise Fault("E-FIELD","Duplicate field mapping.",actual=field)
                    mapping[field] = string(self)
                fields[key] = mapping
            elif key=="parameters" and self.accept("native"):
                fields[key] = None
                fields["use_native"] = True
            elif key in ("corpus","validation") and token in self.conversations:
                fields[key] = self.name()
                fields.setdefault("turn_tables",{})[key] = self.conversations[token]
            elif key == "corpus" and not token.startswith('"'):
                name_ref = self.name()
                if name_ref not in self.corpora:
                    raise Fault("E-CORPUS", "Choose a preceding named corpus.", actual=name_ref)
                fields.update(corpus=name_ref, mix=self.corpora[name_ref])
            elif key in ("dataset","corpus","validation","parameters","from_model"):
                if not token.startswith('"') or len(token) < 2:
                    raise Fault("E-RECIPE", "Expected a quoted local dataset path.")
                try:
                    fields[key] = json.loads(token)
                except ValueError as exc:
                    raise Fault("E-RECIPE", "Invalid path string escape.") from exc
                self.i += 1
            elif key in ("loss","metric","tokenizer","documents","padding","text","adapter","optimizer","from_weights"):
                fields[key] = self.name()
            elif key=="context":
                extent = self.extent()
                if not isinstance(extent,int) or extent<1:
                    raise Fault("E-RECIPE","context requires a positive concrete dimension.")
                fields[key] = int(extent)
            elif key in ("trainable","exclude","group"):
                label = self.name() if key=="group" else None
                self.take("[")
                names = []
                while True:
                    path = self.name()
                    while self.accept("."):
                        if self.accept("*"):
                            path += ".*"
                            break
                        path += "." + self.name()
                    names.append(path)
                    if not self.accept(","):
                        break
                self.take("]")
                if label is None:
                    fields[key] = tuple(names)
                else:
                    from .testing import number
                    self.take("lr_scale")
                    scale = number(self)
                    groups = fields.setdefault("groups",[])
                    if scale<=0 or any(g[0]==label for g in groups):
                        raise Fault("E-GROUP","Use a unique group name and a positive LR scale.")
                    groups.append((label,tuple(names),scale))
            elif key=="select":
                fields[key] = (self.name(),self.name())
            elif key in ("epochs","batch_size","seed","lr","momentum","beta1","beta2","epsilon","weight_decay",
                         "patience","min_delta","accumulate","clip_norm","warmup","decay_to","eval_every"):
                integer = key in ("epochs","batch_size","seed","patience","accumulate","warmup","eval_every")
                pattern = r"[0-9]+" if integer else NUMBER
                if not re.fullmatch(pattern, token):
                    raise Fault("E-RECIPE", f"Invalid numeric value for {key}.")
                fields[key] = int(token) if integer else float(token)
                self.i += 1
            elif key == "shuffle":
                if token not in ("true", "false"):
                    raise Fault("E-RECIPE", "shuffle expects true or false.")
                fields[key] = token == "true"
                self.i += 1
            else:
                raise Fault("E-RECIPE", f"Unknown training field {key}.")
        if parent is not None:
            from .recipe import inherit_fields
            fields = inherit_fields(self.recipe_fields[parent], fields)
            self.recipe_parents[name] = parent
            self.recipe_offsets[name] = self.recipe_offsets[parent] | offsets
        # Keep declared inputs before expanding text contracts, adapters and defaults.
        self.recipe_fields[name] = fields.copy()
        if "text" in fields:
            spec = self.text_specs.get(fields["text"])
            if spec is None or {"context","tokenizer","documents","padding"} & fields.keys():
                raise Fault("E-RECIPE","Reference a declared text specification once.")
            fields.update(context=spec.context,tokenizer=spec.tokenizer,documents=spec.documents,padding=spec.padding)
            if spec.tokenizer=="byte_bpe":
                fields["portable_text"] = spec
        text_fields = {"corpus","validation","parameters","tokenizer","documents","padding","context"}
        if "from_model" in fields or "from_weights" in fields:
            if (not fields.get("from_model","ok").strip() or "parameters" in fields or
                    "from_model" in fields and "from_weights" in fields):
                raise Fault("E-RECIPE","from_model needs a model path and supplies all starting parameters.")
            text_fields.remove("parameters")
        if "from_weights" in fields:
            from .dataset import model_roots
            plan = self.weight_imports.get(fields["from_weights"])
            loss = self.functions.get(fields.get("loss"))
            if not plan or not loss or model_roots(self.functions[plan.entry])!=model_roots(loss):
                raise Fault("E-WEIGHTS","Select a preceding weights declaration for the same model roots.")
        if "dataset" in fields and fields.keys() & (text_fields-({"parameters"} if fields.get("use_native") else set())):
            raise Fault("E-RECIPE","Choose one dataset source per recipe.")
        required = {"dataset"} if "dataset" in fields or not fields.keys() & text_fields else text_fields
        if "adapter" in fields:
            plan = self.adapters.get(fields["adapter"])
            if plan is None or not {"from_model","from_weights"} & fields.keys() or {"trainable","exclude"} & fields.keys():
                raise Fault("E-ADAPTER","Select a declared adapter and a base model. The adapter supplies the trainable factors.")
            from .dataset import model_roots
            loss = self.functions.get(fields.get("loss"))
            if loss is None or model_roots(loss)!=model_roots(self.functions[plan.entry]):
                raise Fault("E-ADAPTER","Loss and adapter must share model parameter roots.")
            fields["trainable"] = tuple(plan.factor_shapes())
        missing = ({"loss","trainable","epochs","batch_size","lr"} | required) - fields.keys()
        if missing:
            raise Fault("E-RECIPE", f"Missing training fields: {', '.join(sorted(missing))}.")
        fields.setdefault("dataset",None)
        if "groups" in fields:
            fields["groups"] = tuple(fields["groups"])
        recipe = Training(**fields)
        if recipe.select:
            direction,metric = recipe.select
            if direction not in ("min","max") or metric not in ("loss",recipe.metric):
                raise Fault("E-SELECTION","Select min or max and loss or the declared metric.")
        elif {"patience","min_delta"} & fields.keys():
            raise Fault("E-SELECTION","Patience and min_delta require a selection metric.")
        if ((recipe.patience is not None and recipe.patience<1) or not 0<=recipe.min_delta<math.inf
                or min(recipe.accumulate,recipe.eval_every)<1
                or (recipe.clip_norm is not None and not 0<recipe.clip_norm<math.inf)
                or (recipe.decay_to is not None and not 0<=recipe.decay_to<=recipe.lr)):
            raise Fault("E-CONTROL","Invalid selection, interval, clipping or schedule setting.")
        if recipe.optimizer=="adamw":
            if ("momentum" in fields or not 0<=recipe.beta1<1 or not 0<=recipe.beta2<1
                    or not 0<recipe.epsilon<math.inf or not 0<=recipe.weight_decay<math.inf):
                raise Fault("E-OPTIMIZER","AdamW requires betas in [0,1), positive epsilon, and nonnegative decay. Momentum belongs to SGD.")
        elif recipe.optimizer!="sgd" or {"beta1","beta2","epsilon","weight_decay"} & fields.keys():
            raise Fault("E-OPTIMIZER","Choose sgd or adamw and its corresponding fields.")
        validate(recipe, self.functions)
        if recipe.use_native:
            from .authoring import resolved_initializers
            resolved_initializers(self,self.functions[recipe.loss])
        self.recipes[name] = recipe
        self.take("}")
        self.active = None

    def dimension_product(self):
        factors = []
        while True:
            token = self.token
            if token=="config" and self.config is not None and self.tokens[self.i+1][0]==".":
                self.take("config")
                value = self.config
                while self.accept("."):
                    key = self.name()
                    token += "."+key
                    value = value.get(key) if isinstance(value,dict) else None
                if type(value) is not int or value<1:
                    raise Fault("E-CONFIG","Expected a positive integer configuration dimension.",field=token)
                factors.append((token,value))
                if self.accept("*"):
                    continue
                break
            if token.isascii() and token.isdigit():
                size = int(token)
            elif token in self.constants:
                size = int(self.constants[token])
            else:
                raise Fault("E-DIM","Expected a nonnegative extent or previously declared dimension.",actual=token)
            self.i += 1
            factors.append((token,size))
            if not self.accept("*"):
                break
        return math.prod(size for _,size in factors),[s for s,_ in factors]

    def compile(self):
        try:
            self.take("module")
            self.module = self.name()
            while self.accept("."):
                self.module += "." + self.name()
            self.take("@")
            self.take("v0_2")
            while self.accept("import"):
                from .modules import load_import
                from .testing import string
                load_import(self, string(self))
            if self.accept("runtime"):
                if len(self.ancestors)>1:
                    raise Fault("E-PROFILE","Declare the execution profile in the main module.")
                self.requested_device = self.name()
                self.precision_offset = self.tokens[self.i][1]
                self.precision = self.token
                self.i += 1
                if self.precision not in ("f32","f64") or self.requested_device not in ("cpu","cuda"):
                    raise Fault("E-PROFILE","Select cpu or cuda and f32 or f64.")
                if self.requested_device=="cuda" and not (self.accept("fallback") and self.accept("cpu")):
                    raise Fault("E-DEVICE","CUDA execution is unavailable in this backend. Explicit CPU fallback is supported.")
            while self.token != "<end>":
                if len(self.ancestors) > 1 and self.token not in ("dim", "require", "fn", "model", "text","config"):
                    raise Fault("E-IMPORT", "Imported modules may declare dimensions, functions, models and text contracts.",
                                actual=self.token)
                if self.token in ("dim","fn","model","text") and self.tokens[self.i+1][0] in self.owners:
                    raise Fault("E-IMPORT-NAME", "Local declaration shadows an import.", name=self.tokens[self.i+1][0])
                if self.accept("config"):
                    from .assets import asset
                    if self.config is not None:
                        raise Fault("E-CONFIG","Declare one config per module.")
                    self.config,_ = asset(self)
                elif self.accept("dim"):
                    name = self.name()
                    if name in self.constants:
                        raise Fault("E-DIM", f"Duplicate dimension constant {name}.")
                    self.take("=")
                    start = self.tokens[self.i][1]
                    size,factors = self.dimension_product()
                    self.constants[name] = NamedExtent(name,size)
                    word,end = self.tokens[self.i-1]
                    self.targets["dim:" + name] = (start,end+len(word))
                    if len(factors)>1:
                        self.dimension_rules.append(dict(name=name,factors=factors,size=size))
                elif self.accept("require"):
                    name = self.name()
                    if name not in self.constants:
                        raise Fault("E-DIM","require needs a declared dimension.",actual=name)
                    self.take("=")
                    size,factors = self.dimension_product()
                    if self.constants[name]!=size:
                        raise Fault("E-DIM","Dimension product does not match.",dimension=name,factors=factors,
                                    expected=int(self.constants[name]),actual=size)
                    self.dimension_rules.append(dict(name=name,factors=factors,size=size))
                elif self.accept("fn"):
                    self.function(self.name())
                elif self.accept("tool"):
                    from .model_spec import parse_tool
                    parse_tool(self)
                elif self.accept("fixture"):
                    from .tool_execution import parse_fixture
                    parse_fixture(self)
                elif self.accept("spec"):
                    from .model_spec import parse_spec
                    parse_spec(self)
                elif self.accept("training"):
                    self.training()
                elif self.accept("adapter"):
                    from .adapter import parse_adapter
                    parse_adapter(self)
                elif self.accept("merge"):
                    from .merge import parse_merge
                    parse_merge(self)
                elif self.accept("conversations"):
                    from .conversation_tables import parse_corpus
                    parse_corpus(self)
                elif self.accept("experiment"):
                    from .experiment import parse_experiment
                    parse_experiment(self)
                elif self.accept("study"):
                    from .checkpoint_study import parse_study
                    parse_study(self)
                elif self.accept("suite"):
                    from .publication import parse_suite
                    parse_suite(self)
                elif self.accept("behavior"):
                    from .behavior import parse_behavior
                    parse_behavior(self)
                elif self.accept("workflow"):
                    from .workflow import parse_workflow
                    parse_workflow(self)
                elif self.accept("corpus"):
                    from .corpus import parse_mix
                    parse_mix(self)
                elif self.accept("text"):
                    from .authoring import parse_text
                    parse_text(self)
                elif self.accept("evaluation"):
                    from .authoring import parse_evaluation
                    parse_evaluation(self)
                elif self.accept("comparison"):
                    from .comparison import parse_comparison
                    parse_comparison(self)
                elif self.accept("weights"):
                    from .weight_import import parse_weights
                    parse_weights(self)
                elif self.accept("deployment"):
                    from .deployment import parse_deployment
                    parse_deployment(self)
                elif self.accept("benchmark"):
                    from .framework import parse_benchmark
                    parse_benchmark(self)
                elif self.accept("generation"):
                    from .generation import parse_generation
                    parse_generation(self)
                elif self.accept("test"):
                    from .testing import parse_test
                    start = self.tokens[self.i-1][1]
                    name = self.token
                    parse_test(self)
                    token, offset = self.tokens[self.i-1]
                    self.test_spans[name] = (start, offset + len(token))
                elif self.accept("model"):
                    model = self.name()
                    if model in self.models or model in self.functions or model in OPS:
                        raise Fault("E-NAME", f"Duplicate definition {model}.")
                    outer = self.dim_params()
                    self.dims = outer
                    self.take("{")
                    self.take("params")
                    self.take("{")
                    rules = self.initializers[model] = {}
                    if self.token=="default" and self.tokens[self.i+1][0]!=":":
                        self.take("default")
                        from .authoring import initializer
                        rules["*"] = initializer(self)
                    fields = self.fields("}",init_rules=rules,stack_owner=model)
                    if any(isinstance(t,IndexTensor) for t in fields.values()):
                        raise Fault("E-TYPE","Model parameters must use f64.")
                    self.models[model] = Record(model,tuple(fields.items()))
                    self.model_dims[model] = outer
                    self.take("forward")
                    self.function(model+".forward",model,outer)
                    self.take("}")
                else:
                    raise Fault("E-PARSE", f"Unsupported declaration {self.token}.","parse")
            if not self.export_names() and not self.comparisons and not self.benchmarks and not self.deployments:
                raise Fault("E-PARSE", "Module contains no functions.","parse")
            for contract in self.benchmarks.values():
                if "candidate" in contract and contract["candidate"] not in self.deployments:
                    raise Fault("E-CONTRACT","Benchmark names an unknown deployment.",name=contract["candidate"])
            return self.functions
        except Fault as exc:
            exc.data.setdefault("location",self.location())
            exc.data.setdefault("rule","0.2/4")
            raise
