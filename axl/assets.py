"""Pinned JSON assets and the supported byte-level BPE tokenizer profile."""
from hashlib import sha256
import json
from pathlib import Path,PureWindowsPath
import re

from .ir import Fault


def unique(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def asset(reader):
    from .testing import string
    name = string(reader)
    reader.take("sha256")
    pin = string(reader)
    if not re.fullmatch("[0-9a-f]{64}",pin) or not name or PureWindowsPath(name).anchor or ":" in name:
        raise Fault("E-ASSET","Use a relative JSON asset path and a lowercase SHA-256 digest.")
    path = (Path(reader.filename).parent/name).resolve()
    if reader.sources is None:
        raw = path.read_bytes()
    else:
        raw = reader.asset_sources.get(path)
        if raw is None:
            raise Fault("E-BUNDLE","A pinned JSON asset is missing.",path=name)
    if sha256(raw).hexdigest()!=pin:
        raise Fault("E-ASSET-PIN","Local asset differs from its declared digest.",path=name)
    try:
        obj = json.loads(raw.decode("utf-8-sig"),object_pairs_hook=unique)
        if not isinstance(obj,dict):
            raise ValueError("Expected a JSON object")
    except ValueError as exc:
        raise Fault("E-ASSET",str(exc),path=name) from exc
    reader.assets[path] = raw
    return obj,pin


def alphabet():
    visible = [*range(33,127),*range(161,173),*range(174,256)]
    table = {i:chr(i) for i in visible}
    for n,i in enumerate(i for i in range(256) if i not in table):
        table[i] = chr(256+n)
    return table


QWEN_SPLIT = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"


class ByteBPE:
    def __init__(self,obj):
        try:
            self.configure(obj)
        except (AttributeError,KeyError,IndexError,TypeError,ValueError) as exc:
            raise Fault("E-TOKENIZER",f"Unsupported or invalid tokenizer.json: {exc}") from exc

    def configure(self,obj):
        model,pre,dec = (obj[k] for k in ("model","pre_tokenizer","decoder"))
        self.split = None
        normalized = obj.get("normalizer")
        post = obj.get("post_processor")
        if pre.get("type")=="Sequence":
            pieces = pre.get("pretokenizers",[])
            if (len(pieces)!=2 or pieces[0]!={"type":"Split","pattern":{"Regex":QWEN_SPLIT},"behavior":"Isolated","invert":False}
                    or normalized!={"type":"NFC"} or not isinstance(post,dict) or post!=pieces[1] or post.get("type")!="ByteLevel"):
                raise ValueError("unsupported tokenizer sequence")
            try:
                import regex
            except ImportError as exc:
                raise ValueError("the Qwen tokenizer needs the qwen-text extra (regex)") from exc
            self.split = regex.compile(QWEN_SPLIT)
            pre = pieces[1]
        elif normalized is not None or post is not None:
            raise ValueError("unsupported normalization or post-processing")
        if (obj.get("version")!="1.0" or model.get("type")!="BPE" or pre.get("type")!="ByteLevel"
                or pre.get("use_regex",True) or pre.get("add_prefix_space",True) or dec.get("type")!="ByteLevel"
                or any(obj.get(k) is not None for k in ("truncation","padding"))
                or any(model.get(k) for k in ("dropout","unk_token","continuing_subword_prefix","end_of_word_suffix",
                                              "byte_fallback","fuse_unk","ignore_merges"))):
            raise ValueError("requires deterministic ByteLevel BPE, no regex, prefix space, normalization or post-processing")
        self.table = alphabet()
        reverse = {v:k for k,v in self.table.items()}
        vocab = model["vocab"]
        if not isinstance(vocab,dict) or '' in vocab or not set(reverse)<=vocab.keys() or any(type(i) is not int or i<0 for i in vocab.values()):
            raise ValueError("incomplete byte alphabet or invalid token ID")
        self.special = {}
        self.added = {}
        added = obj.get("added_tokens",[])
        for item in added:
            key,i = item["content"],item["id"]
            if (not isinstance(key,str) or not key or key in reverse or key in self.added or type(i) is not int or i<0 or
                    type(item.get("special")) is not bool or any(item.get(k) for k in ("single_word","lstrip","rstrip","normalized"))
                    or key in vocab and vocab[key]!=i):
                raise ValueError("invalid added special token")
            self.added[key] = i
            if item["special"]:
                self.special[key] = i
        ids = vocab|self.added
        if len(set(ids.values()))!=len(ids) or set(ids.values())!=set(range(len(ids))):
            raise ValueError("expected dense unique vocabulary IDs")
        self.vocab = vocab
        self.size = len(ids)
        self.raw = {i:(s.encode() if s in self.added else bytes(reverse[c] for c in s)) for s,i in ids.items()}
        self.ranks = {}
        if not isinstance(model['merges'],list):
            raise ValueError('expected merge list')
        for rank,merge in enumerate(model["merges"]):
            a,b = merge.split(" ") if isinstance(merge,str) else merge
            if not a or not b or any(s not in vocab or s in self.added for s in (a,b,a+b)) or (a,b) in self.ranks:
                raise ValueError("invalid merge pair")
            self.ranks[a,b] = rank
        def matcher(tokens):
            return re.compile("|".join(map(re.escape,sorted(tokens,key=len,reverse=True)))) if tokens else None
        self.all_matcher = matcher(self.added)
        self.ordinary_matcher = matcher(self.added.keys()-self.special.keys())

    def ordinary(self,text):
        if self.split is None:
            return self.merge(text)
        import unicodedata
        text = unicodedata.normalize("NFC",text)
        ids = []
        start = 0
        for part in self.split.finditer(text):
            if start<part.start():
                ids.extend(self.merge(text[start:part.start()]))
            ids.extend(self.merge(part.group()))
            start = part.end()
        ids.extend(self.merge(text[start:]))
        return ids

    def merge(self,text):
        tokens = [self.table[b] for b in text.encode()]
        while len(tokens)>1:
            pairs = zip(tokens,tokens[1:])
            pair = min((p for p in pairs if p in self.ranks),key=self.ranks.__getitem__,default=None)
            if pair is None:
                break
            out = []
            i = 0
            while i<len(tokens):
                if i+1<len(tokens) and (tokens[i],tokens[i+1])==pair:
                    out.append(tokens[i]+tokens[i+1])
                    i += 2
                else:
                    out.append(tokens[i])
                    i += 1
            tokens = out
        return [self.vocab[s] for s in tokens]

    def encode(self,text,special=False):
        matcher = self.all_matcher if special else self.ordinary_matcher
        if matcher is None:
            return self.ordinary(text)
        ids = []
        pos = 0
        for match in matcher.finditer(text):
            ids.extend(self.ordinary(text[pos:match.start()]))
            ids.append(self.added[match.group()])
            pos = match.end()
        return ids+self.ordinary(text[pos:])


def verify_goldens(path,spec):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("cases")
    if (data.get("tokenizer_sha256")!=getattr(spec,"asset_sha256",None)
            or not isinstance(rows,list) or not rows):
        raise Fault("E-TOKENIZER-GOLDEN","Select a nonempty fixture for this tokenizer digest.")
    tokens = 0
    for i,row in enumerate(rows):
        if (not isinstance(row,dict) or not isinstance(row.get("text"),str)
                or type(row.get("special")) is not bool or not isinstance(row.get("ids"),list)
                or not isinstance(row.get("utf8_hex"),str) or any(type(n) is not int for n in row["ids"])):
            raise Fault("E-TOKENIZER-GOLDEN","Malformed golden.",case=i)
        actual = spec.encode(row["text"],row["special"])
        if actual!=row["ids"] or spec.decode_bytes(actual).hex()!=row["utf8_hex"]:
            raise Fault("E-TOKENIZER-GOLDEN","Tokenizer differs from reference.",case=i,expected=row["ids"],actual=actual)
        tokens += len(actual)
    return dict(status="passed",cases=len(rows),tokens=tokens,tokenizer_sha256=spec.asset_sha256)
