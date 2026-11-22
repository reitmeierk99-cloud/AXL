"""Create editable, self-contained AXL projects."""
from pathlib import Path
import json

from .ir import Fault

NUMERIC = """module starter.regression @v0_2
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
"""

TEXT = """module starter.text @v0_2
dim Vocab = 259
model Bigram {
    params { table:Tensor[Vocab,Vocab;f64] = zeros }
    forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
        return embedding(tokens,p.table)
    }
}
fn loss[B:dim,T:dim](p:Bigram.params,tokens:Tensor[B,T;i64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64]) {
    return masked_cross_entropy(Bigram.forward(p,tokens),targets,mask)
}
text bytes { tokenizer utf8_bytes documents lines padding right context 8 }
training fit_data {
    corpus "train.jsonl" validation "validation.jsonl" fields { document "message" }
    parameters native text bytes loss loss trainable [p.table]
    lr 0.2 batch_size 2 epochs 4 seed 17 shuffle true
}
generation complete for Bigram.forward {
    text bytes model "trained.json" strategy greedy max_new_tokens 4
}
"""


def init(folder, kind):
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise Fault("E-INIT-PROJECT","Choose a new or empty directory.",path=str(folder))
    files = {}
    if kind=="numeric":
        files["model.axl"] = NUMERIC
        files["inputs.json"] = json.dumps({"x":[[2,1]]})+"\n"
        files["dataset.json"] = json.dumps(dict(format="axl-dataset-1",train="train.jsonl",validation="validation.jsonl"))+"\n"
        train = [dict(row=str(i),features=x,label=[2*x[0]+3*x[1]]) for i,x in enumerate([[1,0],[0,1],[1,1],[2,0]])]
        valid = [dict(row="v1",features=[2,1],label=[7])]
    else:
        files["model.axl"] = TEXT
        train = [dict(message=s) for s in ("bin A","bin B","rack C")]
        valid = [dict(message="rack B")]
    for filename,rows in (("train.jsonl",train),("validation.jsonl",valid)):
        files[filename] = "".join(json.dumps(row)+"\n" for row in rows)
    folder.mkdir(parents=True,exist_ok=True)
    created = []
    try:
        for name,content in files.items():
            path = folder/name
            with path.open("x",encoding="utf-8") as stream:
                created.append(path)
                stream.write(content)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return dict(project=str(folder.resolve()),template=kind,files=list(files),recipe="fit_data")

