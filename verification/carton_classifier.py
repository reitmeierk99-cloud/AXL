"""Reproducible data and scoring only; architecture, loss and training live in AXL."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil

PROJECT = Path(__file__).resolve().parents[1]/"examples"/"carton-classifier"
SPLITS = {"train": range(12), "validation": range(12,16), "test": range(16,20)}
STEPS=480
PAUSE=113

def split_rows():
    splits={}
    for i,(name,lots) in enumerate(SPLITS.items()):
        rows=[]
        for l in lots:
            for q in range(4):
                for t in range(8):
                    m1=0.70+((3*l+5*t+q)%29)/100+l/10000
                    m2=0.70+((7*l+3*t+q)%29)/100+t/10000
                    x=[m1 if q&1 else -m1,m2 if q&2 else -m2,
                       ((7*l+11*t)%17)/8-1,((13*l+7*t)%19)/9-1]
                    rows.append({"lot":l,"rep":t,"x":[round(v,9) for v in x],
                                 "labels":(0,1,2,0)[q]})
        random.Random(502+i).shuffle(rows)
        splits[name]=rows
    return splits

def score(labels,predictions):
    if len(labels)!=128 or len(predictions)!=len(labels) or Counter(labels)!=Counter({0:64,1:32,2:32}):
        raise ValueError("wrong held-out cardinality or label distribution")
    if any(type(p) is not int or p not in range(3) for p in predictions):
        raise ValueError("invalid prediction")
    count=[sum(a==b==c for a,b in zip(labels,predictions,strict=True)) for c in range(3)]
    return {"correct":sum(count),"total":128,"per_class_correct":count,"per_class_total":[64,32,32],
            "passed":sum(count)>=116 and all(a>=b for a,b in zip(count,[52,26,26],strict=True))}

def write_json(path,value):
    path.write_text(json.dumps(value,sort_keys=True,separators=(",",":"))+"\n",encoding="utf-8")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(PROJECT/"model.axl",out/"model.axl")
    splits=split_rows()
    for name in ("train","validation"):
        rows=splits[name]
        write_json(out/f"{name}.json",{"ids":[f"{name}-{i:03d}" for i in range(len(rows))],
                   "inputs":{"x":[r["x"] for r in rows],"labels":[r["labels"] for r in rows]}})
    write_json(out/"dataset.json",{"format":"axl-dataset-1","train":"train.json","validation":"validation.json"})
    write_json(out/"test.inputs.json",{"x":[r["x"] for r in splits["test"]]})
    write_json(out/"dev.inputs.json",{"x":[r["x"] for r in splits["validation"]]})
    write_json(out/"manifest.json",{"fictional":True,"splits":{k:{"rows":len(v),"lots":list(SPLITS[k]),
                "class_counts":dict(Counter(r["labels"] for r in v))} for k,v in splits.items()},
                "sha256":{p.name:digest(p) for p in sorted(out.iterdir())}})
    # Labels are generated for evaluation only, not passed to AXL during prediction.

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare");p.add_argument("out",type=Path)
    p=sub.add_parser("score");p.add_argument("predictions",type=Path)
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.out)
    else:
        report=json.loads(args.predictions.read_text())
        print(json.dumps(score([r["labels"] for r in split_rows()["test"]],report["result"]),sort_keys=True))

if __name__=="__main__":
    main()
