import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from axl.cli import command, digest, options
from axl.dataset import load,save
from axl.ir import Fault

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


def call(*args):
    return command(options(list(map(str,args))))


def leaves(tree,path=""):
    if "shape" in tree:
        return {path:tree}
    return {key:t for field,child in tree.items() for key,t in leaves(child,(path+"."+field).strip(".")).items()}


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name in ("docks.axl","order_model.axl","orders.model.json","docks.train.txt","docks.validation.txt"):
            (self.folder/name).write_bytes((EX/name).read_bytes())
        self.src = self.folder/"docks.axl"
        self.parent = self.folder/"orders.model.json"
        self.ck = self.folder/"child.ckpt"
        self.child = self.folder/"child.model"

    def build(self,*args,recipe="dock_head"):
        return call("build",self.src,"--recipe",recipe,"--model-out",self.child,*args)

    def test_step_zero_logits_optimizer_and_frozen_bytes(self):
        original = self.parent.read_bytes()
        base = load(self.parent,"axl-model-2")
        result = self.build("--max-steps",0,"--checkpoint",self.ck)
        self.assertEqual(result["next"],dict(epoch=0,row=0))
        self.assertEqual(result["step"],0)
        state = load(self.ck,"axl-fit-1")
        self.assertEqual(set(state["velocity"]),{"p.head"})
        self.assertEqual(set(state["velocity"]["p.head"]["data"]),{0.})
        child = load(self.child,"axl-model-2")
        self.assertEqual(child["parameters"],base["parameters"])
        self.assertEqual(child["lineage"],dict(parent_digest=digest(base),parent_step=720,recipe="dock_head",trainable=["p.head"]))
        self.assertEqual(child["text_contract"],base["text_contract"])
        inputs = self.folder/"tokens.json"
        rows = (self.folder/"docks.validation.txt").read_text().splitlines()
        inputs.write_text(json.dumps(dict(tokens=[[256,*line.encode(),*([258]*(31-len(line)))] for line in rows])))
        def logits(model):
            return call("predict",self.src,"--entry","OrderLM.forward","--model",model,"--inputs",inputs)["result"]
        self.assertEqual(logits(self.child),logits(self.parent))
        self.build("--max-steps",1,"--resume",self.ck)
        after = leaves(load(self.child,"axl-model-2")["parameters"])
        before = leaves(base["parameters"])
        self.assertEqual({k for k in before if digest(before[k])!=digest(after[k])},{"p.head"})
        self.assertEqual(original,self.parent.read_bytes())

    def test_resume_matches_uninterrupted_in_fresh_processes(self):
        def fresh(label,*args):
            path = self.folder/label
            p = subprocess.run([sys.executable,"-m","axl","build",str(self.src),"--recipe","dock_full",
                                "--checkpoint",str(path.with_suffix(".ckpt")),"--model-out",str(path.with_suffix(".model")),
                                *map(str,args)],capture_output=True,text=True,cwd=ROOT)
            self.assertEqual(p.returncode,0,p.stderr)
            return json.loads(p.stdout)
        fresh("first","--max-steps",1)
        resumed = fresh("resumed","--max-steps",1,"--resume",self.folder/"first.ckpt")
        direct = fresh("direct","--max-steps",2)
        self.assertEqual(resumed["next"],direct["next"])
        for ext in ("model","ckpt"):
            self.assertEqual((self.folder/("resumed."+ext)).read_bytes(),(self.folder/("direct."+ext)).read_bytes())
        self.assertEqual(len(load(self.folder/"direct.ckpt","axl-fit-1")["velocity"]),19)

    def test_inputs_protected_and_changed_parent_rejected_on_resume(self):
        original = self.parent.read_bytes()
        for flag in ("--model-out","--checkpoint"):
            with self.assertRaises(Fault) as err:
                self.build("--max-steps",0,flag,self.parent)
            self.assertEqual(err.exception.data["code"],"E-ARTIFACT")
        self.assertEqual(self.parent.read_bytes(),original)
        self.build("--max-steps",1,"--checkpoint",self.ck)
        p = load(self.parent,"axl-model-2")
        p["step"] += 1
        save(self.parent,"axl-model-2",p)
        with self.assertRaises(Fault) as err:
            self.build("--resume",self.ck,"--max-steps",1)
        self.assertEqual(err.exception.data["code"],"E-CHECKPOINT")

    def test_incompatible_parent_or_ambiguous_start(self):
        src = self.src.read_text()
        shared = self.folder/"order_model.axl"
        original = shared.read_text()
        for old,new,code in [
            ("from_model","parameters native from_model","E-RECIPE"),
            ("context Context","context 31","E-TEXT-CONTRACT"),
            ("return second @ p.head","return first @ p.head","E-MODEL")]:
            self.src.write_text(src.replace(old,new))
            shared.write_text(original.replace(old,new))
            with self.subTest(code=code),self.assertRaises(Fault) as err:
                self.build("--max-steps",0)
            self.assertEqual(err.exception.data["code"],code)
        self.src.write_text(src)
        shared.write_text(original)
        self.build("--max-steps",0,"--checkpoint",self.ck)
        self.src.write_text(src.replace("orders.model.json","child.ckpt"))
        with self.assertRaises(Fault) as err:
            self.build("--max-steps",0)
        self.assertEqual(err.exception.data["code"],"E-ARTIFACT")

    def test_new_loss_and_json_dataset(self):
        for name in ("jobs.axl","jobs.dataset.json","jobs.train.json","jobs.validation.json"):
            (self.folder/name).write_bytes((EX/name).read_bytes())
        src = self.folder/"jobs.axl"
        base = self.folder/"jobs.model"
        call("build",src,"--model-out",base,"--max-steps",1)
        manifest = self.folder/"jobs.dataset.json"
        source = src.read_text().replace("objective","new_loss").replace('dataset "jobs.dataset.json"',
                        'dataset "jobs.dataset.json" from_model "jobs.model"')
        src.write_text(source)
        args = ("build",src,"--model-out",self.child)
        with self.assertRaises(Fault) as err:
            call(*args,"--max-steps",0)
        self.assertEqual(err.exception.data["code"],"E-DATASET")
        data = json.loads(manifest.read_bytes())
        del data["parameters"]
        manifest.write_text(json.dumps(data))
        call(*args,"--max-steps",0)
        self.assertEqual(load(self.child,"axl-model-2")["parameters"],load(base,"axl-model-2")["parameters"])
        self.assertEqual(call(*args,"--max-steps",1)["step"],1)

    def test_fixture_splits_and_model_scores(self):
        def lines(name):
            return (EX/name).read_text().splitlines()
        dt,dv,pt,pv = [lines(f"{task}.{split}.txt") for task in ("docks","orders") for split in ("train","validation")]
        self.assertEqual((len(dt),len(dv)),(48,16))
        mapping = dict(EAST="D2",WEST="D4",NORTH="D1",SOUTH="D3")
        for order,route in zip(pt+pv,dt+dv,strict=True):
            prefix,dest = order.split(" -> ")
            self.assertEqual(route,f"ROUTE {prefix[5:]} -> {mapping[dest]}")
        self.assertEqual(sorted(lines("docks.replay.txt")),sorted(dt+pt))
        self.assertTrue(set(dt+pt).isdisjoint(dv+pv))
        self.assertTrue(set(dt).isdisjoint(dv))
        base = load(self.parent,"axl-model-2")
        before = leaves(base["parameters"])
        results = {}
        for key,file in [("base","orders"),("head","docks.head"),("full","docks.full"),("replay","docks.replay")]:
            model = EX/(file+".model.json")
            scores = [call("evaluate",EX/(src+".axl"),"--case",case,"--model",model)
                      for src,case in [("docks","docks"),("orders","routes")]]
            self.assertTrue(all(score["total"]==16 for score in scores))
            child = load(model,"axl-model-2")
            after = leaves(child["parameters"])
            changed = [n for n in before if digest(before[n])!=digest(after[n])]
            if key!="base":
                self.assertEqual(child["lineage"]["parent_digest"],digest(base))
                self.assertEqual(set(changed),set(child["lineage"]["trainable"]))
                self.assertEqual(child["step"],720)
            results[key] = dict(ROUTE=scores[0]["correct"],PACK=scores[1]["correct"],changed=len(changed))
        self.assertEqual(results["base"],dict(ROUTE=0,PACK=16,changed=0))
        self.assertEqual(results["head"]["changed"],1)
        self.assertEqual(results["full"]["ROUTE"],16)
        self.assertEqual(results["replay"],dict(ROUTE=16,PACK=16,changed=19))
        print(json.dumps(dict(adaptation=results)))
