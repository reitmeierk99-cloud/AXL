import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from axl.cli import command, options
from axl.dataset import load
from axl.ir import Fault


ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


def invoke(*args):
    return command(options(list(map(str,args))))


class Controls(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for path in [EX/"select_epoch.axl",*EX.glob("selection.*.json")]:
            shutil.copy(path,self.dir)
        self.source = self.dir/"select_epoch.axl"
        self.model,self.ck = self.dir/"model.json",self.dir/"latest.axlc"

    def build(self,*args,fresh=False):
        argv = ["build",str(self.source),"--model-out",str(self.model),*map(str,args)]
        if fresh:
            proc = subprocess.run([sys.executable,"-m","axl",*argv],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            return json.loads(proc.stdout)
        return invoke(*argv)

    def edit(self,old,new):
        text = self.source.read_text()
        self.assertIn(old,text)
        self.source.write_text(text.replace(old,new))

    def test_selection_resume_and_distinct_holdout(self):
        flow = invoke("workflow",self.source,"--case","choose","--runs-dir",self.dir)
        self.assertTrue(flow["passed"])
        self.assertEqual(flow["stages"]["checked"]["result"]["loss"],0.)
        self.assertEqual(flow["stages"]["trained"]["last_epoch"]["validation_loss"],0.5625)
        self.assertEqual(flow["stages"]["audited"]["result"]["loss"],2.25)
        (self.dir/"selection.test.json").write_text("deliberately unreadable")
        whole = self.build("--checkpoint",self.ck)
        expected = self.model.read_bytes()
        self.assertEqual((whole["model_step"],whole["step"]),(2,4))
        state = load(self.ck,"axl-fit-1")
        self.assertEqual(state["parameters"]["p.w"]["data"],[3.75])
        self.assertEqual(state["selection"]["weights"]["p.w"]["data"],[3.])
        self.build("--checkpoint",self.ck,"--max-batches",7)
        resumed = self.build("--checkpoint",self.ck,"--resume",self.ck,fresh=True)
        self.assertEqual(whole["selection"],resumed["selection"])
        self.assertEqual(self.model.read_bytes(),expected)
        self.assertEqual(load(self.ck,"axl-fit-1"),state)
        terminal = self.build("--resume",self.ck)
        self.assertEqual((terminal["step"],terminal["metrics"]),(4,[]))

    def test_maximize_named_metric_delta_and_sparse_evaluation(self):
        self.edit("training fit_line", "fn quality[B:dim](p:Line.params,x:Tensor[B,1;f64],target:Tensor[B,1;f64]) { return error(p,x,target) * -1 }\ntraining fit_line")
        self.edit("select min loss","metric quality\n    select max quality\n    min_delta 1\n    eval_every 2")
        paused = self.build("--max-batches",1,"--checkpoint",self.ck)
        self.assertIsNone(paused["model"])
        self.assertFalse(self.model.exists())
        result = self.build("--resume",self.ck)
        self.assertEqual([c["epoch"] for c in result["selection"]["candidates"]],[2,4,6])
        self.assertEqual(result["selection"]["best"]["epoch"],2)
        self.edit("eval_every 2","eval_every 1")
        tied = self.build()
        self.assertEqual(tied["selection"]["best"]["epoch"],1)  # Improvement of exactly min_delta is a tie.

    def test_schedule_global_clip_and_short_group_with_independent_calculation(self):
        self.edit("Tensor[1,1;f64]","Tensor[2,1;f64]")
        self.edit("x:Tensor[B,1;f64]","x:Tensor[B,2;f64]")
        self.edit("accumulate 3","accumulate 2\n    warmup 2\n    decay_to 0.05\n    clip_norm 1")
        self.edit("epochs 12","epochs 3")
        self.edit("select min loss","")
        self.edit("patience 2","eval_every 2")
        for name in ("train","validation"):
            path = self.dir/f"selection.{name}.json"
            raw = json.loads(path.read_text())
            raw["inputs"]["x"] = [[1,i+1] for i in range(len(raw["ids"]))]
            path.write_text(json.dumps(raw))
        plan = invoke("plan",self.source)
        self.assertEqual((plan["max_updates"],plan["last_batch_rows"]),(6,1))
        whole = self.build("--trace-updates")
        rates = [.125,.25,.2,.15,.1,.05]
        self.assertEqual([u["rows"] for u in whole["updates"]],[4,1]*3)
        w = [0.,0.]
        for i,rate in enumerate(rates):
            self.assertAlmostEqual(whole["updates"][i]["lr"],rate)
            xs = [1,2,3,4] if i%2==0 else [5]
            residuals = [w[0]+w[1]*x-4 for x in xs]
            g = [2*sum(residuals)/len(xs),2*sum(r*x for r,x in zip(residuals,xs))/len(xs)]
            norm = max(1,math.hypot(*g))
            w = [v-rate*d/norm for v,d in zip(w,g)]
        saved = load(self.model,"axl-model-2")["parameters"]["p"]["w"]["data"]
        for actual,expected in zip(saved,w):
            self.assertAlmostEqual(actual,expected,places=14)
        self.assertEqual([m["epoch"] for m in whole["metrics"]],[2,3])
        self.build("--checkpoint",self.ck,"--max-batches",1)
        self.assertEqual(load(self.ck,"axl-fit-1")["step"],0)
        self.build("--resume",self.ck,fresh=True)
        self.assertEqual(load(self.model,"axl-model-2")["parameters"]["p"]["w"]["data"],saved)

    def test_invalid_controls_and_binary_integrity(self):
        from axl.dataset import save
        tensors = {"frozen":{"shape":[2],"data":[2**62,-2**62]},"w":{"shape":[1],"data":[1.0]}}
        save(self.ck,"axl-fit-1",tensors)
        self.assertEqual(load(self.ck,"axl-fit-1"),tensors)
        original = self.source.read_text()
        for old,new in [("min loss","min test_loss"),("patience 2","patience 0"),("accumulate 3","accumulate 0"),
                        ("patience 2","clip_norm 0"),("patience 2","decay_to 1"),("patience 2","eval_every 0")]:
            self.source.write_text(original.replace(old,new))
            with self.subTest(new=new),self.assertRaises(Fault):
                invoke("check",self.source)
        self.source.write_text(original)
        self.build("--checkpoint",self.ck,"--max-steps",1)
        self.ck.write_bytes(self.ck.read_bytes()[:24])
        with self.assertRaises(Fault) as err:
            self.build("--resume",self.ck)
        self.assertEqual(err.exception.data["code"],"E-CHECKPOINT")

    def test_stream_pack_resume_across_shards_and_budget(self):
        whole = self.build()
        eager_weights = load(self.model,"axl-model-2")["parameters"]
        packed = self.dir/"packed"
        invoke("shard",self.source,"--rows",2,"--out",packed)
        self.edit("selection.data.json","packed/dataset.json")
        plan = invoke("plan",self.source)
        self.assertEqual(plan["rows"],5)
        streamed = self.build("--checkpoint",self.ck)
        final_ck = load(self.ck,"axl-fit-1")
        self.assertEqual(streamed["selection"],whole["selection"])
        self.assertEqual(load(self.model,"axl-model-2")["parameters"],eager_weights)
        self.assertGreater(streamed["shards"]["input_bytes"],streamed["shards"]["max_shard_bytes"])
        for at in (1,2,3,4):
            self.build("--checkpoint",self.ck,"--max-batches",at)
            self.build("--resume",self.ck,"--checkpoint",self.ck,fresh=(at==2))
            self.assertEqual(load(self.ck,"axl-fit-1"),final_ck)
        file = packed/"train-00000.json"
        file.write_bytes(file.read_bytes()+b" "*300)
        with self.assertRaises(Fault) as err:
            self.build("--resume",self.ck)
        self.assertEqual(err.exception.data["code"],"E-SHARD-BUDGET")

    def test_unequal_microbatches_resume_the_exact_next_adamw_update(self):
        path = self.dir/"selection.train.json"
        raw = json.loads(path.read_text())
        raw["inputs"]["target"] = [[1],[2],[4],[8],[16]]
        path.write_text(json.dumps(raw))
        self.edit("select min loss","optimizer adamw\n    weight_decay 0.1")
        self.edit("patience 2","")
        invoke("shard",self.source,"--rows",3,"--out",self.dir/"parts")
        self.edit("selection.data.json","parts/dataset.json")
        self.build("--max-steps",2,"--checkpoint",self.ck)
        expected = load(self.ck,"axl-fit-1")
        expected_model = self.model.read_bytes()
        first = self.build("--max-batches",5,"--checkpoint",self.ck)
        partial = load(self.ck,"axl-fit-1")
        self.assertEqual((first["step"],first["next"]),(1,{"epoch":1,"row":4}))
        w = partial["parameters"]["p.w"]["data"][0]
        total = partial["gradient_sums"]["p.w"]["data"][0]
        self.assertAlmostEqual(total,sum(2*(w-y) for y in (1,2,4,8)),places=12)
        self.build("--resume",self.ck,"--checkpoint",self.ck,"--max-steps",1,fresh=True)
        self.assertEqual(load(self.ck,"axl-fit-1"),expected)
        self.assertEqual(self.model.read_bytes(),expected_model)
        self.assertAlmostEqual(expected["moments"]["first"]["p.w"]["data"][0],
                               0.9*(0.1*(-12.4))+0.1*(2*w-12.4),places=12)
