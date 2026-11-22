import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from axl.cli import command, options
from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import bind,load_torch

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
SRC = EX / "key_value.axl"
MODEL = EX / "kv.model.json"
MANIFEST = EX / "kv.dataset.json"


def call(*args):
    return command(options(list(map(str,args))))


def read(path):
    return json.loads(path.read_text())


class KeyValueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def inputs(self,**data):
        path = self.tmp / "inputs.json"
        path.write_text(json.dumps(data))
        return path

    def test_split_integrity_query_swaps_and_full_vocabulary(self):
        held_out = {(2,3),(4,5),(6,7)}
        seen = set()
        for split_name,count in (("train",768),("validation",192)):
            split = read(EX / f"kv.{split_name}.json")
            columns = split["inputs"]
            self.assertEqual(set(columns),{"tokens","positions","labels"})
            self.assertEqual(len(split["ids"]),count)
            groups = defaultdict(list)
            balance = Counter()
            for ident,row,pos,y in zip(split["ids"],columns["tokens"],columns["positions"],columns["labels"],strict=True):
                self.assertNotIn(tuple(row),seen)
                seen.add(tuple(row))
                self.assertEqual(ident,"-".join(map(str,row)))
                self.assertIn(pos,(4,5))
                self.assertEqual(len(row),7)
                self.assertEqual({row[0],row[2]},{0,1})
                self.assertIn(row[pos],(0,1))
                self.assertTrue(all(v in (8,9) for j,v in enumerate(row) if j>=4 and j!=pos))
                colors = tuple(sorted((row[1],row[3])))
                self.assertTrue(2<=colors[0]<colors[1]<8)
                self.assertEqual(colors in held_out,split_name=="validation")
                bindings = dict(zip(row[:4:2],row[1:4:2]))
                self.assertEqual(bindings[row[pos]],y)
                balance[pos,row[0],row[pos],y] += 1
                if split_name=="validation":
                    groups[split["pair_ids"][ident]].append((row,pos,y))
            self.assertEqual((len(balance),set(balance.values())),(48,{count//48}))
            if groups:
                self.assertEqual(len(groups),96)
                for (a,pa,ya),(b,pb,yb) in groups.values():
                    self.assertEqual(pa,pb)
                    self.assertEqual([i for i,(x,y) in enumerate(zip(a,b)) if x!=y],[pa])
                    self.assertNotEqual(ya,yb)
        self.assertTrue(call("test",SRC)["passed"])

    def test_predictions_on_unpadded_prefixes(self):
        torch = load_torch()
        rows = read(EX / "kv.validation.json")["inputs"]
        def predict(tokens,positions):
            result = call("predict",SRC,"--entry","answer","--model",MODEL,"--inputs",
                          self.inputs(tokens=tokens,positions=positions))
            return torch.tensor(result["result"],dtype=torch.float64)
        full = predict(rows["tokens"],rows["positions"])
        self.assertEqual(tuple(full.shape),(192,10))
        for pos in (4,5):
            indices = [i for i,p in enumerate(rows["positions"]) if p==pos]
            prefixes = [rows["tokens"][i][:pos+1] for i in indices]
            truncated = predict(prefixes,[pos]*len(indices))
            torch.testing.assert_close(truncated,full[indices],atol=1e-12,rtol=1e-12)
            self.assertEqual(truncated.argmax(-1).tolist(),[rows["labels"][i] for i in indices])
        sample = read(EX/"kv.queries.json")
        self.assertEqual(predict(**sample).argmax(-1).tolist(),[3,2,7])
        decoded = call("predict",SRC,"--entry","next_token","--model",MODEL,"--inputs",EX/"kv.queries.json")["result"]
        self.assertEqual(decoded,[3,2,7])
        self.assertTrue(all(type(token) is int for token in decoded))

    def test_variable_position_readout_gradients_and_errors(self):
        source = self.tmp / "readout.axl"
        source.write_text("""module readout @v0_2
fn rows[B:dim,T:dim](x:Tensor[B,T,2;f64],pos:Tensor[B;i64]){return gather_time(x,pos)}
fn loss[B:dim,T:dim](x:Tensor[B,T,2;f64],pos:Tensor[B;i64]){return sum_all(rows(x,pos))}
fn decode[B:dim,C:dim](logits:Tensor[B,C;f64]){return argmax_class(logits)}
""")
        ties = call("verify",source,"--entry","decode","--inputs",self.inputs(logits=[[3,3,1],[0,1,2]]))
        self.assertEqual(ties["result"],[0,2])
        x = [[[1,2],[3,4],[5,6]],[[7,8],[9,10],[11,12]]]
        inputs = self.inputs(x=x,pos=[2,0])
        self.assertEqual(call("verify",source,"--entry","rows","--inputs",inputs)["result"],[[5,6],[7,8]])
        direction = self.tmp / "direction.json"
        direction.write_text(json.dumps(dict(x=x)))
        verified = call("verify",source,"--entry","loss","--inputs",inputs,"--direction",direction)
        self.assertEqual(verified["result"],26)
        step = call("train",source,"--entry","loss","--inputs",inputs,"--trainable","x","--lr",0.1)["steps"][0]
        self.assertEqual(step["gradients"]["x"],[[[0,0],[0,0],[1,1]],[[1,1],[0,0],[0,0]]])
        for pos,error in [([-1,0],"E-INDEX"),([0,3],"E-INDEX"),([1],"E-SHAPE"),([0.5,0],"E-DTYPE")]:
            with self.subTest(pos=pos), self.assertRaises(Fault) as exc:
                call("run",source,"--entry","rows","--inputs",self.inputs(x=x,pos=pos))
            self.assertEqual(exc.exception.data["code"],error)

    def test_both_blocks_update_and_resume_same_next_batch(self):
        def process(*args):
            proc = subprocess.run([sys.executable,"-m","axl",*map(str,args)],cwd=ROOT,
                                  text=True,capture_output=True,check=True)
            return json.loads(proc.stdout)
        mid,resumed,direct = [self.tmp/(s+".json") for s in ("mid","resumed","direct")]
        a,b = self.tmp/"a.model",self.tmp/"b.model"
        # Build the first real shuffled minibatch with the recipe saved in the AXL program.
        process("build",SRC,"--max-steps",1,"--checkpoint",mid,"--model-out",a)
        checkpoint = read(mid)["payload"]
        reader = Reader(SRC.read_text(),SRC)
        program = reader.compile()
        torch = load_torch()
        sample = {**read(MANIFEST)["parameters"],"tokens":[[0,2,1,3,1]],"positions":[4],"labels":[3]}
        _,initial = bind(program["loss"],sample,torch)
        paths = call("inspect",SRC,"--entry","loss","--trainable","p.*")["selection"]["trainable"]
        self.assertEqual(set(paths),set(checkpoint["velocity"]))
        changes = {}
        for block in ("first","second"):
            block_paths = [p for p in paths if p.startswith("p."+block+".")]
            self.assertEqual(len(block_paths),8)
            deltas = []
            for name in block_paths:
                raw = checkpoint["parameters"][name]
                after = torch.tensor(raw["data"],dtype=torch.float64).reshape(raw["shape"])
                velocity = torch.tensor(checkpoint["velocity"][name]["data"],dtype=torch.float64).reshape_as(after)
                self.assertGreater(velocity.abs().max().item(),0.)
                self.assertTrue(torch.equal(initial[name].add(velocity,alpha=-.035),after))
                deltas.append((initial[name]-after).abs().max().item())
            self.assertGreater(min(deltas),0.)
            changes[block] = max(deltas)
        self.assertFalse(torch.equal(initial["p.first.q"],initial["p.second.q"]))
        recipe = reader.recipes["key_value"]
        args = ("fit",SRC,"--entry",recipe.loss,"--dataset",MANIFEST,"--epochs",recipe.epochs,
                "--batch-size",recipe.batch_size,"--lr",recipe.lr,"--momentum",recipe.momentum,
                "--seed",recipe.seed,"--trainable","p.*")
        split = process(*args,"--resume",mid,"--max-steps",1,"--checkpoint",resumed,"--model-out",a)
        whole = process(*args,"--sampler",checkpoint["signature"]["sampler"],
                        "--max-steps",2,"--checkpoint",direct,"--model-out",b)
        self.assertEqual(split["steps"],whole["steps"][1:])
        self.assertEqual(resumed.read_bytes(),direct.read_bytes())
        self.assertEqual(a.read_bytes(),b.read_bytes())
        print(json.dumps(dict(first_step_max_abs_change=changes,step_two_loss=split["steps"][0]["loss"],
                              step_two_after=split["steps"][0]["after"],next_checkpoint_byte_identical=True)))
