import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from axl.cli import command, options
from axl.dataset import load
from axl.ir import Fault
from axl.runtime import load_torch


ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/"examples"


class AdamWRecipe(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        for name in ("jobs_native.dataset.json","jobs.train.json","jobs.validation.json"):
            shutil.copy(EX/name,self.folder)
        self.source = self.folder/"train.axl"
        self.text = (EX/"jobs_adamw.axl").read_text().replace("weight_decay 0","weight_decay 0.12\n    beta1 0.7\n    beta2 0.92\n    epsilon 1e-6")
        self.source.write_text(self.text)

    def build(self,*args,fresh=False):
        argv = ["build",str(self.source),"--recipe","estimate",*map(str,args)]
        if fresh:
            proc = subprocess.run([sys.executable,"-m","axl",*argv],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            return json.loads(proc.stdout)
        return command(options(argv))

    def test_oracle_and_fresh_process_resume(self):
        torch = load_torch()
        model,ck,resumed = [self.folder/n for n in ("full","state","resumed")]
        self.build("--max-steps",6,"--model-out",model)
        self.build("--max-steps",2,"--checkpoint",ck,"--model-out",resumed)
        self.build("--max-steps",4,"--resume",ck,"--model-out",resumed,fresh=True)
        full = load(model,"axl-model-2")
        self.assertEqual(load(resumed,"axl-model-2"),full)
        data = json.loads((self.folder/"jobs.train.json").read_text())["inputs"]
        x,y = [torch.tensor(data[k],dtype=torch.float64) for k in ("x","target")]
        w = torch.zeros((2,1),dtype=torch.float64,requires_grad=True)
        opt = torch.optim.AdamW([w],lr=0.08,betas=(0.7,0.92),eps=1e-6,weight_decay=0.12,foreach=False)
        for _ in range(2):
            for start in range(0,len(x),4):
                opt.zero_grad()
                loss = ((x[start:start+4]@w-y[start:start+4])**2).mean()
                loss.backward()
                opt.step()
        learned = torch.tensor(full["parameters"]["p"]["w"]["data"],dtype=torch.float64)
        torch.testing.assert_close(learned,w.detach().flatten(),atol=1e-14,rtol=0)

    def test_invalid_optimizer_fields(self):
        for old,new in [("beta1 0.7","beta1 1"),("epsilon 1e-6","epsilon 0"),("weight_decay 0.12","weight_decay -1"),
                        ("optimizer adamw","optimizer sgd"),("optimizer adamw","optimizer adamw\n    momentum 0.5")]:
            self.source.write_text(self.text.replace(old,new))
            with self.subTest(new=new),self.assertRaises(Fault) as err:
                command(options(["check",str(self.source)]))
            self.assertEqual(err.exception.data["code"],"E-OPTIMIZER")

    def test_numeric_workflow_releases_only_passing_weights(self):
        self.source.write_text((EX/"jobs_adamw.axl").read_text())
        def workflow():
            return command(options(["workflow",str(self.source),"--case","train_and_release","--runs-dir",str(self.folder)]))
        report = workflow()
        result = report["stages"]["checked"]["result"]
        self.assertLess(result["loss"],1e-6)
        bundle = report["stages"]["ready"]["output"]["path"]
        argv = ["infer",bundle,"--inputs",str(EX/"jobs.new.json")]
        proc = subprocess.run([sys.executable,"-m","axl",*argv],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        predicted = json.loads(proc.stdout)
        self.assertAlmostEqual(predicted["result"][0][0],6.5,places=3)
        self.assertAlmostEqual(predicted["result"][1][0],7.5,places=3)
        self.assertEqual(predicted["model_digest"],result["model_digest"])
        self.source.write_text(self.source.read_text().replace("loss_at_most 1e-6","loss_at_most 0"))
        withheld = workflow()
        self.assertFalse(withheld["passed"])
        self.assertEqual(withheld["stages"]["ready"]["status"],"withheld")
