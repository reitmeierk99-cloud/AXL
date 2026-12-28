"""Numerical placement and restore acceptance; no GPU is simulated."""
from pathlib import Path
import tempfile
import unittest

from axl.cli import environment, restore
from axl.dataset import restore_tensors
from axl.ir import Fault
from axl import runtime

class ExecutionPlacementTests(unittest.TestCase):
    def setUp(self):
        self.t = runtime.load_torch()

    def test_cpu_scope_is_independent_of_precision_and_ambient_torch_device(self):
        t = self.t
        self.assertEqual(runtime.execution_device(), 'cpu')
        with runtime.execution_placement('cpu'), runtime.execution_precision('f32'), t.device('meta'):
            self.assertEqual(environment()[1]['device'], 'cpu')
            self.assertEqual(runtime.tensor([1,2],t).dtype,t.float32)
            self.assertEqual(str(runtime.tensor([1,2],t).device),'cpu')
            self.assertEqual(str(runtime.initialize('p.b',(2,),{'init':'ones'},t).device),'cpu')
        self.assertEqual(runtime.execution_device(),'cpu')
        self.assertEqual(runtime.precision.get(),'f64')

    def test_unverified_device_rejected_without_touching_global_device(self):
        t = self.t
        with t.device('meta'), runtime.execution_precision('f32'):
            for device in ('cuda:0','cuda','meta','cpu:1','nonsense',None):
                with self.subTest(device=device), self.assertRaises(Fault) as caught:
                    with runtime.execution_placement(device):
                        self.fail('Unsupported device scope entered')
                self.assertEqual(caught.exception.data['code'],'E-BACKEND')
                self.assertEqual(runtime.execution_device(),'cpu')
                self.assertEqual(t.empty(1).device.type,'meta')
                self.assertEqual(runtime.precision.get(),'f32')
        self.assertEqual(runtime.precision.get(),'f64')

    def test_restore_bad_shape_does_not_modify_earlier_leaf(self):
        t = self.t
        live = {'first':t.tensor([1.],dtype=t.float64,device='cpu'),
                'second':t.tensor([2.],dtype=t.float64,device='cpu')}
        with self.assertRaises(Fault) as caught:
            restore_tensors({'first':[4.],'second':[5.,6.]},live,t)
        self.assertEqual(caught.exception.data['code'],'E-CHECKPOINT')
        self.assertEqual(live['first'].tolist(),[1.])
        self.assertEqual(live['second'].tolist(),[2.])

    def test_restore_bad_value_does_not_modify_earlier_leaf(self):
        t = self.t
        live = {'first':t.tensor([1.],dtype=t.float64,device='cpu'),
                'second':t.tensor([2.],dtype=t.float64,device='cpu')}
        with self.assertRaises(Fault):
            restore_tensors({'first':[4.],'second':['not numeric']},live,t)
        self.assertEqual(live['first'].tolist(),[1.])
        self.assertEqual(live['second'].tolist(),[2.])

    def test_direct_checkpoint_restore_rejects_wrong_device_before_copy(self):
        import json
        t = self.t
        live={'first':t.tensor([1.],dtype=t.float64,device='cpu'),
              'second':t.empty([1],dtype=t.float64,device='meta')}
        signature={'trainable':['first','second']}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'saved.json'
            path.write_text(json.dumps({'signature':signature,'step':1,'parameters':{'first':[4.],'second':[5.]}}))
            with self.assertRaises(Fault) as caught:
                restore(path,signature,live,t)
        self.assertEqual(caught.exception.data['code'],'E-CHECKPOINT')
        self.assertEqual(live['first'].tolist(),[1.])

    def test_gather_cpu_sampler_rows_rejects_wrong_index_dtype(self):
        t=self.t
        data=t.tensor([[1.],[2.],[3.]],dtype=t.float64,device='cpu')
        valid=t.tensor([2,0],dtype=t.int64,device='cpu')
        with t.device('meta'):
            self.assertEqual(runtime.gather_rows(data,valid,t).tolist(),[[3.],[1.]])
            with self.assertRaises(Fault) as caught:
                runtime.gather_rows(data,valid.to(t.float64),t)
            self.assertEqual(caught.exception.data['code'],'E-DTYPE')

    def test_nonzero_frozen_bias_has_forward_effect_and_survives_fresh_resume(self):
        import json
        from verification.cpu_placement_receipt import run
        from verification.carton_classifier import prepare
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'fixture'
            prepare(folder)
            source=folder/'model.axl'
            original=source.read_text().replace('@v0_2','@v0_2\nruntime cpu f32',1).replace('trainable [p.*]','trainable [p.w1,p.w2,p.b2]')
            source.write_text(original)
            preview=run('preview',source,'--recipe','inspect','--split','train','--batch',1)
            input_path=folder/'batch.json'
            input_path.write_text(json.dumps({'x':[row['inputs']['x'] for row in preview['rows']]}))
            common=['--entry','CartonClassifier.forward','--inputs',input_path,'--target','torch-cpu']
            zero=run('run',source,*common)['result']
            source.write_text(original.replace('b1:Tensor[16;f64] = zeros','b1:Tensor[16;f64] = ones'))
            nonzero=run('run',source,*common)['result']
            self.assertNotEqual(nonzero,zero)
            plan=run('check',source,'--brief')
            self.assertEqual(plan['execution']['device'],'cpu')
            probe=run('probe',source,'--recipe','inspect','--target','torch-cpu')
            self.assertTrue(probe['frozen_unchanged'])
            self.assertEqual(probe['parameters']['p.b1']['device'],'cpu')
            self.assertIsNone(probe['parameters']['p.b1']['gradient_norm'])
            base=['build',source,'--recipe','inspect','--target','torch-cpu','--audit-updates']
            def build(label,*opts):
                model=folder/(label+'.model.json')
                cp=folder/(label+'.checkpoint.json')
                report=run(*base,*opts,'--model-out',model,'--checkpoint',cp)
                params=json.loads(model.read_text())['payload']['parameters']['p']
                state=json.loads(cp.read_text())['payload']
                self.assertEqual(params['b1']['data'],[1.]*16)
                self.assertEqual(state['parameters']['p.b1']['data'],[1.]*16)
                for u in report['updates']:
                    self.assertNotIn('p.b1',u['gradients'])
                    self.assertNotIn('p.b1',u['learning_rates'])
                    self.assertEqual(u['weights']['p.b1'],[1.]*16)
                for m in state['moments'].values():
                    self.assertNotIn('p.b1',m)
                return model,cp
            _,one=build('one','--max-steps',1)
            resumed,replay=build('resumed','--resume',one,'--max-steps',1)
            continuous,full=build('continuous','--max-steps',2)
            self.assertEqual(resumed.read_bytes(),continuous.read_bytes())
            self.assertEqual(replay.read_bytes(),full.read_bytes())
