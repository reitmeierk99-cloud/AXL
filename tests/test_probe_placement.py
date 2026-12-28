"""Real CPU probe metadata for an actual AXL optimizer update."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axl.cli import command, options
from verification.carton_classifier import prepare


class ProbePlacement(unittest.TestCase):
    def trial(self, dtype='f32', optimizer='adamw'):
        with TemporaryDirectory() as temp:
            folder=Path(temp)/'carton'
            prepare(folder)
            source=folder/'model.axl'
            text=source.read_text().replace('@v0_2','@v0_2\nruntime cpu '+dtype,1)
            text=text.replace('trainable [p.*]','trainable [p.w1,p.w2,p.b2]').replace(
                'b1:Tensor[16;f64] = zeros','b1:Tensor[16;f64] = ones')
            if optimizer=='momentum':
                text=text.replace('optimizer adamw\n    weight_decay 0.01','optimizer sgd\n    momentum 0.9')
            elif optimizer=='sgd':
                text=text.replace('optimizer adamw\n    weight_decay 0.01','optimizer sgd')
            source.write_text(text)
            files={p.name:p.read_bytes() for p in folder.iterdir()}
            result=command(options(['probe',str(source),'--target','torch-cpu']))
            self.assertEqual(files,{p.name:p.read_bytes() for p in folder.iterdir()})
            return result

    def test_actual_f32_adamw_placement_includes_integer_labels_loss_and_frozen_leaf(self):
        r=self.trial()
        self.assertTrue(r['passed'])
        p=r['placement']
        self.assertEqual(p['expected_device'],'cpu')
        self.assertTrue(p['all_on_expected_device'])
        def desc(shape,dtype='torch.float32'):
            return dict(shape=shape,device='cpu',dtype=dtype)
        self.assertEqual(p['first_batch'],{'x':desc([16,4]),'labels':desc([16],'torch.int64')})
        expected={'p.w1':desc([4,16]),'p.b1':desc([16]),'p.w2':desc([16,3]),'p.b2':desc([3])}
        self.assertEqual(p['parameters_before'],expected)
        self.assertEqual(p['parameters_after'],expected)
        selected={k:v for k,v in expected.items() if k!='p.b1'}
        self.assertEqual(p['applied_gradients'],selected)
        self.assertEqual(p['optimizer']['adamw_first'],selected)
        self.assertEqual(p['optimizer']['adamw_second'],selected)
        self.assertEqual(p['optimizer']['velocity'],{})
        self.assertEqual(p['loss'],{'before':desc([]),'after':desc([])})
        self.assertTrue(r['frozen_unchanged'])

    def test_actual_f64_momentum_and_plain_sgd_slots(self):
        for optimizer in ('momentum','sgd'):
            with self.subTest(optimizer=optimizer):
                r=self.trial('f64',optimizer)
                p=r['placement']
                self.assertTrue(p['all_on_expected_device'])
                self.assertEqual(p['optimizer']['adamw_first'],{})
                self.assertEqual(p['optimizer']['adamw_second'],{})
                self.assertEqual(p['optimizer']['velocity'],p['applied_gradients'] if optimizer=='momentum' else {})
                self.assertEqual(p['loss']['before']['dtype'],'torch.float64')
