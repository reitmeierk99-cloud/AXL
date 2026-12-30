"""Qualification of a frozen tied BF16 table, not a native runtime feature."""
import sys
import unittest

from axl.runtime import load_torch


class TiedStorageGateTests(unittest.TestCase):
    def test_repeated_gather_and_untargeted_tail_normalization(self):
        from verification.tied_storage_gate import gather, tied_loss
        t = load_torch()
        w = t.tensor([[1,0],[0,1],[.5,-.5],[-1,0],[4,0]],dtype=t.bfloat16)
        stats = {}
        x = gather(w,t.tensor([0,0,1]),2,t,stats).requires_grad_()
        self.assertTrue(t.equal(x,t.tensor([[1.,0.],[1.,0.],[0.,1.]])))
        loss = tied_loss(x,w,t.tensor([1,2,-100]),t.tensor([1,1,0]),2,2,t,stats)
        grad, = t.autograd.grad(loss,x)
        self.assertAlmostEqual(loss.item(),3.8498797576,places=6)
        t.testing.assert_close(grad,t.tensor([[1.836202771,-.498544418],[1.586202771,.251455582],[0,0]]),atol=2e-6,rtol=2e-5)
        self.assertEqual(stats['forward_tiles'],6)
        self.assertEqual(stats['backward_tiles'],3)
        self.assertEqual(stats['max_gather_elements'],4)
        self.assertEqual(stats['max_cast_elements'],4)
        self.assertEqual(stats['max_forward_cast_elements'],4)
        self.assertEqual(stats['max_backward_cast_elements'],4)
        self.assertEqual(stats['max_logits_elements'],4)

    def test_large_common_logit_offset_and_no_grad(self):
        from verification.tied_storage_gate import tied_loss
        t=load_torch()
        w=t.full((3,1),1024.,dtype=t.bfloat16)
        x=t.tensor([[1024.]],requires_grad=True)
        y=t.tensor([0])
        mask=t.tensor([1])
        loss=tied_loss(x,w,y,mask,1,2,t)
        # Normalizing z-max across tiles must retain the small log(3).
        self.assertAlmostEqual(loss.item(),1.0986122886681098,places=6)
        g,=t.autograd.grad(loss,x)
        t.testing.assert_close(g,t.zeros_like(g),atol=1e-4,rtol=0)
        with t.no_grad():
            val=tied_loss(x,w,y,mask,1,2,t)
            self.assertFalse(val.requires_grad)
            self.assertEqual(val.item(),loss.item())

    def test_checks_inactive_overflow_and_bad_inputs(self):
        from verification.tied_storage_gate import gather, tied_loss
        t=load_torch()
        w=t.tensor([[1,0],[0,1],[.5,-.5],[-1,0],[4,0]],dtype=t.bfloat16)
        x=t.tensor([[1.,0.],[1.,0.],[1e38,0.]])
        y=t.tensor([1,2,-100])
        a=t.tensor([1,1,0])
        with self.assertRaisesRegex(ValueError,'Nonfinite.*projection'):
            tied_loss(x,w,y,a,2,2,t)
        x[-1]=0
        for labels,mask,wt,r,v in [
            (y,t.zeros_like(a),w,2,2),
            (t.tensor([5,2,-100]),a,w,2,2),
            (y,t.tensor([1,2,0]),w,2,2),
            (y,a,w.float(),2,2),
            (y,a,w.clone().requires_grad_(),2,2),
            (y,a,w,0,2),
            (y,a,w,2,0),
            (y,a,t.full_like(w,float('nan')),2,2),
        ]:
            with self.subTest(labels=labels,mask=mask,rows=r,vocab=v):
                with self.assertRaises(ValueError):
                    tied_loss(x,wt,labels,mask,r,v,t)
        for ids in (t.tensor([-1,0]),t.tensor([5,0]),t.tensor([1.,0.])):
            with self.assertRaises(ValueError):
                gather(w,ids,2,t)

    @unittest.skipUnless(sys.platform.startswith('linux'),'Linux process RSS receipt')
    def test_packed_tied_table_train_and_export(self):
        from verification.tied_storage_gate import compare_table
        r=compare_table(vocab=23,width=7,positions=5,rank=3,rows=2,vocab_tile=5)
        self.assertTrue(r['passed'],r)
        self.assertTrue(r['packed_export_bytes_exact'])
        self.assertTrue(r['base_file_unchanged'])
        self.assertTrue(r['bounded']['frozen_exact'])
        self.assertTrue(r['bounded']['resume_exact'])
        self.assertEqual(r['bounded']['base_tensor_bytes'],23*7*2)
        self.assertEqual(r['bounded']['max_cast_elements'],5*7)
        self.assertEqual(r['bounded']['max_logits_elements'],2*5)
        self.assertEqual(r['bounded']['saved_fp32_table_bytes'],0)
        self.assertFalse(r['runtime_enabled'])
        self.assertFalse(r['gpu_verified'])
