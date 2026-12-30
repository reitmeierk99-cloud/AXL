"""Native CPU mixed prefix and bounded tied-head CE, no public recipe."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import unittest
from axl.compiler import Reader
from axl.ir import Fault, masked_cross_entropy
from axl.runtime import execution_precision, load_torch

MODEL = """module demo @v0_2
runtime cpu f32
model M {
 params { embed:Tensor[3,2;f64], w:Tensor[2,2;f64], v:Tensor[2,2;f64] }
 forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
   let x = embedding(tokens,p.embed)
   let h = (x @ p.w) @ p.v
   return h @ transpose(p.embed,[1,0])
 }
}
fn loss[B:dim,T:dim](p:M.params,tokens:Tensor[B,T;i64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64]) {
 return masked_cross_entropy(M.forward(p,tokens),targets,mask)
}
adapter a for M.forward { lora [p.v] rank 2 alpha 2 }
"""


class NativeMixedLossTests(unittest.TestCase):
    def test_pooled_numerator_selects_correct_candidate_including_empty_batch(self):
        from axl.mixed_storage import tied_eval_sum
        t=load_torch()
        w=t.tensor([[0],[1]],dtype=t.bfloat16)
        labels=t.tensor([[0,0,0],[0,-100,-100],[-100,-100,-100]])
        mask=t.tensor([[1,1,1],[1,0,0],[0,0,0]])
        candidates=[t.tensor([[-3.,-3.,-3.],[1.5,0,0],[0,0,0]]),t.zeros(3,3)]
        expected=[.46179383317599465,.6931471805599453]
        with t.no_grad():
            for order in ([0,1,2],[2,0,1]):
                for grouping in ([1,1,1],[2,1],[3]):
                    scores=[]
                    for h in candidates:
                        parts=[]; offset=0
                        for size in grouping:
                            idx=order[offset:offset+size]
                            offset+=size
                            parts.append(tied_eval_sum(h[idx].reshape(-1,1),w,labels[idx].flatten(),mask[idx].flatten(),2,1,t))
                        scores.append(math.fsum(n for n,_ in parts)/sum(c for _,c in parts))
                    for a,b in zip(scores,expected):
                        self.assertAlmostEqual(a,b,places=6)
                    self.assertLess(scores[0],scores[1])
            a=candidates[0]
            parts=[tied_eval_sum(a[i,:,None],w,labels[i],mask[i],2,1,t) for i in range(3)]
            self.assertEqual([c for _,c in parts],[3,1,0])
            self.assertAlmostEqual(parts[0][0],.1457620547212262,places=6)
            self.assertAlmostEqual(parts[1][0],1.7014132779827524,places=6)
            self.assertEqual(parts[2],(0.,0))
            self.assertGreater((parts[0][0]/3+parts[1][0])/2,expected[1])

    def test_eval_empty_checks_projection_and_rejects_grad_context(self):
        from axl.mixed_storage import tied_eval_sum
        t=load_torch()
        w=t.tensor([[1.],[4.]],dtype=t.bfloat16)
        labels=t.tensor([-100,-100]); mask=t.zeros_like(labels)
        with self.assertRaisesRegex(ValueError,'no-grad'):
            tied_eval_sum(t.zeros(2,1),w,labels,mask,1,1,t)
        stats={}
        with t.no_grad():
            self.assertEqual(tied_eval_sum(t.zeros(2,1),w,labels,mask,1,1,t,stats),(0.,0))
            self.assertEqual(stats['forward_tiles'],4)
            with self.assertRaisesRegex(ValueError,'Nonfinite.*projection'):
                tied_eval_sum(t.tensor([[0.],[1e38]]),w,labels,mask,1,1,t)
            with self.assertRaisesRegex(ValueError,'Nonfinite.*weight'):
                tied_eval_sum(t.zeros(2,1),t.full_like(w,float('nan')),labels,mask,1,1,t)

    def test_native_measure_winner_and_fp32_range(self):
        from axl.mixed_storage import NativeMixedPlan
        t=load_torch()
        # A scalar hidden projection, 2 vocabulary rows. A produces
        # logit differences -3 and 1.5 for token 0 and 1; B produces 0.
        model=MODEL.replace('Tensor[3,2;f64]','Tensor[2,1;f64]').replace(
            'Tensor[2,2;f64]','Tensor[1,1;f64]').replace('rank 2 alpha 2','rank 1 alpha 1')
        with TemporaryDirectory() as folder,execution_precision('f32'),t.no_grad():
            path=Path(folder)/'model.axl'; path.write_text(model)
            reader=Reader(model,path); graph=reader.compile()
            entry=graph['loss']; adapter=reader.adapters['a']
            weights={'embed':t.tensor([[-3.],[1.5]],dtype=t.bfloat16),
                     'w':t.ones((1,1),dtype=t.bfloat16),'v':t.zeros((1,1))}
            ids=t.tensor([[0,0,0],[1,0,0],[0,0,0]])
            labels=t.tensor([[0,0,0],[0,-100,-100],[-100,-100,-100]])
            mask=t.tensor([[1,1,1],[1,0,0],[0,0,0]])
            factors=[{'p.v.A':t.ones((1,1)),'p.v.B':t.full((1,1),x)} for x in (1/4.5,0.)]
            for limit in (1,2,3):
                plan=NativeMixedPlan(graph,entry,adapter,['p.w'],projection_tile=1,gather_rows=1,
                                     loss_rows=2,vocab_tile=1,eval_examples=limit)
                for order in ([0,1,2],[2,0,1]):
                    scores=[plan.measure(graph,entry,[weights,ids[order],labels[order],mask[order]],
                                         f,t,reader,stats={}) for f in factors]
                    self.assertAlmostEqual(scores[0],.46179383317599465,places=6)
                    self.assertAlmostEqual(scores[1],.6931471805599453,places=6)
                    self.assertLess(scores[0],scores[1])
            # Correct range is FP32, not the storage dtype. Two large finite
            # losses have a pooled numerator above BF16 max but below FP32 max.
            weights['embed']=t.tensor([[0.],[1.]],dtype=t.bfloat16)
            weights['v']=t.full((1,1),1.698e38)
            plan=NativeMixedPlan(graph,entry,adapter,['p.w'],projection_tile=1,gather_rows=1,
                                 loss_rows=1,vocab_tile=1,eval_examples=1)
            def wide(n):
                return plan.measure(graph,entry,[weights,t.ones(n,1,dtype=t.int64),
                    t.zeros(n,1,dtype=t.int64),t.ones(n,1,dtype=t.int64)],factors[1],t,reader,stats={})
            score=wide(2)
            self.assertGreater(2*score,t.finfo(t.bfloat16).max)
            self.assertLess(2*score,t.finfo(t.float32).max)
            self.assertTrue(math.isclose(score,1.698e38,rel_tol=2e-6))
            with self.assertRaisesRegex(Fault,'Nonfinite'):
                wide(3)

    def test_full_graph_native_loss_receipt(self):
        from verification.native_mixed_loss_gate import receipt
        r=receipt()
        self.assertTrue(r['passed'],r)
        self.assertTrue(r['native_loss_verified'])
        self.assertFalse(r['public_training_mode'])
        self.assertFalse(r['native_checkpoint_verified'])
        self.assertTrue(r['frozen_base_exact'])
        self.assertTrue(r['packed_file_unchanged'])
        self.assertEqual(r['executed_projection_sites'],200)
        self.assertEqual(r['evaluation']['active_count'],4)
        self.assertEqual(r['evaluation']['max_examples_per_batch'],1)
        self.assertAlmostEqual(r['evaluation']['mixed_loss'],r['evaluation']['reference_loss'],places=5)
        self.assertEqual(r['evaluation']['projected_token_rows'],18)
        self.assertTrue(r['evaluation']['empty_split_rejected'])

    def test_checked_native_loss_gradient_and_split_evaluation(self):
        from axl.mixed_storage import NativeMixedPlan
        t=load_torch()
        with TemporaryDirectory() as folder,execution_precision('f32'):
            path=Path(folder)/'model.axl'; path.write_text(MODEL)
            reader=Reader(MODEL,path); graph=reader.compile()
            adapter=reader.adapters['a']; entry=graph['loss']
            plan=NativeMixedPlan(graph,entry,adapter,['p.w'],projection_tile=1,gather_rows=1,
                                 loss_rows=2,vocab_tile=2,eval_examples=1)
            weights={'embed':t.tensor([[1.,2.],[3.,4.],[5.,6.]],dtype=t.bfloat16),
                     'w':t.tensor([[1.,.5],[2.,1.]],dtype=t.bfloat16),
                     'v':t.tensor([[.5,1.],[1.,.5]],dtype=t.float32)}
            ids=t.tensor([[0,1,2],[2,1,0],[1,1,0]])
            labels=t.tensor([[0,1,2],[2,-100,-100],[-100,-100,-100]])
            mask=t.tensor([[1,1,1],[1,0,0],[0,0,0]])
            factors={'p.v.A':t.eye(2,requires_grad=True),'p.v.B':t.full((2,2),.1,requires_grad=True)}
            args=[weights,ids,labels,mask]
            stats={}
            got=plan.evaluate(graph,entry,args,factors,t,reader,stats=stats)
            h=((weights['embed'].float()[ids]@weights['w'].float())@
               (weights['v']+factors['p.v.A']@factors['p.v.B']))
            expected=masked_cross_entropy(h@weights['embed'].float().T,labels,mask)
            t.testing.assert_close(got,expected,atol=2e-6,rtol=2e-5)
            for a,b in zip(t.autograd.grad(got,tuple(factors.values())),t.autograd.grad(expected,tuple(factors.values()))):
                t.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
            self.assertEqual(stats['tied_loss']['max_cast_elements'],4)
            self.assertEqual(stats['tied_loss']['max_logits_elements'],4)
            with t.no_grad():
                ev={}
                self.assertAlmostEqual(plan.measure(graph,entry,args,factors,t,reader,stats=ev),expected.item(),places=5)
                # Every row in every split batch, even the all-inactive one.
                self.assertEqual(ev['tied_loss']['forward_tiles'],12)
                with self.assertRaisesRegex(Fault,'nonempty'):
                    plan.measure(graph,entry,[weights,ids,labels,t.zeros_like(mask)],factors,t,reader,stats={})
                with self.assertRaisesRegex(Fault,'proof'):
                    plan.measure(dict(graph),entry,args,factors,t,reader,stats={})
            with self.assertRaisesRegex(Fault,'no-grad'):
                plan.measure(graph,entry,args,factors,t,reader,stats={})
            with self.assertRaises(Fault):
                plan.evaluate(graph,entry,[weights,ids,labels,t.zeros_like(mask)],factors,t,reader,stats={})
            with self.assertRaises(Fault):
                plan.evaluate(graph,entry,[weights,ids,labels.reshape(1,9),mask.reshape(1,9)],factors,t,reader,stats={})
            self.assertEqual(plan.signature['loss_rows'],2)
            self.assertEqual(plan.signature['vocab_tile'],2)
            self.assertEqual(plan.signature['eval_examples'],1)


if __name__=='__main__':
    unittest.main()
