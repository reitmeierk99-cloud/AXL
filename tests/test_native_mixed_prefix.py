"""Actual packed BF16 native prefix, with checked dispatch, CPU only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from axl.compiler import Reader
from axl.ir import Fault
from axl.runtime import execution_precision, load_torch

EX = Path(__file__).resolve().parents[1]/"examples/qwen35-text"


class NativeMixedPrefixTests(unittest.TestCase):
    def test_actual_native_prefix_matches_dense_on_complete_synthetic_graph(self):
        from verification.native_mixed_prefix_gate import receipt as run
        receipt = run(EX)
        self.assertTrue(receipt['native_prefix_dispatch'])
        self.assertFalse(receipt['runtime_enabled'])
        self.assertFalse(receipt['native_checkpoint_verified'])
        self.assertTrue(receipt['passed'],receipt)
        self.assertEqual(receipt['executed_projection_sites'],200)
        self.assertEqual(receipt['resident_bytes'],212512)
        self.assertEqual(receipt['eager_bytes'],394112)
        self.assertEqual(receipt['bound_negative_controls'],['wrong_source_dtype','alias','trainable','wrong_bound_dtype'])
        self.assertTrue(receipt['same_mode_resume_exact'])
        self.assertTrue(receipt['frozen_base_exact'])
        self.assertTrue(receipt['packed_file_unchanged'])
        for step in receipt['steps']:
            self.assertTrue(all(r['passed'] for r in step['groups'].values()))
            self.assertEqual(step['projection_backward_sites'],198)
            self.assertEqual(step['projection_cast_elements'],320)

    def test_wrong_precision_and_unproven_paths_rejected(self):
        from axl.mixed_storage import NativeMixedPlan
        reader=Reader((EX/'text.axl').read_text(),EX/'text.axl')
        graph=reader.compile()
        adapter=reader.adapters['attention_delta']
        for paths in (['p.l0.conv'],['p.norm'],['p.no'],['p.embed'],['p.l0.qkv']*2):
            with self.subTest(paths=paths), self.assertRaises(Fault):
                NativeMixedPlan(graph,graph['adaptation_loss'],adapter,paths,projection_tile=5,gather_rows=3)
        with execution_precision('f64'):
            plan=NativeMixedPlan(graph,graph['adaptation_loss'],adapter,['p.l0.qkv'],projection_tile=5,gather_rows=3)
            with self.assertRaisesRegex(Fault,'explicit CPU f32'):
                plan.load({'parameters':{}},load_torch(),retained=True)


    def test_native_dispatch_checks_actual_values_and_ordinary_lora(self):
        from axl.mixed_storage import NativeMixedPlan
        from axl.factorized_lora import FactorizedPlan
        from axl.runtime import execute
        t=load_torch()
        with TemporaryDirectory() as folder,execution_precision('f32'):
            path=Path(folder)/'model.axl'
            path.write_text("""module demo @v0_2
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
""")
            reader=Reader(path.read_text(),path)
            graph=reader.compile()
            adapter=reader.adapters['a']
            plan=NativeMixedPlan(graph,graph['loss'],adapter,['p.w'],projection_tile=1,gather_rows=1)
            t0=t.tensor([[1.,2.],[3.,4.],[5.,6.]],dtype=t.bfloat16)
            weights={'embed':t0,'w':t.tensor([[1.,.5],[2.,1.]],dtype=t.bfloat16),
                     'v':t.tensor([[.5,1.],[1.,.5]],dtype=t.float32)}
            ids=t.tensor([[0,0,2]],dtype=t.int64)
            factors={'p.v.A':t.eye(2,requires_grad=True),'p.v.B':t.full((2,2),.1,requires_grad=True)}
            args=[weights,ids]
            stats={}
            bound=plan.bind(args,factors,t,stats)
            with self.assertRaisesRegex(Fault,'every proven'):
                bound.finish()
            with self.assertRaisesRegex(Fault,'does not match'):
                execute(dict(plan.program),plan.fn,args,t,reader,factorized=bound)
            with self.assertRaisesRegex(Fault,'differs from proof'):
                site=next(iter(plan.sites))
                bound.project(site,plan.fn.code[site[-1]-len(plan.fn.params)],[t.ones(1,2),weights['w'].clone()])
            # Rebinding must reject a new allocation substituted into the
            # original record, even though dtype, shape and bytes still match.
            old=weights['w']
            weights['w']=old.clone()
            with self.assertRaisesRegex(Fault,'changed after'):
                execute(plan.program,plan.fn,args,t,reader,factorized=bound)
            weights['w']=old
            with self.assertRaisesRegex(Fault,'aliased factor'):
                plan.bind(args,{'p.v.A':weights['v'],'p.v.B':factors['p.v.B']},t,{})
            trace=[]
            got=execute(plan.program,plan.fn,args,t,reader,factorized=bound,
                        trace=lambda f,i,ins,v:trace.append((ins.op,v.dtype)))
            eager={k:v.float() for k,v in weights.items()}
            ref_args=[eager,ids]
            ref=FactorizedPlan(plan.program,plan.fn,adapter).bind(ref_args,factors,t)
            expected=execute(plan.program,plan.fn,ref_args,t,reader,factorized=ref)
            self.assertTrue(t.allclose(got,expected,atol=2e-6,rtol=2e-5))
            self.assertEqual(got.dtype,t.float32)
            self.assertEqual(bound.visited,set(bound.plan.sites))
            self.assertEqual(stats['p.w']['max_cast_elements'],2)
            self.assertEqual(stats['p.embed']['max_gather_elements'],2)
            self.assertTrue(all(dtype==t.float32 for op,dtype in trace if not op.startswith('field:')))
            self.assertEqual(len(t.autograd.grad(got.sum(),tuple(factors.values()))),2)


if __name__=='__main__':
    unittest.main()
