"""CPU placement gates; meta is a nonexecuting sentinel, never a CUDA test."""
from pathlib import Path
import tempfile
import unittest

from axl.compiler import Reader
from axl.dataset import AdamW, restore_tensors
from axl.ir import Fault
from axl.runtime import bind, execute, execution_precision, initialize, load_torch, precision
from axl.safeweights import Catalog, write_shard
from axl.weight_store import PackedTensor
from axl.weight_formats import Matrix


class CPUPlacementTests(unittest.TestCase):
    def setUp(self):
        self.torch=load_torch()

    def test_empty_packed_tensor_ignores_ambient_device(self):
        t=self.torch
        empty=PackedTensor({'shape':[0],'dtype':'F32'},None)
        with t.device('meta'):
            value=empty.eager(t,t.float32)
        self.assertEqual(value.device.type,'cpu')
        self.assertEqual(value.tolist(),[])

    def test_empty_safetensor_ignores_ambient_device(self):
        t=self.torch
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'empty.safetensors'
            write_shard(path,{'empty':([0],'F32',b'')})
            catalog=Catalog(path,False)
            with t.device('meta'):
                value,_=catalog.load('empty',t)
            self.assertEqual(value.device.type,'cpu')
            self.assertEqual(value.tolist(),[])

    def test_cpu_matrix_allocations_ignore_ambient_device(self):
        t=self.torch
        with t.device('meta'):
            for mode in ('ordinary','fp32','bf16','int8','dynamic'):
                with self.subTest(mode=mode):
                    matrix=Matrix(t,4,3,mode)
                    self.assertEqual(matrix.weights.device.type,'cpu')
                    if matrix.scale is not None:
                        self.assertEqual(matrix.scale.device.type,'cpu')

    def test_dynamic_matrix_finishes_on_cpu_with_ambient_meta(self):
        t=self.torch
        matrix=Matrix(t,4,3,'dynamic')
        matrix.put(0,t.ones((3,4),dtype=t.float32,device='cpu'))
        with t.device('meta'):
            matrix.finish()
        result=matrix(t.ones((1,4),dtype=t.float32,device='cpu'))
        self.assertEqual(result.device.type,'cpu')
        self.assertEqual(result.tolist(),[[4.,4.,4.]])

    def test_cpu_restore_rejects_non_cpu_destination_before_mutating(self):
        t=self.torch
        live={'first':t.tensor([1.],dtype=t.float64,device='cpu'),
              'second':t.empty([1],dtype=t.float64,device='meta')}
        with self.assertRaises(Fault) as got:
            restore_tensors({'first':[4.],'second':[5.]},live,t)
        self.assertEqual(got.exception.data['code'],'E-CHECKPOINT')
        self.assertEqual(got.exception.data['parameter'],'second')
        self.assertEqual(live['first'].tolist(),[1.])

    def test_cpu_restore_rejects_wrong_precision_before_mutating(self):
        t=self.torch
        live={'first':t.tensor([1.],dtype=t.float64,device='cpu'),
              'second':t.tensor([2.],dtype=t.float32,device='cpu')}
        with execution_precision('f64'):
            with self.assertRaises(Fault) as got:
                restore_tensors({'first':[4.],'second':[5.]},live,t)
        self.assertEqual(got.exception.data['code'],'E-CHECKPOINT')
        self.assertEqual(got.exception.data['parameter'],'second')
        self.assertEqual(live['first'].tolist(),[1.])
        self.assertEqual(live['second'].tolist(),[2.])

    def test_numeric_allocations_initializer_and_optimizer_cpu_invariance(self):
        t=self.torch
        # Expected initializer is the existing CPU f64 draw and then the cast.
        baseline=initialize('p.w',(4,16),{'init':'xavier_uniform','seed':41},t).clone()
        source='''module proof.placement @v0_2
model P { params { w:Tensor[4,16;f64] = xavier_uniform(41) } forward(p:Self.params,x:Tensor[1,4;f64]) { return tensor_to_scalar(sum_all(x @ p.w)) + 1 } }
fn inputs(p:P.params,x:Tensor[1,4;f64],labels:Tensor[1;i64]) { return P.forward(p,x) }
'''
        reader=Reader(source,Path('placement.axl')); program=reader.compile(); fn=program['inputs']
        for kind,dtype in [('f64',t.float64),('f32',t.float32)]:
            with self.subTest(kind=kind), execution_precision(kind), t.device('meta'):
                args,leaves=bind(fn,{'p':{'w':{'init':'xavier_uniform','seed':41}},'x':[[1,2,3,4]],'labels':[0]},t)
                self.assertTrue(leaves['p.w'].equal(baseline.to(dtype)))
                self.assertEqual(leaves['labels'].dtype,t.int64)
                self.assertEqual(leaves['x'].dtype,dtype)
                self.assertTrue(all(v.device.type=='cpu' for v in leaves.values()))
                result=execute(program,fn,args,t,reader)
                self.assertEqual(result.device.type,'cpu'); self.assertEqual(result.dtype,dtype)
                state=AdamW((.9,.999,1e-8,.01),leaves,['p.w'],t)
                self.assertTrue(all(v.device.type=='cpu' and v.dtype==dtype for m in state.moments.values() for v in m.values()))
                saved=state.snapshot(); state.restore(saved,t)
                self.assertEqual(state.snapshot(),saved)
        self.assertEqual(precision.get(),'f64')

    def test_prebound_wrong_device_or_dtype_fails_without_changing_precision(self):
        t=self.torch
        source='''module proof.bind @v0_2
model P { params { w:Tensor[1;f64] = ones } forward(p:Self.params) { return p.w } }
'''
        r=Reader(source,Path('binding.axl')); fn=r.compile()['P.forward']
        for bad in (t.empty([1],dtype=t.float32,device='meta'),t.ones([1],dtype=t.float64,device='cpu')):
            with self.assertRaises(Fault) as got, execution_precision('f32'):
                bind(fn,{'p':{'w':bad}},t)
            self.assertEqual(got.exception.data['code'],'E-DTYPE')
            self.assertEqual(precision.get(),'f64')
