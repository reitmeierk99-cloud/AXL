import unittest

from axl.runtime import load_torch
from benchmarks.weight_formats import Matrix,block,encode_rows


class WeightTrafficTests(unittest.TestCase):
    def test_int8_weights_zero_rows_and_padded_outputs(self):
        t = load_torch()
        gen = t.Generator().manual_seed(35)
        rows = t.randn(19,16,generator=gen)
        rows[3].zero_()
        x = t.randn(2,1,16,generator=gen)
        with t.inference_mode():
            m = Matrix(t,16,19,"int8")
            m.put(0,rows[:7])
            m.put(7,rows[7:])
            m.finish()
            q,s = encode_rows(t,rows,"int8")
            reconstructed = q.float()*s[:,None]
            self.assertTrue(((rows-reconstructed).abs()<=s[:,None]*0.501).all())
            t.testing.assert_close(m(x),x@reconstructed.T,rtol=1e-5,atol=2e-6)
            self.assertEqual(m.nbytes,32*16+32*4)
            self.assertTrue((m(x)[...,3]==0).all())

    def test_dynamic_matches_native_kernel_and_counts_metadata(self):
        t = load_torch()
        gen = t.Generator().manual_seed(47)
        w = t.randn(32,16,generator=gen)
        x = t.randn(1,1,16,generator=gen)
        with t.inference_mode():
            m = Matrix(t,16,32,"dynamic")
            m.put(0,w)
            m.finish()
            q,s = encode_rows(t,w,"int8")
            native = t.quantize_per_channel(w,s.double(),t.zeros(32,dtype=t.int64),0,t.qint8)
            t.testing.assert_close(q,native.int_repr())
            packed = t.ops.quantized.linear_prepack(native,None)
            t.testing.assert_close(m(x),t.ops.quantized.linear_dynamic(x,packed,True))
            self.assertEqual(m.nbytes,32*16+32*16)

    def test_bfloat_and_fp32_block_keep_source_checks(self):
        t = load_torch()
        gen = t.Generator().manual_seed(17)
        x = t.randn(1,1,16,generator=gen)
        with t.inference_mode():
            for mode in ("ordinary","fp32","bf16"):
                matrices,weights = [],[]
                for k,n in ((16,24),(16,24),(24,16)):
                    rows = t.randn(n,k,generator=gen)*0.1
                    m = Matrix(t,k,n,mode)
                    m.put(0,rows)
                    m.finish()
                    weights.append(rows.T)
                    matrices.append(m)
                sites = []
                result = block(x,matrices,lambda site,v:sites.append(site))
                a = x@weights[0]
                gold = ((a*a.sigmoid())*(x@weights[1]))@weights[2]
                self.assertEqual(sites,[1,2,4,5,7])
                self.assertEqual(result.dtype,t.float32)
                t.testing.assert_close(result,gold,atol=1e-3 if mode=="bf16" else 2e-6,rtol=.02)
