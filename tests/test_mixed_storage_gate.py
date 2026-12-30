"""Qualification of an explicit mixed packed-storage plan, not a runtime mode."""
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axl.compiler import Reader
from axl.ir import Fault

EX = Path(__file__).resolve().parents[1] / "examples/qwen35-text"


class MixedStorageGateTests(unittest.TestCase):
    def test_full_declared_path_plan_keeps_sensitive_leaves_eager(self):
        from verification.mixed_storage_gate import qwen_plan
        reader = Reader((EX/"text.axl").read_text(),EX/"text.axl")
        plan = qwen_plan(reader, reader.compile())
        self.assertEqual(len(plan.roles), 426)
        self.assertEqual(len(plan.sites), 200)
        self.assertEqual(sum(v=="projection-bf16" for v in plan.roles.values()),200)
        self.assertEqual(plan.roles["p.embed"],"tied-bf16")
        for path in ("p.l0.a","p.l0.b","p.l0.log_a","p.l0.dt","p.l0.conv","p.l3.qnorm","p.norm"):
            self.assertEqual(plan.roles[path],"eager-fp32")
        self.assertEqual(plan.resident_bytes, sum(
            (2 if role!="eager-fp32" else 4)*prod(plan.shapes[path])
            for path,role in plan.roles.items()))
        self.assertEqual(plan.resident_bytes,8421289984)

    def test_refuses_unproven_or_trainable_path(self):
        from verification.mixed_storage_gate import MixedPlan
        reader = Reader((EX/"text.axl").read_text(),EX/"text.axl")
        program = reader.compile()
        adapter = reader.adapters["attention_delta"]
        for paths,train in [(["p.l0.conv"],()),(["p.norm"],()),
                            (["p.missing"],()),(["p.embed"],()),
                            (["p.l0.qkv"]*2,()), (["p.l0.qkv"],("p.l0.qkv",)),
                            (["p.l0.qkv"],("p.embed",))]:
            with self.subTest(paths=paths,train=train),self.assertRaises(Fault):
                MixedPlan(program,program["adaptation_loss"],adapter,paths,trainable=train)

    def test_refuses_same_projection_matrix_with_extra_consumer(self):
        from verification.mixed_storage_gate import MixedPlan
        with TemporaryDirectory() as folder:
            path = Path(folder)/"changed.axl"
            # Compile a small, legal graph, then add a second consumer of the
            # candidate weight. Neither one valid site nor matching shape is enough.
            path.write_text("""module trial @v0_2
runtime cpu f32
model M {
 params { embed:Tensor[2,2;f64], w:Tensor[2,2;f64], v:Tensor[2,2;f64] }
 forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
   let x = embedding(tokens,p.embed)
   let h = (x @ p.w) @ p.v + (x @ p.w)
   return h @ transpose(p.embed,[1,0])
 }
}
fn loss[B:dim,T:dim](p:M.params,tokens:Tensor[B,T;i64],targets:Tensor[B,T;i64],mask:Tensor[B,T;i64]) {
 return masked_cross_entropy(M.forward(p,tokens),targets,mask)
}
adapter a for M.forward { lora [p.v] rank 1 alpha 1 }
""")
            reader=Reader(path.read_text(),path)
            program=reader.compile()
            with self.assertRaises(Fault):
                MixedPlan(program,program["loss"],reader.adapters["a"],["p.w"])

    def test_actual_packed_full_graph_mixed_load_and_training(self):
        from verification.mixed_storage_gate import tiny_receipt
        receipt = tiny_receipt(EX)
        self.assertTrue(receipt["passed"],receipt)
        self.assertEqual(receipt["retained_leaves"],201)
        self.assertEqual(receipt["eager_leaves"],225)
        self.assertEqual(receipt["executed_projection_sites"],200)
        self.assertEqual(receipt["resident_bytes"],212512)
        self.assertEqual(receipt["eager_bytes"],394112)
        self.assertEqual(receipt["bound_negative_controls"],["wrong_source_dtype","alias","trainable","wrong_bound_dtype"])
        self.assertTrue(receipt["frozen_base_exact"])
        self.assertTrue(receipt["packed_file_unchanged"])
        self.assertTrue(receipt["same_mode_resume_exact"])
        self.assertFalse(receipt["runtime_enabled"])
        self.assertFalse(receipt["gpu_verified"])
        self.assertEqual(len(receipt["steps"]),2)
        for step in receipt["steps"]:
            self.assertTrue(step["groups"]["hidden_gradient"]["passed"])
            self.assertTrue(step["groups"]["factor_gradients"]["passed"])
            self.assertEqual(step["observed_retained_projections"],200)
            self.assertEqual(step["projection_backward_sites"],198)
            self.assertEqual(step["projection_cast_elements"],320)
            self.assertEqual(step["head_cast_elements"],112)


if __name__ == "__main__":
    unittest.main()
