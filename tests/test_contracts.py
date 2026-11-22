from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from axl.cli import command,options
from axl.compiler import Reader
from axl.decode import SequenceCache,DecodeSession
from axl.ir import Fault


EX = Path(__file__).resolve().parents[1]/"examples"
TRAINED = EX/"order_contract.axl"
QWEN = EX/"qwen35-text/contracts.axl"


def run(path,case,*extra):
    return command(options(["benchmark",str(path),"--case",case,*extra]))


class Contracts(unittest.TestCase):
    def test_check_policy_errors_and_unknown_metrics(self):
        source = QWEN.read_text()
        for edit in (source.replace("1.05","-1"),source.replace("min_speedup","unknown_metric"),
                     source.replace("candidate combined","candidate typo"),
                     source.replace("min_top1 0.99","min_top1 1.1"),source.replace("max_mean_kl 0.001",""),
                     source.replace('decode "FF.forward" dynamic','decode "FF.forward" unknown')):
            with self.subTest(edit=edit[-120:]),self.assertRaises(Fault):
                Reader(edit,QWEN).compile()

    def test_timing_budget_verdict_and_replay(self):
        source = QWEN.read_text().replace("1.05","1000000").replace("tokens 8 repeats 6","tokens 2 repeats 1")
        reader = Reader(source,QWEN)
        reader.compile()
        from axl.framework import benchmark
        r = benchmark(reader,"grouped")
        self.assertEqual(r["status"],"failed")
        self.assertEqual([c["metric"] for c in r["criteria"] if not c["passed"]],["min_speedup"])
        self.assertIsNone(benchmark(reader,"grouped","workload:0")["first_divergence"])
        with self.assertRaises(Fault):
            benchmark(reader,"grouped","workload:99")

    def test_hidden_cache_divergence_is_located(self):
        base = SequenceCache.apply
        def changed(cache,key,ins,args):
            out = base(cache,key,ins,args)
            if cache.grouped_checks and cache.position and ins.op=="gated_delta":
                cache.states[key] = cache.states[key]+0.01
            return out
        with patch.object(SequenceCache,"apply",changed):
            replay = run(QWEN,"grouped","--replay","workload:0")
        d = replay["first_divergence"]
        self.assertEqual((d["step"],d["component"],d["operation"]),(1,"gated_delta","gated_delta"))
        self.assertTrue(d["call_path"])
        self.assertNotEqual(d["expected"],d["actual"])

    def test_trained_heldout_and_deployed_commands(self):
        r = run(TRAINED,"routing")
        self.assertTrue(r["passed"])
        self.assertEqual(r["evidence"]["checkpoint_step"],720)
        self.assertEqual(r["quality"]["exact"],r["quality"]["rows"])
        replay = run(TRAINED,"routing","--replay","heldout:0")
        d = replay["first_divergence"]
        self.assertEqual((d["step"],d["location"]["definition"]),(1,"DecoderBlock.forward"))
        gen = command(options(["generate",str(TRAINED),"--generation","compact_route",
                               "--prompt","PACK PIN/1/EAST -> "]))
        self.assertEqual(gen["generated_ids"],[69,65,83,84,257])
        with TemporaryDirectory() as temp:
            ids = Path(temp)/"ids.json"
            ids.write_text('{"tokens":[[256,80,65,67,75]]}')
            result = command(options(["decode",str(EX/"orders.axl"),"--entry","OrderLM.forward",
                "--model",str(EX/"orders.model.json"),"--inputs",str(ids),"--max-new-tokens","3",
                "--policy-file",str(TRAINED),"--plan","compact"]))
            self.assertGreater(result["extra_weight_bytes"],0)

    def test_missing_trained_evidence_and_competing_probabilities(self):
        self.assertEqual(run(QWEN,"int8_fixture")["status"],"needs_evidence")
        original = DecodeSession.push
        def shifted(s,*args,**kwargs):
            value = original(s,*args,**kwargs)
            if s.cache.lowering.spec["decode"]:
                value = value.clone()
                value[...,1] += 100
            return value
        with patch.object(DecodeSession,"push",shifted):
            q = run(TRAINED,"routing","--replay","heldout:0")["quality"]
        self.assertFalse(q["exact"])
        self.assertLess(q["matches"],q["tokens"])
        change = q["first_changed_prediction"]
        self.assertNotEqual(change["reference_id"],change["candidate_id"])
        self.assertGreater(*change["reference_probabilities"])

    def test_compact_formats_replay_and_reject_unreachable_target(self):
        from axl.framework import benchmark
        source = QWEN.read_text()
        for mode in ("bf16","int8","dynamic","native"):
            with self.subTest(mode=mode):
                reader = Reader(source.replace('decode "FF.forward" dynamic',f'decode "FF.forward" {mode}')
                                .replace("tokens 8 repeats 4","tokens 2 repeats 1"),QWEN)
                reader.compile()
                result = benchmark(reader,"int8_fixture","workload:0")
                self.assertEqual(result["positions"],2)
                if mode=="native":
                    self.assertIsNone(result["first_divergence"])
                else:
                    self.assertEqual(result["first_divergence"]["location"]["definition"],"FF.forward")
        reader = Reader(source.replace('decode "FF.forward" dynamic','decode "Missing.forward" dynamic'),QWEN)
        reader.compile()
        error = benchmark(reader,"int8_fixture","workload:0")
        self.assertFalse(error["passed"])
        self.assertEqual(error["diagnostic"]["code"],"E-DEPLOY")
