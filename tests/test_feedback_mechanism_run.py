"""Inference-free protocol checks. All simulated records are TEST_DOUBLE."""
import datetime as dt
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import feedback_mechanism_run as run
from dev_eval.supervision import WallBudget, supervised, arm_parent_death
from dev_eval.store import BudgetExceeded


class Double:
    origin = run.DOUBLE

    def __init__(self, cases, mode="encoder"):
        self.lookup = {c["prompt"]: c for c in cases}
        self.mode, self.step, self.loads, self.calls = mode, None, [], 0

    def load(self, step, journal):
        self.step = step
        self.loads.append(step)
        journal.event("TEST_DOUBLE_LOAD", step=step)

    def close(self):
        pass

    def score(self, prompts):
        self.calls += len(prompts)
        if self.mode == "error":
            raise RuntimeError("injected batch failure")
        result = []
        for prompt in prompts:
            c = self.lookup[prompt]
            selected = c["target"]
            if (c["phase"] == "qualification" and
                    (self.mode == "failed_gate" or
                     (self.mode == "failed_late_gate" and self.step == "step143000"))):
                selected = "D" if selected != "D" else "A"
            elif (c["phase"] == "formal" and self.step == "step16000"
                  and c["kind"] == "NEG"):
                selected = "A"
            logits = [0.0] * 4
            logits[run.design.LABELS.index(selected)] = 5.0
            result.append(dict(option_logits=logits, log_partition=math.log(math.exp(5) + 103),
                               full_top1_token_id=329, visible_tokens=16,
                               allocator_peak_reserved_bytes=0))
        return result


def _short(payload, deadline):
    Path(payload["file"]).write_text("CPU_ONLY", encoding="utf-8")


def _hang(payload, deadline):
    Path(payload["pid"]).write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(30)


def _outer(payload):
    lease = WallBudget(payload["ledger"], 20, "CPU_PARENT_DEATH_ONLY")
    supervised(_hang, payload, lease)


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope, cls.config, cls.cases = run.verify_scope()

    def test_frozen_materials_match_previous_design_exactly(self):
        previous = run.read(ROOT / "evidence/DRSI-FEEDBACK-MECHANISM-v1/design_check.json")
        for phase, name in (("formal", "formal"), ("qualification", "qualification")):
            texts = sorted(c["prompt"] for c in self.cases if c["phase"] == phase)
            self.assertEqual(run.design.stable_hash(texts),
                             previous["prompt_manifest"]["step16000"][name + "_sorted_prompt_sha256"])
        self.assertEqual(len(self.cases), 4644)
        self.assertEqual(len({c["prompt"] for c in self.cases}), 4644)
        self.assertEqual(run.packed_cases(self.cases), run.CASES.read_bytes())

    def test_right_padding_masks_and_empty_or_overlong_rejection(self):
        ids, mask, pos, lengths = run.padded_inputs([[10, 11], [20]], cap=4)
        self.assertEqual(ids, [[10, 11, 0, 0], [20, 0, 0, 0]])
        self.assertEqual(mask, [[1, 1, 0, 0], [1, 0, 0, 0]])
        self.assertEqual(pos, [[0, 1, 2, 3]] * 2)
        self.assertEqual(lengths, [2, 1])
        for bad in ([], [[]], [[1] * 513]):
            with self.assertRaises(ValueError):
                run.padded_inputs(bad)

    def test_claimed_study_cannot_regenerate_scope_to_reset_it(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run,"RUN",Path(folder)):
            with self.assertRaisesRegex(ValueError,"already claimed"):
                run.prepare()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Existing NumPy unavailable on this CPU host")
    def test_actual_array_gather_uses_last_real_position_instead_of_padding(self):
        import numpy as np
        logits = np.zeros((2, 4, 4))
        logits[0, 1] = [1, 2, 3, 4]
        logits[1, 0] = [4, 3, 2, 1]
        logits[:, -1] = [99, 0, 0, 0]
        self.assertEqual(run.last_token_rows(logits, [2, 1]).tolist(),
                         [[1, 2, 3, 4], [4, 3, 2, 1]])

    def test_tie_rule_underflow_and_invalid_logits(self):
        m = run.option_metrics([-1000.] * 4, 0.0)
        self.assertEqual((m["selected"], m["option_mass"], m["top_two_margin"]), ("A", 0, 0))
        self.assertEqual(run.option_metrics([0, 5, 0, 0], math.log(math.exp(5)+3))["selected"], "B")
        for values, z in (([math.nan, 0, 0, 0], 10), ([10, 0, 0, 0], 0),
                          ([0, 0, 0, 0], 0)):
            with self.assertRaises(ValueError):
                run.option_metrics(values, z)

    def test_rejects_before_backend_or_network_without_approval(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "not-approved.json"
            p.write_text('{"approved":false}', encoding="utf-8")
            with mock.patch.object(run, "RealBackend") as backend, \
                 mock.patch.object(run.urllib.request, "urlopen") as network:
                with self.assertRaisesRegex(ValueError, "approval required"):
                    run.run(p)
                with self.assertRaisesRegex(ValueError, "approval required"):
                    run._worker({"approval": str(p), "out": folder}, time.monotonic()+1)
                backend.assert_not_called()
                network.assert_not_called()

    def test_exact_scope_and_review_approval_binding_pure_fixture(self):
        now = dt.datetime(2026, 12, 6, tzinfo=dt.timezone.utc)
        site = dict(hostname="CPU_TEST_ONLY", gpu_uuid="NO_GPU", gpu_name="NO_MODEL",
                    lease_started_at=now.isoformat(),
                    provider_auto_stop_at=(now+dt.timedelta(hours=2)).isoformat(),
                    hourly_price_cny=10, fixed_charge_cny=0, billing_quantum_seconds=60,
                    auto_stop_confirmed_by="TEST_DOUBLE_NOT_REAL_APPROVAL")
        approval = dict(approved=True, approved_by="TEST_DOUBLE_IN_MEMORY_ONLY", protocol=run.PROTOCOL,
                        scope_sha256="scope", review_sha256="review", site=site,
                        accept_allocator_only_vram_limit=True)
        review = dict(scope_sha256="scope", decision="PASS_FOR_RESEARCHER_REVIEW")
        self.assertEqual(run.validate_approval(approval,"scope","review",review,self.config,now),7200)
        for field in ("scope_sha256","review_sha256","protocol"):
            bad = dict(approval, **{field:"wrong"})
            with self.assertRaises(ValueError):
                run.validate_approval(bad,"scope","review",review,self.config,now)
        with self.assertRaisesRegex(ValueError,"allocator measurement boundary"):
            run.validate_approval(dict(approval,accept_allocator_only_vram_limit=False),
                                  "scope","review",review,self.config,now)
        # No approval document is written, and no backend exists in this fixture.

    def test_billing_rounding_fees_and_provider_stop_are_inside_caps(self):
        start = dt.datetime(2026, 12, 6, tzinfo=dt.timezone.utc)
        site = dict(lease_started_at=start.isoformat(), hourly_price_cny=15,
                    fixed_charge_cny=1, billing_quantum_seconds=3600,
                    provider_auto_stop_at=(start+dt.timedelta(hours=1)).isoformat(),
                    auto_stop_confirmed_by="TEST_DOUBLE_ONLY")
        self.assertEqual(run.rental_window({"site":site},self.config["budget"],start),3600)
        site["provider_auto_stop_at"]=(start+dt.timedelta(hours=2)).isoformat()
        with self.assertRaises(ValueError):
            run.rental_window({"site":site},self.config["budget"],start)
        site["provider_auto_stop_at"]=(start+dt.timedelta(hours=1)).isoformat()
        site["auto_stop_confirmed_by"]=""
        with self.assertRaises(ValueError):
            run.rental_window({"site":site},self.config["budget"],start)

    def test_future_expired_or_nonfinite_rental_input_rejected(self):
        now = dt.datetime(2026, 12, 6, tzinfo=dt.timezone.utc)
        site = dict(lease_started_at=(now+dt.timedelta(seconds=1)).isoformat(),
                    provider_auto_stop_at=(now+dt.timedelta(hours=1)).isoformat(),
                    hourly_price_cny=10, fixed_charge_cny=0, billing_quantum_seconds=60,
                    auto_stop_confirmed_by="TEST_DOUBLE_ONLY")
        with self.assertRaises(ValueError):
            run.rental_window({"site":site},self.config["budget"],now)
        site["lease_started_at"]=(now-dt.timedelta(hours=3)).isoformat()
        with self.assertRaises(ValueError):
            run.rental_window({"site":site},self.config["budget"],now)
        site["hourly_price_cny"]="NaN"
        with self.assertRaises(ValueError):
            run.rental_window({"site":site},self.config["budget"],now)

    def test_asset_validation_checks_bytes_not_only_filename_or_length(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"unit.txt"
            path.write_bytes(b"abc")
            asset=dict(path="unit.txt",size=3,sha256=run.hashlib.sha256(b"abc").hexdigest())
            run.verify_asset(path,asset)
            path.write_bytes(b"abd")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                run.verify_asset(path,asset)

    def test_checkpoint_load_does_not_accept_random_missing_or_unknown_weights(self):
        run.check_loading_info({"unexpected_keys":["gpt_neox.layers.0.attention.bias",
                                                   "gpt_neox.layers.15.attention.masked_bias"]})
        for key in ("missing_keys","mismatched_keys","error_msgs"):
            with self.assertRaises(ValueError):
                run.check_loading_info({key:["injected"]})
        for wrong in ("embed_out.weight","gpt_neoxXlayersY0ZattentionAbias"):
            with self.assertRaises(ValueError):
                run.check_loading_info({"unexpected_keys":[wrong]})


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope,cls.config,cls.cases=run.verify_scope()
        cls.tmp=tempfile.TemporaryDirectory()
        cls.out=Path(cls.tmp.name)
        cls.backend=Double(cls.cases)
        journal=run.Journal(cls.out,run.DOUBLE,cls.config["budget"],run.file_hash(run.SCOPE),
                            time.monotonic()+240)
        cls.completion=run.execute(cls.cases,cls.config,cls.scope,cls.backend,journal)
        run.atomic_json(cls.out/"finished.json",dict(status="COMPLETED",origin=run.DOUBLE))
        shutil.copyfile(run.SCOPE,cls.out/"scope.json")
        run.atomic_json(cls.out/"identity.json",dict(origin=run.DOUBLE,scope_sha256=run.file_hash(run.SCOPE)))
        cls.answers=run.validate_records(cls.out,cls.scope,cls.cases,expected_origin=run.DOUBLE)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_complete_test_double_chain_counts_no_hidden_reuse_or_extra_calls(self):
        self.assertEqual(self.completion["sample_forwards"],9288)
        self.assertEqual(self.completion["padded_input_tokens"],4755456)
        self.assertEqual(self.completion["batches"],1162)
        self.assertEqual(self.backend.calls,9288)
        self.assertEqual(self.backend.loads,["step16000","step143000","step16000"])
        self.assertTrue(all(r["origin"]==run.DOUBLE for r in self.answers))
        self.assertEqual(set(self.completion["qualified"]),set(run.design.CHECKPOINTS))

    def test_known_functional_pattern_and_breakdowns_recover_exactly(self):
        result=run.summarize(self.answers,self.cases,run.DOUBLE)
        self.assertEqual(result["origin"],run.DOUBLE)
        self.assertEqual(result["decision"],"ENCODING_COMPENSATION_PATTERN")
        self.assertEqual(result["primary_I"],0.75)
        self.assertEqual(result["secondary_J"],0)
        self.assertEqual(result["within_stage_compensation"]["step16000"]["bE"],0.75)
        self.assertEqual(set(result["breakdown"]["block"]),{"0","1"})

    def test_formal_analyzer_rejects_complete_test_double_archive(self):
        with self.assertRaisesRegex(ValueError,"REAL_MODEL"):
            run.analyze(self.out)

    def test_opposite_lexical_block_trends_reject_a_pure_aggregate_story(self):
        by_case={c["case_id"]:c for c in self.cases}
        altered=[]
        for r in self.answers:
            r=dict(r);c=by_case[r["case_id"]]
            if c["phase"]=="formal" and c["kind"]=="NEG" and c["block"]==1:
                r["selected"]=c["target"]
                if r["step"]=="step143000" and c["category"]==0:
                    r["selected"]="B" if c["target"]=="A" else "A"
            altered.append(r)
        result=run.summarize(altered,self.cases,run.DOUBLE)
        self.assertEqual(result["decision"],"LEXICAL_BLOCK_INCONSISTENCY_LIMITS_PURE_PATTERN")

    def _copy(self, destination):
        for p in self.out.iterdir():
            shutil.copyfile(p,Path(destination)/p.name)

    def _rehash(self, directory, name):
        complete=run.read(Path(directory)/"completion.json")
        complete[name+"_sha256"]=run.file_hash(Path(directory)/(name+".jsonl"))
        run.atomic_json(Path(directory)/"completion.json",complete)

    def test_missing_duplicate_wrong_prompt_and_selected_label_are_rejected(self):
        variants=("missing","duplicate","wrong_prompt","wrong_selected","nonfinite_diagnostic")
        for variant in variants:
            with self.subTest(variant=variant),tempfile.TemporaryDirectory() as folder:
                self._copy(folder)
                data=list(self.answers)
                if variant=="missing":
                    data=data[:-1]
                elif variant=="duplicate":
                    data=[*data,data[0]]
                else:
                    data=[dict(r) for r in data]
                    if variant=="nonfinite_diagnostic":
                        data[-1]["option_mass"]=math.nan
                    else:
                        data[-1]["prompt_sha256" if variant=="wrong_prompt" else "selected"]="BAD"
                p=Path(folder)/"responses.jsonl"
                p.write_text("".join(json.dumps(r)+"\n" for r in data),encoding="utf-8",newline="\n")
                self._rehash(folder,"responses")
                with self.assertRaises(ValueError):
                    run.validate_records(Path(folder),self.scope,self.cases,expected_origin=run.DOUBLE)

    def test_unfinished_or_missing_dispatch_completion_cannot_be_analyzed(self):
        with tempfile.TemporaryDirectory() as folder:
            self._copy(folder)
            attempts=run.rows(Path(folder)/"attempts.jsonl")[:-1]
            (Path(folder)/"attempts.jsonl").write_text(
                "".join(json.dumps(r)+"\n" for r in attempts),encoding="utf-8",newline="\n")
            self._rehash(folder,"attempts")
            with self.assertRaises(ValueError):
                run.validate_records(Path(folder),self.scope,self.cases,expected_origin=run.DOUBLE)

    def test_either_checkpoint_failing_gate_prevents_all_formal_dispatch(self):
        for mode,count,loads in (("failed_gate",36,["step16000"]),
                                 ("failed_late_gate",72,["step16000","step143000"])):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                backend=Double(self.cases,mode)
                journal=run.Journal(folder,run.DOUBLE,self.config["budget"],"CPU_ONLY",time.monotonic()+30)
                with self.assertRaisesRegex(ValueError,"Qualification failed"):
                    run.execute(self.cases,self.config,self.scope,backend,journal)
                self.assertEqual(journal.samples,count)
                self.assertEqual(backend.loads,loads)
                self.assertFalse((Path(folder)/"completion.json").exists())
                self.assertTrue(all(r["phase"]=="qualification" for r in run.rows(Path(folder)/"attempts.jsonl") if r["status"]=="DISPATCHED"))

    def test_failed_batch_is_reserved_once_with_no_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            backend=Double(self.cases,"error")
            journal=run.Journal(folder,run.DOUBLE,self.config["budget"],"CPU_ONLY",time.monotonic()+30)
            with self.assertRaisesRegex(RuntimeError,"injected"):
                run.execute(self.cases,self.config,self.scope,backend,journal)
            self.assertEqual((backend.calls,journal.samples,journal.tokens),(8,8,4096))
            self.assertEqual(len(run.rows(Path(folder)/"attempts.jsonl")),1)
            self.assertFalse((Path(folder)/"completion.json").exists())

    def test_budget_and_origin_mismatch_stop_before_backend_call(self):
        with tempfile.TemporaryDirectory() as folder:
            journal=run.Journal(folder,run.DOUBLE,self.config["budget"],"CPU_ONLY",1,clock=lambda:2)
            backend=Double(self.cases)
            with self.assertRaises(TimeoutError):
                run.execute(self.cases,self.config,self.scope,backend,journal)
            self.assertEqual(backend.calls,0)
            journal=run.Journal(folder,run.REAL,self.config["budget"],"CPU_ONLY",time.monotonic()+30)
            with self.assertRaisesRegex(ValueError,"origin mismatch"):
                run.execute(self.cases,self.config,self.scope,backend,journal)
            self.assertEqual(backend.calls,0)

    def test_sample_budget_cannot_overrun_by_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            journal=run.Journal(folder,run.DOUBLE,self.config["budget"],"CPU_ONLY",time.monotonic()+30)
            journal.samples=9287
            with self.assertRaisesRegex(ValueError,"sample/token cap"):
                journal.reserve("step16000","formal",self.cases[:8])
            self.assertFalse((Path(folder)/"attempts.jsonl").exists())


@unittest.skipUnless(sys.platform.startswith("linux"),"Actual process supervision requires Linux")
class LinuxSupervisorTests(unittest.TestCase):
    def test_normal_cpu_child_and_conservative_budget_on_crash(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            lease=WallBudget(folder/"normal.json",5,"CPU_NORMAL_ONLY")
            supervised(_short,{"file":str(folder/"done")},lease)
            self.assertEqual((folder/"done").read_text(),"CPU_ONLY")
            crash=WallBudget(folder/"crash.json",5,"CPU_CRASH_ONLY")
            crash.reserve();crash.close()
            with self.assertRaises(BudgetExceeded):
                WallBudget(folder/"crash.json",5,"CPU_CRASH_ONLY")

    def test_timeout_kills_actual_cpu_runner(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            lease=WallBudget(folder/"wall.json",2,"CPU_TIMEOUT_ONLY")
            with self.assertRaises(BudgetExceeded):
                supervised(_hang,{"pid":str(folder/"pid")},lease)
            pid=int((folder/"pid").read_text())
            self.assertFalse(_alive(pid))

    def test_supervisor_death_kills_actual_cpu_runner_without_refunding(self):
        with tempfile.TemporaryDirectory() as folder:
            payload={k:str(Path(folder)/k) for k in ("pid","ledger")}
            process=mp.get_context("spawn").Process(target=_outer,args=(payload,))
            process.start()
            runner=None
            try:
                deadline=time.monotonic()+8
                while not Path(payload["pid"]).exists() and time.monotonic()<deadline:
                    time.sleep(.02)
                runner=int(Path(payload["pid"]).read_text())
                os.kill(process.pid,signal.SIGKILL);process.join(2)
                deadline=time.monotonic()+3
                while _alive(runner) and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertFalse(_alive(runner))
                self.assertEqual(run.read(payload["ledger"])["spent_seconds"],20)
            finally:
                if process.is_alive():process.kill();process.join(2)
                if runner and _alive(runner):os.kill(runner,signal.SIGKILL)


if __name__=="__main__":
    unittest.main(verbosity=2)
