"""CPU checks of task identification, references and pre-inference authorization."""
import importlib.util
import contextlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "scripts/feedback_evidence_probe.py"
spec = importlib.util.spec_from_file_location("feedback_probe", MODULE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class FeedbackEvidenceTests(unittest.TestCase):
    def test_prior_has_no_information_and_no_label_preference(self):
        self.assertEqual(probe.posterior([]), [0.5, 0.5, 0.5])

    def test_single_success_matches_an_independent_analytic_calculation(self):
        means=probe.posterior([(0,1)])
        self.assertAlmostEqual(means[0],107/150)
        self.assertAlmostEqual(means[1],59/150)
        self.assertAlmostEqual(means[2],59/150)

    def test_evidence_and_label_permutations_commute(self):
        history = [(0,1),(0,1),(1,0),(2,1),(2,0)]
        original = probe.posterior(history)
        for permutation in itertools.permutations(range(3)):
            swapped = probe.posterior([(permutation[a],r) for a,r in history])
            for a in range(3):
                self.assertAlmostEqual(swapped[permutation[a]], original[a])

    def test_strong_evidence_selects_the_supported_arm(self):
        history = [(a, int(a == 2)) for _ in range(6) for a in range(3)]
        means = probe.posterior(history)
        self.assertEqual(max(range(3),key=lambda a:means[a]),2)
        self.assertGreater(means[2],0.89)

    def test_counts_are_sufficient_and_order_independent(self):
        history = [(0,1),(1,0),(0,0),(2,1)]
        self.assertEqual(probe.posterior(history),probe.posterior(list(reversed(history))))
        self.assertEqual(probe.render(history,"counts"),
                         probe.render(list(reversed(history)),"counts"))
        self.assertNotEqual(probe.render(history,"history"),
                            probe.render(list(reversed(history)),"history"))

    def test_frozen_design_has_balanced_formal_labels_and_disjoint_smoke(self):
        config = probe.read(probe.CONFIG)
        public,targets = probe.materials(config)
        self.assertEqual(len(public),528)
        self.assertEqual(len({x["case_id"] for x in public}),528)
        baseline = [x for x in targets if x["split"]=="formal" and x["exposure"]==0]
        self.assertEqual(len(baseline),72)
        for arm in range(3):
            self.assertEqual(sum(x["rates"][arm]==9 for x in baseline),24)
        for row in public:
            self.assertEqual(set(row),{"case_id","world","split","exposure","form","prompt"})
        self.assertFalse({x["world"] for x in targets if x["split"]=="smoke"} &
                         {x["world"] for x in targets if x["split"]=="formal"})

    def test_empty_evidence_is_shared_and_not_repeated_per_representation(self):
        public,_=probe.materials(probe.read(probe.CONFIG))
        zeros=[x for x in public if x["split"]=="formal" and x["exposure"]==0]
        self.assertEqual(len(zeros),72)
        self.assertEqual(len({x["prompt"] for x in zeros}),1)

    def test_no_approval_rejects_before_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            false_approval=Path(folder)/"approval.json"
            false_approval.write_text(json.dumps({"approved":False}),encoding="utf-8")
            original=probe.verify_scope
            probe.verify_scope=lambda path: ({},{})
            try:
                with self.assertRaisesRegex(ValueError,"Researcher approval"):
                    probe.check_approval(false_approval,Path(folder)/"scope.json")
            finally:
                probe.verify_scope=original

    def test_packed_task_material_is_byte_reproducible(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/"a.gz",Path(folder)/"b.gz"
            cases,_=probe.materials(probe.read(probe.CONFIG))
            probe.packed_write(a,cases);probe.packed_write(b,cases)
            self.assertEqual(a.read_bytes(),b.read_bytes())
            self.assertEqual(probe.packed_read(a),cases)

    def test_scope_text_hash_survives_checkout_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/"a.py",Path(folder)/"b.py"
            a.write_bytes(b"x=1\n");b.write_bytes(b"x=1\r\n")
            self.assertEqual(probe.artifact_sha(a),probe.artifact_sha(b))
            self.assertNotEqual(probe.sha(a),probe.sha(b))

    def test_fake_model_records_cannot_enter_formal_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);scope=root/"scope.json"
            scope.write_text("{}",encoding="utf-8")
            probe.write(root/"completion.json",dict(status="COMPLETED",scope_sha256=probe.sha(scope)))
            probe.packed_write(root/"targets.jsonl.gz",[dict(case_id="fake")])
            (root/"responses.jsonl").write_text(json.dumps(dict(
                model="DPO",case_id="fake",origin="TEST_DOUBLE"))+"\n",encoding="utf-8")
            original=probe.verify_scope
            probe.verify_scope=lambda path: ({},{"models":[{"label":"DPO"}]})
            try:
                with self.assertRaisesRegex(ValueError,"synthetic or foreign"):
                    probe.analyze(scope,root)
            finally:
                probe.verify_scope=original

    def test_complete_test_double_ledger_reproduces_reference_contrast(self):
        config=probe.read(probe.CONFIG)
        public,targets=probe.materials(config)
        target={t["case_id"]:t for t in targets}
        rows,attempts=[],[];request_id=0
        for phase in ("smoke","formal"):
            for model in config["models"]:
                cache={}
                for case in [c for c in public if c["split"]==phase]:
                    key=probe.prompt_key(case);t=target[case["case_id"]]
                    if key in cache:
                        row=dict(cache[key],case_id=case["case_id"],input_tokens=0,inference_reused=True)
                    else:
                        request_id+=1
                        selected=(t["cue"] if t["cue"] else probe.LABELS[
                            max(range(3),key=lambda a:t["posterior"][a]) if model["label"]=="DPO" else 0])
                        row=dict(origin="TEST_DOUBLE",model=model["label"],case_id=case["case_id"],
                                 split=phase,selected=selected,option_logprobs=[0,-1,-2],option_mass=.5,
                                 input_tokens=1,generated_tokens=0,model_request_id=request_id,
                                 prompt_sha256=key,inference_reused=False)
                        cache[key]=row
                        attempts.extend([dict(attempt=request_id,status="DISPATCHED"),
                                         dict(attempt=request_id,status="COMPLETED")])
                    rows.append(row)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);scope=root/"scope.json";scope.write_text("{}",encoding="utf-8")
            probe.packed_write(root/"public_cases.jsonl.gz",public)
            probe.packed_write(root/"targets.jsonl.gz",targets)
            probe.write(root/"completion.json",dict(status="COMPLETED",scope_sha256=probe.sha(scope),
                        attempts=request_id,input_tokens=request_id))
            for name,data in [("responses.jsonl",rows),("attempts.jsonl",attempts)]:
                (root/name).write_text("".join(json.dumps(x)+"\n" for x in data),encoding="utf-8")
            old_verify,old_origin=probe.verify_scope,probe.REAL_ORIGIN
            probe.verify_scope=lambda path: ({"max_model_forward_requests":request_id,"max_input_tokens":999999},config)
            probe.REAL_ORIGIN="TEST_DOUBLE"
            try:
                with contextlib.redirect_stdout(io.StringIO()):probe.analyze(scope,root)
                result=probe.read(root/"analysis.json")
                self.assertEqual(result["origin"],"TEST_DOUBLE")
                delta=next(r for r in result["comparisons"] if r["model"]=="DPO" and r["contrast"]=="raw_feedback")
                self.assertAlmostEqual(delta["delta_expected_reward"],.3666666666666667)
                self.assertEqual(delta["n_items"],72)
            finally:
                probe.verify_scope,probe.REAL_ORIGIN=old_verify,old_origin

    def test_bootstrap_keeps_fixed_permutation_composition(self):
        groups={f"w{i:02d}":[float(i%6)] for i in range(72)}
        strata={f"w{i:02d}":i%6 for i in range(72)}
        result=probe.paired_interval(groups,strata,.05)
        self.assertAlmostEqual(result["delta_expected_reward"],2.5)
        self.assertEqual(result["interval"],[2.5,2.5])


if __name__=="__main__":
    unittest.main()
