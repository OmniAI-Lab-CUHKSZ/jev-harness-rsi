import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

from active_version import DEFAULT_RETURNS, DEFAULT_VERSION
from optimizer_batches import STAGES, ServiceTrials, initialize_batches, refresh, train_batches
from optimizer_batch_verify import BatchWorkflow, local_defect, sampled_rows
from optimizer_campaign import CandidateError, NativeTrials, inspect_windows, read, run_phase
from optimizer_local_checks import evaluate_checks
from optimizer_review import anchors, declared_defaults, measured_span, review_all, review_one
from optimizer_sol import phase_kind, save
from optimizer_sol_judge import SolJudge
from optimizer_tools import ARCHIVE, public_event
from run_pilot import timed_backend


def row(task, passed=False, version="start"):
    return dict(task_id=task, success=passed, seed=1, conditions=["model", {}], version=version,
                instruction="Inspect the visible record", total_tokens=10, folder="unused")


def model(cost):
    return {"event": "model", "operation": "decide", "request": {"question": "Which record?"},
            "response": {"input_tokens": cost - 2, "output_tokens": 1, "readout_tokens": 1}}


def effect(name):
    return {"event": "native_effect", "tool": "app__update", "effect": {"record": name}}


def span_events(cost, late_cost, endpoint="first"):
    return list(enumerate([model(cost), effect(endpoint), model(late_cost), effect("last"),
                           {"event": "summary", "success": True}], 1))


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "campaign"

    def initialize(self, *, pooled_repairs=False):
        catalog = Path(self.tmp.name) / "catalog.json"
        save(catalog, {"programs": {}, "skills": {}})
        initialize_batches(self.root, catalog, catalog, 123, pooled_repairs=pooled_repairs)
        return read(self.root / "plan.json")

    def test_expanded_public_call_keeps_full_return_and_omits_session_setup(self):
        data = {"records": list(range(200))}
        call = dict(event="api", app="catalog", api="show_records", arguments={}, response={"value": data})
        self.assertEqual(public_event(call)["result"], data)
        self.assertIsNone(public_event({**call, "node": "session"}))

    def test_local_cost_alignment_handles_only_declared_defaults_for_writes(self):
        defaults = declared_defaults([{"function": {"name": "app__complete", "parameters": {"properties": {
            "status": {"default": "success"}, "answer": {"default": None}}}}}])
        def ending(args):
            return [(1, model(6)), (2, {"event": "native_effect", "tool": "app__complete", "effect": args})]
        parent = anchors(ending({"status": "success"}), defaults)
        self.assertTrue(measured_span(ending({}), parent[0], parent[2], defaults)["matched"])
        for args in ({"status": "fail"}, {"answer": "42"}):
            self.assertFalse(measured_span(ending(args), parent[0], parent[2], defaults)["matched"])

    def test_pure_feedback_loop_obeys_existing_deadline_and_can_still_record_failure(self):
        class Loop:
            def execute_task(self, library):
                while True:
                    self.trace.add("native_feedback", reason="bad return type")

        executor = timed_backend(Loop)()
        executor.trace = Mock()
        add = executor.trace.add
        executor.check_time = Mock(side_effect=[None, TimeoutError("task limit")])
        with self.assertRaises(TimeoutError):
            executor.execute_task({})
        add.assert_called_once_with("native_feedback", reason="bad return type")
        executor.trace.add("execution_error")
        add.assert_called_with("execution_error")

    def test_resume_returns_saved_candidate_error_to_sol_without_rerunning(self):
        self.initialize()
        out = self.root / "timed_out"
        save(out / "semantic/candidate_error.json", {"error": "deadline in a component"})
        with patch("optimizer_campaign.subprocess.run") as launch, self.assertRaisesRegex(CandidateError, "deadline"):
            NativeTrials(self.root, self.root, "test", "0").run("start", ["task"], 1, out)
        launch.assert_not_called()

    def test_prefix_probe_runs_without_a_model_endpoint(self):
        services = self.root / "services"
        services.mkdir(parents=True)
        runner = ServiceTrials(self.root, ARCHIVE, services)
        finished = Mock(returncode=0, stdout='{"candidate_bindings": []}')
        with patch("optimizer_campaign.subprocess.run", return_value=finished) as launch:
            result = runner.probe("start", row("task"), {"before": 7})
        self.assertEqual(json.loads(result), {"candidate_bindings": []})
        launch.assert_called_once()

    def test_replay_uses_original_public_http_status_for_error_recovery(self):
        from optimizer_impact import impact_case
        from optimizer_retention import version_stream

        pilot = Path(__file__).resolve().parents[1] / "outputs/appworld_batch30_pilot/campaign"
        reference = pilot / "rounds/b01/initial/rows.json"
        public = ARCHIVE / "offline/public_functions.json"
        if not reference.is_file() or not public.is_file():
            self.skipTest("requires the recorded AppWorld pilot")
        rows = read(reference)
        with version_stream(pilot / "versions/start", ARCHIVE, pilot / "public_returns.json") as stream:
            for task in ("60d0b5b_1", "634f342_1"):
                with self.subTest(task=task):
                    result = impact_case(stream, rows[task], read(public))
                    self.assertTrue(result["reuse"], result)

    def test_plan_has_six_disjoint_batches_and_held_out_scenarios(self):
        plan = self.initialize()
        self.assertEqual([len(b) for b in plan["batches"]], [30] * 6)
        tasks = sum(plan["batches"], [])
        self.assertEqual(len(set(tasks)), 180)
        scenes = {t.rsplit("_", 1)[0] for t in tasks}
        for held_out in plan["evaluation"].values():
            self.assertTrue(scenes.isdisjoint(t.rsplit("_", 1)[0] for t in held_out))
        self.assertEqual(plan["limits"], {s: {"turns": 25} for s in STAGES})

    def test_default_cli_uses_the_bundled_starting_harness(self):
        from optimizer_campaign import main
        from optimizer_sol import FILES

        with patch("sys.argv", ["optimizer_campaign", "init", "--out", str(self.root)]):
            main()
        plan = read(self.root / "plan.json")
        self.assertEqual(Path(plan["start_source"]), DEFAULT_VERSION)
        self.assertNotIn("repair_turns", plan)
        self.assertEqual(plan["repair_categories_per_stage"], 3)
        self.assertEqual(plan["efficiency_categories_per_stage"], 3)
        start = self.root / "versions/start"
        for name in FILES:
            self.assertEqual((start / name).read_bytes(), (DEFAULT_VERSION / name).read_bytes())
        self.assertEqual(read(start / "catalog.json"), read(DEFAULT_VERSION / "catalog.json"))
        self.assertEqual(read(self.root / "public_returns.json"), read(DEFAULT_RETURNS))
        self.assertFalse((self.root / "prior_successes.json").exists())

    def workflow(self, entries, phase="repair_1", **kwargs):
        current = {task: row(task, phase_kind(phase) == "efficiency") for task in entries}
        reviews = {task: {"findings": [dict(id=f"{task}/{n}", cause=c, expected="visible effect",
                    start=1, end=1, after=0, through=2) for n, c in enumerate(causes, 1)]}
                   for task, causes in entries.items()}
        runner = Mock(spec=["archive", "retain"])
        runner.archive = Path(self.tmp.name) / "archive"
        save(runner.archive / "offline/public_functions.json", [])
        return BatchWorkflow(self.root, phase, "start", current, reviews, runner, **kwargs)

    def test_local_judge_receives_separate_public_answer_and_state_results(self):
        old, draft = row("A"), row("A", version="draft")
        for name, case, failures in (("old", old, ["assert answers match.", "state"]),
                                     ("draft", draft, ["state"])):
            folder = Path(self.tmp.name) / name
            case["folder"] = str(folder)
            save(folder / "result.json", {"success": False, "failures": [
                {"requirement": f, "trace": "private evaluation detail"} for f in failures]})
        judge = Mock()
        judge.judge.return_value = {"index": 2}
        finding = dict(id="A/1", start=1, end=1, cause="submitted a write receipt", expected="no text")
        timeline = [[1, "api", {"tool": "supervisor__complete_task", "args": {}}]]
        verdict = local_defect(finding, draft, timeline, timeline, judge, self.root / "judgment", parent_row=old)
        state = verdict["evidence"]
        self.assertEqual(state["parent_official_checks"]["answer_failures"], 1)
        self.assertEqual(state["candidate_official_checks"]["answer_failures"], 0)
        self.assertEqual(state["candidate_official_checks"]["other_failures"], 1)
        self.assertNotIn("private evaluation detail", json.dumps(state))

    def test_local_judge_gets_input_and_ordered_output_from_executed_program(self):
        from optimizer_review import trajectory

        entries = [{"id": n, "score": 10 - n, "unrelated": "long " * 200} for n in range(6)]
        source = {"event": "native_observation", "ref": "r1", "source": "music__read", "value": entries,
                  "count": len(entries), "complete": True}
        output = {**source, "ref": "r2", "source": "program:rank", "sources": {"r1": {"input": True}}}
        program = {"event": "program_run", "program": "rank", "arguments": {"ref": "r1", "field": "score"},
                   "output": "r2", "goal": 0}
        finding = dict(id="A/1", start=1, end=1, cause="wrong rank", expected="all scores in descending order")
        judge = Mock()
        judge.judge.return_value = {"index": 0}
        for name, rows in (("right", entries), ("wrong", [*entries[:4], entries[-1], entries[-2]])):
            with self.subTest(name=name):
                events = [(1, source), (12, {**output, "value": rows}), (13, program)]
                verdict = local_defect(finding, row("A"), [], trajectory(events), judge, self.root / name, events=events)
                fact = verdict["evidence"]["candidate_windows"]["13"]
                self.assertEqual(fact["inputs"][0]["line"], 1)
                self.assertEqual([r["score"] for r in fact["output"]["observed_rows_in_order"]],
                                 [r["score"] for r in rows])
                self.assertEqual(fact["output"]["omitted_rows"], 0)
                self.assertEqual(fact["output"]["measured_numeric_order"]["score"]["nonincreasing"], name == "right")

    def test_independent_sol_can_read_a_receipt_before_judging(self):
        receipt = {"event": "native_observation", "source": "example__read", "ref": "r1",
                   "value": [{"id": [42, 7, 42], "score": 9}], "complete": True}
        provider = Mock()
        provider.generate.side_effect = [(json.dumps({"action": "inspect", "reads": [
            {"side": "candidate", "ref": "r1", "fields": ["score", "id"]}]}), 10, 2),
            (json.dumps({"action": "decide", "index": 2, "reason": "r1 records score 9",
                         "witness_ref": "r1", "witness_line": 5}), 13, 3)]
        finding = dict(id="A/1", start=1, end=1, cause="wrong score", expected="observe the score")
        lane = Mock()
        verdict = local_defect(finding, row("A"), [], [], lane, self.root / "sol_test", events=[(4, receipt)],
                               semantic_judge=SolJudge(provider))
        lane.judge.assert_not_called()
        self.assertEqual(verdict["verdict"], "resolved")
        self.assertEqual(verdict["witness_line"], 4)
        self.assertEqual(verdict["evidence"]["candidate_windows"]["4"]["ref"], "r1")
        payload = provider.parameters.call_args.args[1]
        observed = payload["supplement"][0]["evidence"]
        self.assertEqual(observed["rows"], [{"score": 9, "id": [42, 7, 42]}])
        self.assertEqual(observed["total_rows"], 1)
        self.assertEqual(observed["scalar_list_counts"]["id"], {"entries": 3, "distinct_entries": 2})
        self.assertIsNone(payload["read_interface"])
        self.assertEqual((verdict["judge"]["calls"], verdict["judge"]["input_tokens"]), (2, 23))

    def test_replayed_transition_has_an_anchored_mechanical_verdict_and_direct_evidence(self):
        from optimizer_evidence import ExecutionEvidence
        from optimizer_impact import observe_divergence

        w = self.workflow({"A": ["rejected decision request"]})
        finding = w.findings["A/1"]
        request = {"question": "Which route?", "options": ["Fallback"]}
        response = {"error": "request rejected for a single option"}
        original = [(1, {"event": "model", "operation": "decide", "request": request, "response": response})]
        future = iter([("handoff", {"reason": "fallback"}, None), ("generate", {"prompt": "unused"}, None)])
        choice = ("jev_choice", {"stage": "route", "option_count": 1, "selected": "gap"}, None)
        replay = observe_divergence(1, "decide", request, response, choice, lambda _: next(future))
        check = {"transition": {
            "parent_at": 1, "before": {"event": "decide", "option_count": 1, "failed": True},
            "after": [{"event": "jev_choice", "stage": "route", "selected": "gap"}, {"event": "handoff"}],
            "next": {"event": "generate"},
        }}
        ready = w.prepare_check(finding, [check], ExecutionEvidence(original), {})
        lane = Mock()
        impact = {"reuse": False, "first_parent_difference": {"replay": replay}}
        verdict = w.verify_defect(finding, {"public_checks": {"A/1": ready}}, lane, row("A"), row("A"),
                                  original, [], {}, self.root, impact)
        self.assertEqual((verdict["verdict"], verdict["verification"]), ("resolved", "program"))
        self.assertIs(verdict["parent_checks"][0]["passed"], False)
        self.assertEqual(verdict["same_prefix_replay"]["next_checkpoint"], {"event": "generate"})
        lane.semantic_judge.judge.assert_not_called()
        previous = {"finding_verdicts": {"A/1": verdict}}
        feedback = w.feedback_for_sol(previous, (1, previous))
        self.assertEqual(feedback["finding_verdicts"]["A/1"]["same_prefix_replay"], replay)
        stopped = {**replay, "next_checkpoint": {"event": "end"}}
        result = evaluate_checks(ready["checks"], None, {}, {}, replay=stopped)
        self.assertIsNone(result[0]["passed"])

    def test_sol_can_cite_executed_replay_steps_only_at_the_cited_site(self):
        from optimizer_evidence import ExecutionEvidence

        finding = dict(id="A/1", start=4, end=4, cause="wrong route", expected="take fallback")
        old = ExecutionEvidence([(4, {"event": "model", "operation": "decide",
                                       "request": {"options": ["Fallback"]}, "response": {"error": "Rejected"}})])
        for line, step, expected in ((4, 1, "resolved"), (3, 1, "unresolved"), (4, 2, "unresolved")):
            with self.subTest(line=line, step=step):
                provider = Mock()
                provider.generate.return_value = (json.dumps({"action": "decide", "index": 2,
                    "reason": "candidate entered fallback", "witness_replay_step": step}), 10, 2)
                replay = {"parent_line": line, "parent": {"event": "decide"},
                          "candidate_steps": [{"event": "handoff"}], "next_checkpoint": {"event": "call"}}
                verdict = local_defect(finding, row("A"), [], [], None, self.root / f"{line}-{step}",
                                       parent_evidence=old, semantic_judge=SolJudge(provider), replay=replay)
                self.assertEqual(verdict["verdict"], expected)
                self.assertEqual(verdict["evidence"]["same_prefix_replay"]["parent_line"], line)

    def test_replayed_binding_proves_registration_without_an_api_result(self):
        from optimizer_evidence import ExecutionEvidence

        workflow = self.workflow({"A": ["arguments outside the binding envelope"]})
        finding = workflow.findings["A/1"]
        rejected = {"event": "native_feedback", "reason": "Unexpected action fields: id"}
        binding = {"event": "native_generated_binding", "tool": "app__read"}
        declared = {"transition": {"parent_at": 1, "before": rejected, "after": [binding]}}
        ready = workflow.prepare_check(finding, [declared], ExecutionEvidence([(1, rejected)]), {})
        replay = {"parent_line": 1, "parent": rejected, "candidate_steps": [binding],
                  "next_checkpoint": {"event": "call", "tool": "app__read"}}
        self.assertTrue(evaluate_checks(ready["checks"], None, {}, {}, replay=replay)[0]["passed"])
        pending = {**replay, "candidate_steps": []}
        self.assertIsNone(evaluate_checks(ready["checks"], None, {}, {}, replay=pending)[0]["passed"])

    @patch("optimizer_batch_verify.trace_events")
    def test_reviewed_projection_uses_the_executed_producer_and_counts_list_entries(self, traces):
        workflow = self.workflow({"A": ["merged only part of the inputs"]})
        finding = workflow.findings["A/1"]
        first = {"event": "native_observation", "ref": "r1", "source": "app__list",
                 "complete": True, "value": [{"id": 1}, {"id": 2}]}
        second = {**first, "ref": "r2", "source": "app__list_other", "value": [{"ids": [2, 3]}]}
        partial = {**first, "ref": "r3", "source": "program:project_unique", "value": [{"id": [2, 3]}]}
        prior = list(enumerate([first, second, partial, {"event": "handoff", "tool": None},
                                {"event": "model", "operation": "generate", "request": {},
                                 "response": {"text": '{"calculate":{"op":"join","source":"r1"}}'}},
                                {"event": "native_feedback", "reason": "Calculation was rejected"}], 1))
        traces.return_value = prior
        expected = [{"source": "app__list", "keys": ["id"]}, {"source": "app__list_other", "keys": ["ids"]}]
        coverage = {"expected": expected, "actual": [{"source": "program:project_unique", "keys": ["id"],
                                                      "occurrence": 2}], "parent_at": 6, "relation": "unique_equal"}
        finding.update(start=6, end=6, checks=[{"coverage": coverage}])
        planned = {**coverage, "actual": [{"source": "program:new_projection", "keys": ["id"]}]}
        selection = {"categories": [{"name": "projection", "members": ["A/1"]}], "selected": "projection",
                     "reason": "wrong projection", "reuse": "project exact keys",
                     "checks": {"A/1": [{"coverage": planned}]}}
        focus = workflow.select(selection)
        lane = Mock()
        for ids, status, counts in (([1, 2, 3], "resolved", (0, 0, 0)),
                                    ([1, 2, 4], "still_present", (1, 1, 0)),
                                    ([1, 2, 3, 3], "still_present", (0, 0, 1))):
            with self.subTest(ids=ids):
                result = {**partial, "ref": "r4", "value": [{"id": ids}]}
                revised = [*prior[:3], (7, result)]
                proof = workflow.verify_defect(finding, focus, lane, row("A"), row("A"), prior, revised,
                                               {}, self.root, {"reuse": False})
                self.assertEqual((proof["verdict"], proof["verification"]), (status, "program"))
                check = proof["observed_checks"][0]
                self.assertEqual(check["outputs"][0]["ref"], "r4")
                self.assertEqual(tuple(check[key] for key in ("missing_keys", "extra_keys", "duplicate_keys")), counts)
        lane.semantic_judge.judge.assert_not_called()
        changed = {**selection, "checks": {"A/1": [{"coverage": {**planned, "relation": "ordered_equal"}}]}}
        self.assertNotIn("alternative", workflow.select(changed)["public_checks"]["A/1"])
        first_attempt = {**planned, "actual": [{**planned["actual"][0], "occurrence": 1}]}
        selected_attempt = {**selection, "checks": {"A/1": [{"coverage": first_attempt}]}}
        self.assertNotIn("alternative", workflow.select(selected_attempt)["public_checks"]["A/1"])

    @patch("optimizer_batch_verify.trace_events")
    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    def test_cited_submission_check_accepts_local_fix_with_independent_state_failure(self, sample, _, traces):
        workflow = self.workflow({"A": ["submitted the write receipt as the answer"]})
        parent = workflow.current["A"]
        revised = row("A", version="draft")
        workflow.runner.semantic_judge = Mock()
        events = {}
        for case, answer in ((parent, "Note updated"), (revised, None)):
            folder = self.root / case["version"]
            case["folder"] = str(folder)
            failures = [{"requirement": "state update"}]
            if answer is not None:
                failures.append({"requirement": "assert answers match."})
            save(folder / "result.json", {"success": False, "failures": failures})
            events[case["version"]] = [(1, {"event": "api", "app": "supervisor", "api": "complete_task",
                                            "arguments": {"answer": answer}, "response": {"done": True}})]
        traces.side_effect = lambda case: events[case["version"]]
        sample.return_value = ({"A": revised}, {"A": {"reuse": True, "reference": "previous_draft"}})
        focus = workflow.select({"categories": [{"name": "submission", "members": ["A/1"]}],
                                 "selected": "submission", "reason": "wrong answer", "reuse": "finish",
                                 "checks": {"A/1": [{"tool": "supervisor__complete_task", "args": {"answer": None}}]}})
        self.assertIn("A/1", focus["public_checks"])
        ok, _, _, feedback = workflow.verify("draft", focus, {}, self.root)
        self.assertTrue(ok)
        self.assertEqual(feedback["target_passed"], [])
        self.assertEqual(feedback["finding_verdicts"]["A/1"]["verification"], "program")
        workflow.runner.semantic_judge.judge.assert_not_called()
        feedback["target_results"] = {"A@1": {"parent": {"success": False, "trace": "upstream"},
                                              "draft": {"success": False, "trace": "unrelated"}}}
        self.assertNotIn("upstream", json.dumps(workflow.feedback_for_sol(feedback)))
        with patch("optimizer_batch_verify.evaluate_checks", wraps=evaluate_checks) as check:
            ok, _, _, feedback = workflow.verify("draft2", focus, {}, self.root)
            self.assertTrue(ok)
            self.assertTrue(feedback["finding_verdicts"]["A/1"]["judgment_reused"])
            check.assert_not_called()
            # A revised predicate must be evaluated even when the candidate trace matches in full.
            focus["public_checks"]["A/1"]["checks"][0]["args"]["answer"] = "a different answer"
            ok, _, _, feedback = workflow.verify("draft3", focus, {}, self.root)
            self.assertFalse(ok)
            self.assertEqual(feedback["finding_verdicts"]["A/1"]["verdict"], "still_present")
            check.assert_called_once()

    @patch("optimizer_batch_verify.trace_events")
    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    def test_coverage_proof_still_requires_old_task_retention(self, sample, _, traces):
        w = self.workflow({"A": ["path projection failed"]})
        save(self.root / "versions/start/catalog.json", {"programs": {"project_unique": {}}})
        w.findings["A/1"].update(start=2, end=2)
        observed = {"event": "native_observation", "ref": "r1", "source": "files__list", "value": ["a"],
                    "count": 1, "complete": True}
        prior = [(1, observed), (2, {"event": "native_feedback", "reason": "Unknown observation field"})]
        revised = [(1, observed), (2, {**observed, "ref": "r2", "source": "program:project_unique",
                                     "value": [{"value": "a"}]})]
        traces.side_effect = lambda row: prior if row["version"] == "start" else revised
        check = {"coverage": {"expected": [{"source": "files__list", "keys": [""]}],
                              "actual": [{"source": "project_unique", "keys": ["value"]}], "parent_at": 2}}
        focus = w.select({"categories": [{"name": "projection", "members": ["A/1"]}], "selected": "projection",
                          "reason": "missing paths", "reuse": "list to rows", "checks": {"A/1": [check]}})
        self.assertIn("A/1", focus["public_checks"])
        self.assertEqual(focus["public_checks"]["A/1"]["checks"][0]["coverage"]["actual"][0]["source"],
                         "program:project_unique")
        self.assertEqual(check["coverage"]["actual"][0]["source"], "project_unique")
        sample.return_value = ({"A": row("A", version="draft")}, {"A": {"reuse": False}})
        old = row("older", True)
        w.runner.retain.return_value = {"older": {**old, "status": "regression"}}
        accepted, _, _, verdict = w.verify("draft", focus, {"older@1": old}, self.root)
        self.assertEqual(verdict["finding_verdicts"]["A/1"]["verdict"], "resolved")
        self.assertEqual(verdict["target_passed"], [])
        self.assertEqual(verdict["lost"], ["older@1"])
        self.assertFalse(accepted)

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    def test_sol_can_judge_two_findings_from_one_task_concurrently(self, sample, _, __):
        w = self.workflow({"A": ["binding", "coverage"]})
        w.runner.semantic_judge = Mock()
        w.runner.dispatch = Mock(side_effect=AssertionError("Sol judgments must not use Jev slots"))
        sample.return_value = ({"A": row("A", version="draft")}, {"A": {"reuse": False}})
        focus = {"members": ["A/1", "A/2"], "targets": ["A"], "public_checks": {}}
        ready = Barrier(2)

        def judge(*_):
            ready.wait(timeout=5)
            return {"verdict": "resolved"}

        with patch.object(w, "verify_defect", side_effect=judge):
            ok, _, _, feedback = w.verify("draft", focus, {}, self.root)
        self.assertTrue(ok)
        self.assertEqual(list(feedback["finding_verdicts"]), ["A/1", "A/2"])
        w.runner.dispatch.assert_not_called()

    @patch("optimizer_batch_verify.trace_events")
    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    def test_source_correction_reuses_the_tested_draft_and_still_checks_old_work(self, sample, _, traces):
        self.initialize()
        w = self.workflow({"A": ["path projection failed", "missing coverage of listed paths"]})
        for finding in w.findings.values():
            finding.update(start=2, end=2)
        observed = {"event": "native_observation", "ref": "r1", "source": "files__list", "value": ["a"],
                    "count": 1, "complete": True}
        prior = [(1, observed), (2, {"event": "native_feedback", "reason": "Unknown observation field"})]
        revised = [(1, observed), (2, {**observed, "ref": "r2", "source": "program:project_unique",
                                     "value": [{"value": "a"}]})]
        traces.side_effect = lambda case: prior if case["version"] == "start" else revised
        w.runner.semantic_judge = Mock()
        w.runner.semantic_judge.judge.return_value = {"index": 1, "reason": "Need the projection receipt source"}
        sample.return_value = ({"A": row("A", version="draft")}, {"A": {"reuse": False}})
        old = row("older", True)
        w.runner.retain.return_value = {"older": {**old, "status": "regression"}}
        check = {"coverage": {"expected": [{"source": "files__list", "keys": [""]}],
                              "actual": [{"source": "projection_receipt", "keys": ["value"]}], "parent_at": 2}}
        bound = {"coverage": {**check["coverage"], "actual": [{"source": "program:project_unique", "keys": ["value"]}]}}
        replies = [
            {"action": "select", "categories": [{"name": "projection", "members": ["A/1", "A/2"]}],
             "selected": "projection", "reason": "missing paths", "reuse": "list to rows",
             "checks": {"A/1": [check], "A/2": [bound]}},
            {"action": "draft", "components": ["programs"], "edits": [
                {"resource": "programs.py", "old": "def identity(value):", "new": "# draft\ndef identity(value):"}]},
            {"action": "verify", "receipt_sources": {"A/1": {"projection_receipt": "program:project_unique"}}},
        ]
        provider = Mock()
        provider.generate.side_effect = [(json.dumps(reply), 5, 2) for reply in replies]
        with patch("optimizer_batch_verify.evaluate_checks", wraps=evaluate_checks) as evaluate:
            decision = run_phase(self.root, "b01", w.phase, w.parent, w.current, w.current, {},
                                 {"older@1": old}, w.runner, provider, {"turns": 3}, workflow=w)
        directory = self.root / "rounds/b01/repair_1/draft_1"
        first = read(directory / "verification.json")
        self.assertEqual(first["unresolved_findings"], ["A/1"])
        rechecked = read(directory / "recheck_03/verification.json")
        self.assertEqual(rechecked["finding_verdicts"]["A/1"]["verification"], "program")
        self.assertEqual(rechecked["finding_verdicts"]["A/2"], first["finding_verdicts"]["A/2"])
        self.assertEqual(rechecked["unresolved_findings"], [])
        self.assertEqual(rechecked["lost"], ["older@1"])
        self.assertEqual(decision["outcome"], "unchanged")
        self.assertEqual(decision["sol_usage"]["drafts"], 1)
        self.assertEqual(decision["sol_usage"]["calls"], 3)
        self.assertEqual(decision["draft_history"][-1]["verification_file"], "draft_1/recheck_03/verification.json")
        self.assertEqual(evaluate.call_count, 4)
        sample.assert_called_once()
        w.runner.semantic_judge.judge.assert_called_once()
        w.runner.retain.assert_called_once()

    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_same_failed_recheck_defers_before_spending_the_rest_of_the_stage(self, _trace, sample, _feedback):
        self.initialize()
        workflow = self.workflow({"A": ["unobserved tool follow-up"]})
        workflow.runner.semantic_judge = Mock()
        workflow.runner.semantic_judge.judge.return_value = {"index": 1, "reason": "No public receipt"}
        sample.return_value = ({"A": row("A", version="draft")}, {"A": {"reuse": False}})
        bad = {"action": "verify", "receipt_sources": {"A/1": {"program:planned": "program:other"}}}
        replies = [
            {"action": "select", "categories": [{"name": "follow-up", "members": ["A/1"]}],
             "selected": "follow-up", "reason": "read remains unobserved", "reuse": "read receipt"},
            {"action": "draft", "components": ["programs"], "edits": [
                {"resource": "programs.py", "old": "def identity(value):", "new": "# draft\ndef identity(value):"}]},
            bad, bad,
        ]
        provider = Mock()
        provider.generate.side_effect = [(json.dumps(reply), 5, 2) for reply in replies]
        decision = run_phase(self.root, "b01", workflow.phase, workflow.parent, workflow.current, workflow.current,
                             {}, {}, workflow.runner, provider, {"turns": 25}, workflow=workflow)
        self.assertEqual(decision["reason"], "same draft and verification request already tried")
        self.assertEqual(decision["sol_usage"]["calls"], 4)
        sample.assert_called_once()
        self.assertTrue((self.root / "rounds/b01/repair_1/repeated_check_04.json").is_file())

    def test_old_task_sol_judgments_run_after_replay_in_an_independent_pool(self):
        runner = ServiceTrials(self.root, ARCHIVE, self.root / "services", semantic_judge=Mock())
        rows = {task: row(task, True) for task in ("A", "B")}
        lane = Mock()
        lane.replay_retention.side_effect = lambda _p, _v, items, _out: {
            task: {**reference, "pending_judgment": True} for task, reference in items.items()}
        ready = Barrier(2)

        def judge(record, _judge, _out):
            self.assertEqual(lane.replay_retention.call_count, 2)
            ready.wait(timeout=5)
            return {"task_id": record["task_id"], "status": "valid_alternative"}

        directory = self.root / "retention"
        with (patch.object(runner, "dispatch", side_effect=lambda tasks, call: {t: call(lane, t) for t in tasks}),
              patch("optimizer_sol_judge.finish_retention_judgment", side_effect=judge)):
            outcomes = runner.retain("start", "draft", rows, directory)
        self.assertEqual(list(outcomes), ["A", "B"])
        for task, verdict in outcomes.items():
            self.assertEqual(read(directory / task / task / "local.json"), verdict)

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_multi_cause_membership_is_complete_and_tasks_are_selected_automatically(self, _):
        w = self.workflow({"A": ["binding", "paging"], "B": ["binding"]})
        groups = [dict(name="binding", members=["B/1", "A/1"]), dict(name="paging", members=["A/2"])]
        msg = dict(categories=groups, selected="binding", reason="repeated binding", reuse="runtime field")
        self.assertEqual(w.select(msg)["targets"], ["A", "B"])
        for bad in (["A/1"], ["A/1", "A/1", "B/1"], ["A/1", "C/1"]):
            with self.assertRaises(ValueError):
                w.select({**msg, "categories": [dict(name="binding", members=bad), groups[1]]})

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_efficiency_groups_both_kinds_and_selects_one_opportunity(self, _):
        w = self.workflow({"notes": ["paid completion", "bind title"], "files": ["bind path"],
                           "mail": ["paid completion"]}, phase="efficiency")
        for key in ("notes/2", "files/1"):
            w.findings[key]["kind"] = "consolidation"
        groups = [dict(name="receipt completion", kind="saving", members=["notes/1", "mail/1"]),
                  dict(name="record binding", kind="consolidation", members=["notes/2", "files/1"])]
        select = {"categories": groups, "reason": "shared reusable behavior", "reuse": "bind fields from records"}
        for group in groups:
            focus = w.select({**select, "selected": group["name"]})
            self.assertEqual(focus["kind"], group["kind"])
            self.assertEqual(focus["members"], group["members"])
            self.assertEqual(focus["targets"], sorted(k.split("/")[0] for k in group["members"]))
        mixed = {**select, "categories": [dict(name="old mixed", members=list(w.findings))], "selected": "old mixed"}
        with self.assertRaisesRegex(ValueError, "separately"):
            w.select(mixed)
        archived = {"categories": mixed["categories"], "focus": mixed["selected"], "evidence": mixed["reason"],
                    "reuse": mixed["reuse"]}
        self.assertEqual(w.select(mixed, recorded=archived)["members"], list(w.findings))
        wrong = [{**group, "kind": "saving"} for group in groups]
        with self.assertRaisesRegex(ValueError, "consolidation findings"):
            w.select({**select, "categories": wrong, "selected": "record binding"})

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_grouping_allows_six_categories_per_kind(self, _):
        for phase, size in (("repair_1", 6), ("efficiency", 12)):
            with self.subTest(phase=phase):
                w = self.workflow({"A": [f"mechanism {i}" for i in range(size)]}, phase=phase)
                groups = [{"name": f"category {i}", "members": [key]} for i, key in enumerate(w.findings, 1)]
                if phase == "efficiency":
                    for group in groups[6:]:
                        w.findings[group["members"][0]]["kind"] = "consolidation"
                select = {"categories": groups, "selected": "category 1", "reason": "separate mechanisms",
                          "reuse": "accept fields at runtime"}
                self.assertEqual(len(w.select(select)["categories"]), size)
                if phase == "repair_1":
                    w.findings["A/7"] = dict(w.findings["A/6"], id="A/7")
                    groups.append({"name": "category 7", "members": ["A/7"]})
                else:
                    w.findings["A/7"]["kind"] = "saving"
                with self.assertRaisesRegex(ValueError, "6 categories"):
                    w.select(select)

    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.trace_events", return_value=[])
    @patch("optimizer_batch_verify.sampled_rows")
    @patch("optimizer_batch_verify.local_defect")
    def test_different_later_failure_is_allowed_but_unchanged_class_member_blocks(self, judge, sample, *_):
        w = self.workflow({"A": ["binding"], "B": ["binding"]})
        focus = dict(targets=["A", "B"], members=["A/1", "B/1"])
        candidates = {t: row(t, False, "draft") for t in w.current}
        impact = {t: {"reuse": False} for t in w.current}
        sample.return_value = candidates, impact
        judge.return_value = dict(verdict="resolved", witness_line=5, judge={}, evidence={"candidate_windows": {5: "bound"}})
        ok, _, _, first = w.verify("draft", focus, {}, self.root)
        self.assertTrue(ok)
        self.assertEqual(first["target_passed"], [])
        impact["B"]["reuse"] = True
        ok, _, _, second = w.verify("draft2", focus, {}, self.root)
        self.assertFalse(ok)
        self.assertEqual(second["unresolved_findings"], ["B/1"])
        judge_count = judge.call_count
        for item in impact.values():
            item.update(reuse=True, reference="previous_draft")
        ok, _, _, third = w.verify("draft3", focus, {}, self.root)
        self.assertTrue(ok)
        self.assertEqual(judge.call_count, judge_count)
        self.assertTrue(third["finding_verdicts"]["B/1"]["judgment_reused"])

    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.trace_events")
    @patch("optimizer_batch_verify.sampled_rows")
    def test_cost_uses_the_chosen_interval_and_requires_its_endpoint(self, sample, traces, _):
        w = self.workflow({"A": ["binding"]}, phase="efficiency")
        focus = dict(targets=["A"], members=["A/1"])
        sample.return_value = {"A": row("A", True, "draft")}, {"A": {"reuse": False}}
        for revised, expected in [(span_events(9, 50), True), (span_events(10, 3), False),
                                  (span_events(3, 3, "other"), False)]:
            traces.side_effect = [span_events(10, 20), revised]
            ok, _, _, feedback = w.verify("draft", focus, {}, self.root)
            self.assertEqual(ok, expected)
            self.assertEqual(feedback["finding_verdicts"]["A/1"]["parent"]["tokens"], 10)

    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    def test_consolidation_at_equal_cost_protects_current_and_historical_successes(self, sample, _):
        task = "07b42fd_1"
        phase = "efficiency_category_2"
        w = self.workflow({task: [], "other_current": []}, phase=phase)
        current = w.current[task]
        folder = self.root / "traces" / task
        current["folder"] = str(folder)
        folder.mkdir(parents=True)
        events = [{"event": "task", "task_id": task, "instruction": current["instruction"], "datetime": "2026-01-01"},
                  effect("first"), {"event": "summary", "success": True}]
        (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
        provider = Mock()
        finding = dict(kind="consolidation", start=2, end=2, after=0, through=2, cause="specialized binding",
                       expected="same effect", reuse="absorb the specialized binding in the shared program")
        provider.generate.return_value = (json.dumps({"action": "review", "findings": [finding]}), 8, 8)
        reviewed = review_one(self.root, "b01", phase, current, provider, {})
        f = reviewed["findings"][0]
        w.findings[f["id"]] = {**f, "task": task}
        focus = {"targets": [task], "members": [f["id"]]}
        old = row("older", True)
        w.runner.retain.return_value = {"older": {**old, "status": "valid_alternative"}}
        for current_pass, previous_pass in ((True, True), (False, True), (True, False)):
            w.runner.retain.reset_mock()
            w.runner.retain.return_value["older"]["status"] = "valid_alternative" if previous_pass else "regression"
            sample.return_value = ({**w.current, "other_current": row("other_current", current_pass, "draft")},
                                   {task: {"reuse": True}, "other_current": {"reuse": False}})
            ok, _, _, feedback = w.verify("draft", focus, {"older@1": old}, self.root)
            self.assertEqual(ok, current_pass and previous_pass)
            self.assertEqual(set(sample.call_args.args[4]), {task, "other_current"})
            verdict = feedback["finding_verdicts"][f["id"]]
            self.assertEqual((verdict["verdict"], verdict["parent"]["tokens"], verdict["candidate"]["tokens"]),
                             ("preserved", 0, 0))
            self.assertEqual(w.runner.retain.call_count, int(current_pass))
            self.assertEqual(feedback["lost"], [] if ok else ["older@1" if current_pass else "other_current@1"])

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_efficiency_followup_uses_remaining_turns_and_can_select_the_same_kind(self, _):
        self.initialize()
        workflow = self.workflow({"A": ["slow binding"]}, phase="efficiency_category_2",
                                 stage_budget={"stage": "efficiency", "category_number": 2, "max_categories": 2,
                                               "turns_remaining": 2,
                                               "previous_categories": [{"kind": "saving", "focus": "redundant query",
                                                                        "outcome": "accepted"}]})
        provider = Mock()
        provider.generate.side_effect = [
            (json.dumps({"action": "select", "categories": [{"name": "binding", "kind": "saving", "members": ["A/1"]}],
                         "selected": "binding", "reason": "faster binding", "reuse": "shared schema"}), 10, 5),
            (json.dumps({"action": "skip", "reason": "no supported edit"}), 10, 5),
        ]
        current = workflow.current
        decision = run_phase(self.root, "b01", workflow.phase, "start", current, current, {}, {}, workflow.runner,
                             provider, {"turns": 2}, workflow=workflow)
        self.assertEqual(decision["sol_usage"]["calls"], 2)
        self.assertEqual(decision["focus"]["kind"], "saving")
        self.assertEqual([c.args[1]["stage_budget"]["turns_remaining"] for c in provider.parameters.call_args_list], [2, 1])

    def test_reusing_a_proven_check_keeps_sol_actions_and_decision(self):
        init_root = self.root
        outcomes, checked = [], []
        for reuse in (False, True):
            self.root = init_root.with_name(f"campaign_{reuse}")
            self.initialize()
            w = self.workflow({"A": ["binding"], "B": ["binding"]})
            first = {t: {**row(t, version="first"), "folder": f"first-{t}"} for t in w.current}
            second = {**first, "B": {**row("B", version="second"), "folder": "second-B"}}

            def traces(r):
                bound = r["folder"] in ("first-A", "second-B")
                return [(1, {"event": "api", "app": "example", "api": "update",
                             "arguments": {"name": "selected" if bound else "wrong"}, "response": {"value": "ok"}})]

            def trial(root, runner, version, current, targets, out, *, previous):
                if version.endswith("_1"):
                    return first, {t: {"reuse": False} for t in targets}
                return second, {"A": {"reuse": reuse, "reference": "previous_draft"} if reuse else {"reuse": False},
                                "B": {"reuse": False}}

            def edit(action, old, new, **kwargs):
                return {"action": action, "components": ["programs"], "edits": [
                    {"resource": "programs.py", "old": old, "new": new}], **kwargs}

            spec = {"tool": "example__update", "args": {"name": "selected"}}
            actions = []

            def choose(payload):
                if payload["focus"] is None:
                    reply = {"action": "select", "categories": [{"name": "binding", "members": list(w.findings)}],
                             "selected": "binding", "reason": "use the selected record", "reuse": "runtime field",
                             "checks": {key: [spec] for key in w.findings}}
                elif payload["pending_preview"]:
                    reply = {"action": "verify"}
                elif not payload["drafts_used"]:
                    reply = edit("draft", "def identity(value):", "# first attempt\ndef identity(value):")
                else:
                    feedback = payload["latest_verification"]
                    self.assertEqual(feedback["unresolved_findings"], ["B/1"])
                    checks = feedback["finding_verdicts"]["B/1"]["observed_checks"]
                    self.assertEqual(checks[0]["problems"][0]["wrong_arguments"], ["name"])
                    reply = edit("preview", "# first attempt", "# revised binding", base="draft")
                actions.append(reply["action"])
                return json.dumps(reply), 5, 2

            provider = Mock()
            provider.parameters.side_effect = lambda _, payload: payload
            provider.generate.side_effect = choose
            with (patch("optimizer_batch_verify.sampled_rows", side_effect=trial),
                  patch("optimizer_batch_verify.trace_events", side_effect=traces),
                  patch("optimizer_batch_verify.evaluate_checks", wraps=evaluate_checks) as check):
                decision = run_phase(self.root, "b01", w.phase, w.parent, w.current, w.current, {}, {}, w.runner,
                                     provider, {"turns": 4}, workflow=w)
            trial_result = read(self.root / "rounds/b01/repair_1/draft_2/verification.json")
            self.assertEqual(trial_result["finding_verdicts"]["A/1"].get("judgment_reused", False), reuse)
            self.assertEqual(trial_result["unresolved_findings"], [])
            outcomes.append((actions, decision["version"], decision["outcome"], decision["sol_usage"]["calls"]))
            checked.append(check.call_count)
        self.assertEqual(outcomes, [(["select", "draft", "preview", "verify"], "b01_repair_1_2", "accepted", 4)] * 2)
        self.assertEqual(checked, [6, 5])

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_draft_feedback_references_unchanged_proof_after_an_interrupted_trial(self, _):
        self.initialize()
        w = self.workflow({"A": ["binding", "submission", "paging"]})
        case = {"parent": {"success": False}, "draft": {"success": False}}
        proof = {"verdict": "resolved", "witness_line": 20, "observed": "original public witness"}
        blocker = {"verdict": "unresolved", "last_blocker": "receipt still lacks a page"}
        first = {"A/1": proof, "A/2": {"verdict": "unresolved", "last_blocker": "missing binding"}, "A/3": blocker}
        second = {"A/1": {**proof, "judgment_reused": True},
                  "A/2": {"verdict": "unresolved", "last_blocker": "different public error"}, "A/3": blocker}
        def trial(verdicts):
            return False, {}, {}, {"reason": "unresolved", "finding_verdicts": verdicts, "target_results": {"A@1": case}}

        select = {"action": "select", "categories": [{"name": "binding", "members": list(first)}],
                  "selected": "binding", "reason": "bound receipts", "reuse": "fields"}
        draft = {"action": "draft", "components": ["programs"], "edits": [
            {"resource": "programs.py", "old": "def identity(value):", "new": "# attempt\ndef identity(value):"}]}
        provider = Mock()
        provider.parameters.side_effect = lambda _, payload: payload
        requests = []
        def generate(payload):
            requests.append(payload)
            turn = payload["turn"]
            if turn == 5:
                ref = payload["latest_verification"]["finding_verdicts"]["A/1"]["unchanged_evidence"]
                return json.dumps({"action": "inspect", "reads": [ref]}), 20, 8
            return json.dumps({1: select, 2: draft, 3: draft, 4: draft, 6: {"action": "skip"}}[turn]), 20, 8

        provider.generate.side_effect = generate
        with patch.object(w, "verify", side_effect=[trial(first), CandidateError("trial failed"), trial(second)]):
            run_phase(self.root, "b01", w.phase, w.parent, w.current, w.current, {}, {}, w.runner, provider,
                      {"turns": 6}, workflow=w)
        feedback = requests[4]["latest_verification"]
        self.assertEqual(feedback["finding_verdicts"]["A/1"]["verdict"], "resolved")
        self.assertNotIn("observed", feedback["finding_verdicts"]["A/1"])
        self.assertEqual(feedback["finding_verdicts"]["A/2"]["last_blocker"], "different public error")
        self.assertEqual(feedback["finding_verdicts"]["A/3"], blocker)
        restored = requests[5]["requested_evidence"][0]
        self.assertEqual(restored["request"]["draft"], 1)
        self.assertEqual(json.loads(restored["excerpt"]), proof)
        recorded = read(self.root / "rounds/b01/repair_1/draft_3/verification.json")
        self.assertEqual(recorded["finding_verdicts"], second)

    @patch("optimizer_batch_verify.sampled_rows")
    def test_second_patch_keeps_first_patch_rerun_if_its_path_matches(self, sample):
        before = {t: row(t, version="start") for t in ("A", "B", "C")}
        for i, task in [(1, "A"), (2, "B")]:
            phase = self.root / f"phase{i}"
            ver = f"phase{i}_1"
            save(phase / "draft_1/targets/rows.json", {task: row(task, True, ver)})
            save(phase / "accepted_patch.json", {"verification": {"impact": {task: {"reuse": False}}}})
            sample.side_effect = lambda root, runner, version, old, keys, out: (
                {k: old[k] for k in keys}, {k: {"reuse": True} for k in keys})
            before, sources = refresh(self.root, None, before, dict(version=ver, parent="start" if i == 1 else "phase1_1"), phase)
        self.assertEqual([before[k]["version"] for k in ("A", "B", "C")], ["phase1_1", "phase2_1", "start"])
        self.assertEqual(sources["source"], {"A": "same_trace", "B": "verified_candidate_run", "C": "same_trace"})

    def test_individual_review_is_charged_separately_from_category_selection(self):
        self.initialize()
        task = "07b42fd_1"
        r = row(task)
        trace = self.root / "example" / task
        trace.mkdir(parents=True)
        r["folder"] = str(trace)
        events = [{"event": "task", "task_id": task, "datetime": "2026-01-01", "instruction": r["instruction"]},
                  {"event": "summary", "success": False}]
        (trace / "trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
        provider = Mock()
        provider.parameters.side_effect = lambda _, p: p
        attached = [{"resource": "choices.py", "start": i, "lines": 1} for i in range(1, 7)]
        messages = [{"action": "inspect", "reads": [{"start": 1, "lines": 2}]},
                    {"action": "review", "findings": [{"start": 1, "end": 2, "cause": "unbound", "expected": "bound"}]},
                    {"action": "select", "categories": [{"name": "bind", "members": [task+"/1"]}],
                     "selected": "bind", "reason": "missing binding", "reuse": "field", "reads": attached},
                    {"action": "skip", "reason": "no supported change"}]
        provider.generate.side_effect = [(json.dumps(m), 7, 2) for m in messages]
        reviewed = review_one(self.root, "b01", "repair_1", r, provider, {})
        self.assertEqual(reviewed["calls_outside_budget"], 2)
        current = {task: r}
        w = BatchWorkflow(self.root, "repair_1", "start", current, {task: reviewed}, None)
        decision = run_phase(self.root, "b01", "repair_1", "start", current, current, {}, {}, None, provider,
                             {"turns": 2}, workflow=w)
        self.assertEqual((decision["sol_usage"]["calls"], decision["sol_usage"]["input"]), (2, 14))
        self.assertEqual(decision["sol_usage"]["reads"], 6)
        self.assertEqual(provider.generate.call_count, 4)

    def test_second_repair_reuses_review_only_for_the_same_recorded_path(self):
        self.initialize()
        known, changed = "07b42fd_1", "07b42fd_2"
        before = {task: row(task) for task in (known, changed)}
        prior = {}
        for task in before:
            folder = self.root / "first" / task
            before[task]["folder"] = str(folder)
            prior[task] = dict(task=task, folder=str(folder), seed=1, version="start", input_tokens=50,
                               output_tokens=10, calls_outside_budget=2, findings=[
                                   dict(id=task + "/1", start=1, end=1, cause="unbound", expected="bound")])
        save(self.root / "rounds/b01/repair_1/reviewed.json", prior)
        folder = self.root / "rerun" / changed
        folder.mkdir(parents=True)
        before[changed]["folder"] = str(folder)
        event = {"event": "task", "task_id": changed, "datetime": "2026-01-01", "instruction": "test"}
        (folder / "trace.jsonl").write_text(json.dumps(event), encoding="utf8")
        provider = Mock()
        provider.parameters.side_effect = lambda _, payload: payload
        provider.generate.return_value = (json.dumps({"action": "review", "findings": [
            {"start": 1, "end": 1, "cause": "missing evidence", "expected": "evidence"}]}), 20, 10)
        reviews = review_all(self.root, "b01", "repair_2", "start", before, provider)
        self.assertEqual(provider.generate.call_count, 1)
        self.assertEqual(reviews[known]["findings"], prior[known]["findings"])
        self.assertEqual(reviews[known]["calls_outside_budget"], 0)
        self.assertEqual(reviews[changed]["findings"][0]["cause"], "missing evidence")
        followup = review_all(self.root, "b01", "repair_1_category_2", "start", before, provider,
                              previous_stage="repair_1")
        self.assertEqual(provider.generate.call_count, 2)
        self.assertEqual(followup[known]["reused_from_stage"], "repair_1")

    @patch("optimizer_impact.version_stream")
    @patch("optimizer_impact.impact_case")
    def test_completed_previous_draft_avoids_sampling_only_if_it_replays_in_full(self, replay, _):
        original = {t: row(t, version="start") for t in ("A", "B", "C")}
        trial = {t: row(t, passed=True, version="draft1") for t in original}
        for t, ref in trial.items():
            ref["folder"] = "previous-" + t
        trial["C"]["seed"] = 2
        replay.side_effect = lambda stream, record, functions: {
            "reuse": record["task_id"] == "A" and record["version"] == "draft1"}
        runner = Mock()
        runner.archive = self.root / "archive"
        save(runner.archive / "offline/public_functions.json", [])
        runner.run.return_value = {t: row(t, version="draft2") for t in ("B", "C")}
        candidates, impact = sampled_rows(self.root, runner, "draft2", original, original, self.root / "trial",
                                         previous=trial)
        self.assertEqual(runner.run.call_args.args[1], ["B", "C"])
        self.assertEqual(candidates["A"]["folder"], "previous-A")
        self.assertEqual(impact["A"]["reference"], "previous_draft")
        self.assertEqual([call.args[1]["task_id"] for call in replay.call_args_list], ["A", "A", "B", "B", "C"])

    def test_earlier_evidence_can_be_attached_by_id(self):
        self.initialize()
        version = self.root / "versions/start"
        windows = {}
        earlier = inspect_windows([{"resource": "programs.py", "lines": 2}], self.root / "turn_1.json",
                                  version, version, {}, windows)
        new = inspect_windows([{"id": earlier[0]["id"]}], self.root / "turn_2.json", version, version, {}, windows)
        self.assertEqual(earlier, new)

    @patch("optimizer_review.review_all", return_value={})
    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_batches.refresh")
    def test_only_batch_end_versions_enter_selection(self, refreshed, phase, _):
        plan = self.initialize()
        plan.pop("repair_categories_per_stage")  # A plan saved before shared per-stage budgets.
        plan.pop("efficiency_categories_per_stage")
        plan["batches"] = [plan["batches"][0][:1], plan["batches"][1][:1]]
        runner = Mock()
        runner.run.side_effect = lambda version, tasks, seed, out: {t: row(t, version=version) for t in tasks}
        def decide(root, batch, stage, parent, *args, **kwargs):
            return dict(parent=parent, version=batch+"_"+stage+"_1", outcome="accepted", reason="verified",
                        confirmed={}, sol_usage={})
        phase.side_effect = decide
        refreshed.side_effect = lambda root, runner, current, decision, out: (current, {"counts": {"same_trace": 1}})
        results = train_batches(self.root, plan, runner, None)
        self.assertEqual(results, ["b01_efficiency_1", "b02_efficiency_1"])
        self.assertEqual(len(read(self.root / "trained.json")["phases"]), 6)

    @patch("optimizer_review.review_all", return_value={})
    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_batches.refresh")
    def test_three_categories_share_one_stage_budget_and_use_the_accepted_parent(self, refreshed, phase, review):
        plan = self.initialize()
        tasks = plan["batches"][0][:3]
        plan["batches"] = [tasks]
        runner = Mock()
        runner.run.side_effect = lambda version, tasks, seed, out: {t: row(t, version=version) for t in tasks}
        calls = []
        usage = {"repair_1": 10, "repair_1_category_2": 7, "repair_1_category_3": 4, "repair_2": 24, "efficiency": 4,
                 "efficiency_category_2": 9, "efficiency_category_3": 6}

        def decide(root, batch, stage, parent, current, initial, history, protected, runner, provider,
                   limits, earlier, *, workflow):
            calls.append((stage, parent, limits["turns"], workflow.components_used))
            if stage == "repair_1_category_2":
                self.assertTrue(current[tasks[0]]["success"])
                self.assertIn(f"{tasks[0]}@1", protected)
                self.assertEqual(workflow.stage_budget["previous_categories"][0]["focus"], "repair_1")
            if stage == "repair_1_category_3":
                self.assertTrue(current[tasks[1]]["success"])
                self.assertEqual(workflow.stage_budget["max_categories"], 3)
                self.assertEqual([item["focus"] for item in workflow.stage_budget["previous_categories"]],
                                 ["repair_1", "repair_1_category_2"])
            if stage == "efficiency_category_2":
                self.assertTrue(workflow.efficiency)
                self.assertEqual(workflow.stage_budget["previous_categories"][0]["kind"], "saving")
                self.assertTrue(current[tasks[0]]["success"])
                self.assertIn(f"{tasks[0]}@1", protected)
            if stage == "efficiency_category_3":
                self.assertEqual(workflow.stage_budget["max_categories"], 3)
                self.assertEqual([item["kind"] for item in workflow.stage_budget["previous_categories"]],
                                 ["saving", "consolidation"])
            focus = {"focus": stage, "evidence": "observed", "reuse": "program", "members": [tasks[0]+"/1"]}
            if workflow.efficiency:
                focus["kind"] = "consolidation" if stage == "efficiency_category_2" else "saving"
            return dict(parent=parent, version=f"{batch}_{stage}_1", outcome="accepted", reason="verified",
                        focus=focus, components=["candidates", "programs"], confirmed={},
                        sol_usage={"calls": usage[stage]})

        def refresh_rows(root, runner, current, decision, out):
            target = {"repair_1": tasks[0], "repair_1_category_2": tasks[1]}.get(out.name)
            return ({t: {**r, "success": r["success"] or t == target} for t, r in current.items()}, {"counts": {}})

        phase.side_effect = decide
        refreshed.side_effect = refresh_rows
        self.assertEqual(train_batches(self.root, plan, runner, None), ["b01_efficiency_category_3_1"])
        self.assertEqual(calls, [("repair_1", "start", 25, ()),
                                 ("repair_1_category_2", "b01_repair_1_1", 15, ("candidates", "programs")),
                                 ("repair_1_category_3", "b01_repair_1_category_2_1", 8, ("candidates", "programs")),
                                 ("repair_2", "b01_repair_1_category_3_1", 25, ()),
                                 ("efficiency", "b01_repair_2_1", 25, ()),
                                 ("efficiency_category_2", "b01_efficiency_1", 21, ("candidates", "programs")),
                                 ("efficiency_category_3", "b01_efficiency_category_2_1", 12,
                                  ("candidates", "programs"))])
        self.assertEqual([c.kwargs["previous_stage"] for c in review.call_args_list[:4]],
                         [None, "repair_1", "repair_1_category_2", "repair_1_category_3"])
        phases = read(self.root / "rounds/b01/completed.json")["phases"]
        self.assertEqual([(p["repair_stage"], p["category_number"], p["repair_turns_remaining"]) for p in phases[:4]],
                         [("repair_1", 1, 15), ("repair_1", 2, 8), ("repair_1", 3, 4), ("repair_2", 1, 1)])
        self.assertEqual([(p["focus_kind"], p["efficiency_turns_remaining"]) for p in phases[4:]],
                         [("saving", 21), ("consolidation", 12), ("saving", 6)])

    @patch("optimizer_review.review_all", return_value={})
    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_batches.refresh")
    def test_raised_category_cap_extends_the_current_stage_without_reopening_an_earlier_stage(self, refreshed,
                                                                                                phase, _):
        plan = self.initialize()
        task = plan["batches"][0][0]
        plan["batches"] = [[task]]
        batch = self.root / "rounds/b01"
        for name in ("repair_1", "repair_1_category_2"):
            save(batch / name / "decision.json", {})
        (batch / "repair_2").mkdir()
        runner = Mock()
        runner.run.return_value = {task: row(task)}
        refreshed.side_effect = lambda root, runner, current, decision, out: (current, {"counts": {}})

        def decide(root, batch, stage, parent, *args, **kwargs):
            return dict(parent=parent, version=f"{batch}_{stage}_1", outcome="accepted", reason="verified",
                        focus=None if stage == "efficiency" else {"focus": stage}, components=[], confirmed={},
                        sol_usage={"calls": 2})

        phase.side_effect = decide
        train_batches(self.root, plan, runner, None)
        self.assertEqual([call.args[2] for call in phase.call_args_list], [
            "repair_1", "repair_1_category_2", "repair_2", "repair_2_category_2", "repair_2_category_3", "efficiency",
        ])
        self.assertEqual(phase.call_args_list[2].args[3], "b01_repair_1_category_2_1")

    @patch("optimizer_review.review_all", return_value={})
    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_batches.refresh")
    def test_deferred_category_keeps_remaining_stage_budget_for_another_cause(self, refreshed, phase, _):
        plan = self.initialize()
        tasks = plan["batches"][0][:2]
        plan["batches"] = [tasks]
        runner = Mock()
        runner.run.side_effect = lambda version, tasks, seed, out: {task: row(task, version=version) for task in tasks}
        calls = []
        members = [tasks[0]+"/1"]

        def decide(root, batch, stage, parent, current, initial, history, protected, runner, provider,
                   limits, earlier, *, workflow):
            calls.append((stage, limits["turns"]))
            if stage == "repair_1_category_2":
                self.assertEqual(workflow.stage_budget["previous_categories"][0]["members"], members)
                self.assertEqual(workflow.stage_budget["previous_categories"][0]["outcome"], "deferred")
                self.assertEqual(earlier[-1]["blockers"]["members"], members)
            focus = None
            if stage == "repair_1":
                focus = {"focus": "receipt type", "members": members, "categories": [
                    {"name": "receipt type", "members": members}, {"name": "binding", "members": [tasks[1]+"/1"]}]}
            return dict(parent=parent, version=parent, outcome="unchanged", reason="evidence missing",
                        focus=focus, components=[], confirmed={}, sol_usage={"calls": 3})

        refreshed.side_effect = lambda root, runner, current, decision, out: (current, {"counts": {}})
        phase.side_effect = decide
        train_batches(self.root, plan, runner, None)
        self.assertEqual(calls[:3], [("repair_1", 25), ("repair_1_category_2", 22), ("repair_2", 25)])

    @patch("optimizer_review.review_all", return_value={})
    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_batches.refresh")
    def test_pooled_repair_spends_saved_turns_on_later_categories(self, refreshed, phase, _):
        plan = self.initialize(pooled_repairs=True)
        plan["batches"] = [plan["batches"][0][:1]]
        self.assertEqual(plan["repair_turns"], 50)
        runner = Mock()
        runner.run.side_effect = lambda version, tasks, seed, out: {t: row(t, version=version) for t in tasks}
        turns = dict(repair_1=2, repair_2=10, repair_3=25, repair_4=13, efficiency=7)
        seen = []

        def decide(root, batch, stage, parent, current, initial, history, protected, runner, provider,
                   limits, earlier, *, workflow):
            seen.append((stage, limits["turns"], workflow.repair_turns_left))
            return dict(parent=parent, version=f"{batch}_{stage}_1", outcome="accepted", reason="verified",
                        focus={"focus": stage}, confirmed={}, sol_usage={"calls": turns[stage]})

        phase.side_effect = decide
        refreshed.side_effect = lambda root, runner, current, decision, out: (current, {"counts": {"same_trace": 1}})
        results = train_batches(self.root, plan, runner, None)
        self.assertEqual(seen, [("repair_1", 25, 50), ("repair_2", 25, 48), ("repair_3", 25, 38),
                                ("repair_4", 13, 13), ("efficiency", 25, None)])
        self.assertEqual(results, ["b01_efficiency_1"])
        phases = read(self.root / "rounds/b01/completed.json")["phases"]
        self.assertEqual([s["repair_turns_remaining"] for s in phases[:-1]], [48, 38, 13, 0])
