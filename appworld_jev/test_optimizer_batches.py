import json
import shutil
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock, patch

from active_version import DEFAULT_RETURNS, DEFAULT_VERSION
from optimizer_batches import STAGES, ServiceTrials, initialize_batches, refresh, train_batches
from optimizer_batch_verify import BatchWorkflow, failed_trial_feedback, local_defect, sampled_rows
from optimizer_campaign import CandidateError, NativeTrials, excerpt, inspect_windows, read, retain_successes, run_phase, saved_preview
from optimizer_local_checks import evaluate_checks, normalize_checks, observed_failure
from optimizer_repair_history import carry_categories
from optimizer_review import (AccountSol, anchors, declared_defaults, measured_span, previous_prefix_findings,
                              review_all, review_one, review_queue, review_reply, reviewed_findings, trajectory)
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
    def test_continuing_review_sends_new_evidence_and_can_reopen_a_window(self):
        reviewer = AccountSol(Path("unused"), continuing_review=True)
        original = {"id": "E1", "excerpt": "original receipt"}
        new = {"id": "E2", "excerpt": "observed effect"}
        initial = {"turn": 1, "opened_windows": [original], "evidence_so_far": {"excerpts": []},
                   "focused_sites": {"8": {"chosen": "read"}}, "feedback": ""}
        self.assertEqual(reviewer.review_input(initial, first=True), initial)
        followup = {**initial, "turn": 2, "opened_windows": [original, new],
                    "focused_sites": {"8": {"chosen": "read"}, "15": {"chosen": "write"}}}
        update = reviewer.review_input(followup, first=False)
        self.assertEqual(update["opened_windows"], [{"id": "E1", "already_open": True}, new])
        self.assertEqual(set(update["focused_sites"]), {"15"})
        reopen = reviewer.review_input({**followup, "turn": 3, "reopen_evidence": ["E1"]}, first=False)
        self.assertEqual(reopen["opened_windows"], [original, {"id": "E2", "already_open": True}])

    def test_review_reply_accepts_complete_json_with_stray_text(self):
        answer = '{"action":"inspect","reads":[{"start":19,"lines":2}]}'
        self.assertEqual(review_reply(answer + "\u200a"), answer)
        self.assertEqual(review_reply(answer + " extra"), answer)
        competing = answer + ' {"action":"review","findings":[]}'
        self.assertEqual(review_reply(competing), competing)

    def test_category_deltas_keep_explicit_reads_and_clear_stale_fields(self):
        actor = AccountSol(Path("unused"), continuing_phase=True)
        initial = {"turn": 1, "current": ["task"], "repair_selection": {"reason": "failure"},
                   "requested_evidence": [{"id": "E1"}], "remaining_budget": 10}
        self.assertEqual(actor.phase_input(initial, first=True), initial)
        current = {"turn": 2, "current": ["task"], "requested_evidence": [{"id": "E1"}], "remaining_budget": 9}
        self.assertEqual(actor.phase_input(current, first=False), {"turn": 2, "requested_evidence": [{"id": "E1"}],
                                                                  "remaining_budget": 9, "removed_fields": ["repair_selection"]})

    def test_scored_tasks_are_reviewed_while_another_episode_is_running(self):
        self.initialize()
        first_reviewed = Event()
        runner = ServiceTrials(self.root, self.root, self.root / "services")

        def finish_task(lane, task):
            if task == "last":
                self.assertTrue(first_reviewed.wait(5))
            return row(task)

        def review(*args, **kwargs):
            task = args[3]["task_id"]
            if task == "first":
                first_reviewed.set()
            return {"task": task}

        with patch.object(runner, "endpoints", return_value={"endpoint": (None, 2)}), \
                patch("optimizer_review.review_one", side_effect=review), \
                review_queue(self.root, "b01", "repair_1", "start", Mock()) as (enqueue, collect):
            rows = runner.dispatch(["first", "last"], finish_task, on_result=enqueue)
            self.assertEqual(collect(rows), {"first": {"task": "first"}, "last": {"task": "last"}})

    @patch("optimizer_batch_verify.sampled_rows")
    @patch("optimizer_campaign.run_phase")
    def test_accepted_patch_reviews_the_next_category_as_its_rows_refresh(self, phase, sample):
        plan = self.initialize()
        first, other = plan["batches"][0][:2]
        plan["batches"] = [[first, other]]
        batch = self.root / "rounds/b01"
        parent = {t: row(t) for t in (first, other)}
        save(batch / "initial/rows.json", parent)
        version = "b01_repair_1_1"
        shutil.copytree(self.root / "versions/start", self.root / "versions" / version)
        early = Event()
        all_scored = Event()
        selected = f"{first}/1"

        def decide(root, _, stage, code, current, *args, workflow):
            if stage == "repair_1":
                focus = {"focus": "binding", "members": [selected], "targets": [first]}
                save(batch / stage / "accepted_patch.json", {"verification": {"impact": {first: {"reuse": False}},
                    "finding_verdicts": {selected: {"verdict": "resolved", "witness_line": 3}}}})
                save(batch / stage / "draft_1/targets/rows.json", {first: row(first, version=version)})
                return dict(parent=code, version=version, outcome="accepted", reason="verified",
                            confirmed={}, focus=focus, components=[], sol_usage={"calls": 2})
            if stage == "repair_1_category_2":
                self.assertTrue(all_scored.is_set())
                self.assertEqual(set(workflow.findings), {selected, f"{other}/1"})
                self.assertEqual(current[first]["version"], version)
            return dict(parent=code, version=code, outcome="unchanged", reason="skip",
                        confirmed={}, focus=None, components=[], sol_usage={"calls": 1})

        def refresh_other(root, runner, version, current, tasks, out, *, on_result):
            self.assertEqual(tasks, [other])
            self.assertTrue(early.wait(5))
            all_scored.set()
            impact = {other: {"reuse": True}}
            on_result(other, current[other], impact[other])
            return {other: current[other]}, impact

        def review(root, batch_id, stage, case, *args, prior_repairs, **kwargs):
            key = case["task_id"]
            if stage == "repair_1_category_2" and key == first:
                self.assertFalse(all_scored.is_set())
                self.assertEqual(prior_repairs[0]["selected_steps"][0]["witness_line"], 3)
                early.set()
            finding = dict(id=f"{key}/1", start=1, end=1, expected="read", cause="missing read")
            return dict(task=key, folder=case["folder"], seed=case["seed"], version=case["version"],
                        findings=[finding], calls_outside_budget=1, input_tokens=1, output_tokens=1)

        phase.side_effect, sample.side_effect = decide, refresh_other
        runner = ServiceTrials(self.root, self.root, self.root / "services")
        with patch("optimizer_review.review_one", side_effect=review):
            self.assertEqual(train_batches(self.root, plan, runner, Mock()), [version])
        self.assertTrue(early.is_set())
        self.assertEqual(set(read(batch / "repair_1_category_2/reviewed.json")), {first, other})

    def test_draft_judgment_starts_on_the_first_scored_candidate(self):
        workflow = self.workflow({"A": ["binding"], "B": ["binding"]})
        workflow.runner.semantic_judge = Mock()
        first_judged = Event()
        revised = {t: row(t, version="draft") for t in ("A", "B")}
        impact = {t: {"reuse": False} for t in revised}

        def sample(*args, **kwargs):
            on_result = kwargs["on_result"]
            on_result("A", revised["A"], impact["A"])
            self.assertTrue(first_judged.wait(5))
            on_result("B", revised["B"], impact["B"])
            return revised, impact

        def judge(finding, *args):
            if finding["id"] == "A/1":
                first_judged.set()
            return {"verdict": "resolved"}

        focus = {"targets": ["A", "B"], "members": ["A/1", "B/1"]}
        with patch.object(workflow, "verify_defect", side_effect=judge), \
                patch("optimizer_batch_verify.sampled_rows", side_effect=sample), \
                patch("optimizer_batch_verify.trace_events", return_value=[]), \
                patch("optimizer_batch_verify.target_execution_feedback", return_value={}):
            accepted, _, _, evidence = workflow.verify("draft", focus, {}, self.root)
        self.assertTrue(accepted)
        self.assertEqual(list(evidence["finding_verdicts"]), ["A/1", "B/1"])

    def test_exact_old_trace_proof_only_replaces_its_own_comparison(self):
        known, changed = row("same", True), row("changed", True)
        protected = {"same@1": known, "changed@1": changed}
        runner = Mock()
        runner.retain.return_value = {"changed": {**changed, "status": "regression"}}
        accepted, _, _, evidence = retain_successes(runner, "start", "draft", protected, {}, self.root, {}, {},
                                                   require_determined=True,
                                                   replayed_successes={"same@1": {"reuse": True, "checkpoints": 12}})
        self.assertFalse(accepted)
        self.assertEqual(runner.retain.call_args.args[2], {"changed": changed})
        self.assertEqual(evidence["protected_results"]["same@1"]["replay_checkpoints"], 12)
        self.assertEqual(evidence["lost"], ["changed@1"])

    def test_shared_incomplete_replay_uses_one_official_draft_score(self):
        old, unrelated = row("old", True, "earlier"), row("other", True)
        target = row("target", True, "draft")
        candidate = row("old", True, "draft")
        comparison = {"task_id": "old", "seed": 1, "status": "undetermined", "first_change": None,
                      "shared_checkpoints": 121, "shared_end": {"done": False}}
        runner = Mock()
        runner.retain.return_value = {"old": comparison, "other": {**unrelated, "status": "unchanged"}}
        runner.run.return_value = {"old": candidate}
        accepted, rows, retained, result = retain_successes(
            runner, "start", "draft", {"old@1": old, "other@1": unrelated}, {"target@1": target}, self.root,
            {"target_passed": ["target"]}, {"target": target}, require_determined=True)
        self.assertTrue(accepted)
        runner.run.assert_called_once_with("draft", ["old"], 1, self.root / "protected_official/1/old/draft")
        self.assertEqual(rows, {"target": target})
        self.assertEqual(retained["old@1"], candidate)
        self.assertEqual(result["local_outcomes"], {"official_success": 1, "unchanged": 1})
        self.assertEqual(result["undetermined"], [])
        self.assertEqual(result["official_protection"]["old@1"]["shared_end"], {"done": False})

    def test_shared_incomplete_replay_requires_a_comparable_official_result(self):
        old = row("old", True, "earlier")
        failed = row("old", False, "draft")
        comparison = {"task_id": "old", "seed": 1, "status": "undetermined", "first_change": None,
                      "shared_checkpoints": 121}
        for name, scores, calls, lost in (
            ("paired regression", [{"old": failed}, {"old": row("old", True)}], ["draft", "start"], ["old@1"]),
            ("both failed", [{"old": failed}, {"old": row("old")}], ["draft", "start"], []),
            ("wrong conditions", [{"old": {**failed, "success": True, "conditions": ["other", {}]}}], ["draft"], []),
            ("no score", [CandidateError("candidate ended before scoring")], ["draft"], []),
            ("old score cannot prove new success", [{"old": old}], ["draft"], []),
        ):
            with self.subTest(name=name):
                runner = Mock()
                runner.retain.return_value = {"old": comparison}
                runner.run.side_effect = scores
                accepted, _, retained, result = retain_successes(
                    runner, "start", "draft", {"old@1": old}, {}, self.root, {}, {}, require_determined=True)
                self.assertFalse(accepted)
                self.assertEqual(retained, {})
                self.assertEqual(result["lost"], lost)
                self.assertEqual(result["undetermined"], [] if lost else ["old@1"])
                self.assertEqual([call.args[0] for call in runner.run.call_args_list], calls)

    def test_official_fallback_never_repeats_an_available_score_or_overrides_a_local_regression(self):
        old = row("old", True)
        failed = row("old", False, "draft")
        comparison = {"task_id": "old", "seed": 1, "status": "undetermined", "first_change": None,
                      "shared_checkpoints": 121}
        runner = Mock()
        runner.retain.return_value = {"old": comparison}
        accepted, _, _, result = retain_successes(
            runner, "start", "draft", {"old@1": old}, {}, self.root, {}, {"old": failed}, require_determined=True)
        self.assertFalse(accepted)
        self.assertEqual(result["lost"], ["old@1"])
        runner.run.assert_not_called()
        runner.retain.return_value = {"old": {**comparison, "first_change": {"parent": "decide"}}}
        accepted, _, _, result = retain_successes(
            runner, "start", "draft", {"old@1": old}, {}, self.root, {}, {}, require_determined=True)
        self.assertFalse(accepted)
        self.assertEqual(result["undetermined"], ["old@1"])
        runner.run.assert_not_called()
        other = row("other", True)
        runner.retain.return_value = {"old": comparison, "other": {**other, "status": "regression"}}
        accepted, _, _, result = retain_successes(
            runner, "start", "draft", {"old@1": old, "other@1": other}, {}, self.root, {}, {}, require_determined=True)
        self.assertFalse(accepted)
        self.assertEqual(result["lost"], ["other@1"])
        runner.run.assert_not_called()

    def test_old_task_official_score_is_reused_on_same_draft_recheck_and_refresh(self):
        self.initialize()
        version = "b01_repair_1_1"
        save(self.root / "versions" / version / "catalog.json", {"programs": {}, "skills": {}})
        runner = NativeTrials(self.root, ARCHIVE, "test", "0")
        w = self.workflow({"A": ["wrong binding"]})
        w.runner = runner
        old = row("older", True, "earlier")
        protection = {"older@1": old}
        comparison = {"task_id": "older", "seed": 1, "status": "undetermined", "first_change": None,
                      "shared_checkpoints": 121}
        targets = {"A": row("A", True, version)}
        impact = {"A": {"reuse": False}}
        stage = self.root / "rounds/b01/repair_1"
        draft = stage / "draft_1"
        focus = {"targets": ["A"], "members": ["A/1"]}

        def score_task(command, **_):
            out = Path(command[command.index("--out") + 1])
            self.assertEqual(read(out / "sample.json"), {"tasks": ["older"], "version": version, "seed": 1, "replay": False})
            folder = out / "semantic/older"
            save(folder / "result.json", dict(task_id="older", seed=1, success=True, input_tokens=10, output_tokens=0,
                 api_calls=1, error=None, seconds=1.0, execution_model="model", execution_settings={},
                 campaign_evaluation=dict(success=True, total_tokens=10, jev_choices=1, open_calls=0)))
            events = [{"event": "task", "instruction": "Read the record"},
                      {"event": "model", "operation": "decide", "response": {"input_tokens": 10}}]
            (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
            return Mock(returncode=0)

        with (patch.object(runner, "retain", return_value={"older": comparison}) as compare,
              patch.object(w, "verify_defect", return_value={"verdict": "resolved"}) as judge,
              patch("optimizer_batch_verify.trace_events", return_value=[]),
              patch("optimizer_batch_verify.sampled_rows", return_value=(targets, impact)) as sample,
              patch("optimizer_campaign.subprocess.run", side_effect=score_task) as launch):
            ok, target_rows, confirmed, feedback = w.verify(version, focus, protection, draft)
            self.assertTrue(ok)
            recorded = (target_rows, impact, feedback["finding_verdicts"])
            ok, _, again, recheck = w.verify(version, focus, protection, draft / "recheck_03", recorded=recorded)
            self.assertTrue(ok)
            self.assertEqual(again, confirmed)
            self.assertEqual(recheck["official_protection"], feedback["official_protection"])
            self.assertEqual(compare.call_args_list[0].args[3], compare.call_args_list[1].args[3])
            save(draft / "targets/rows.json", target_rows)
            save(stage / "accepted_patch.json", {"verification": recheck})
            decision = {"version": version, "parent": "start", "confirmed": confirmed}
            rows, manifest = refresh(self.root, runner, {**w.current, "older": old}, decision, stage)
            self.assertEqual(rows["older"], confirmed["older@1"])
            self.assertEqual(manifest["source"]["older"], "verified_candidate_run")
            judge.assert_called_once()
            sample.assert_called_once()
            launch.assert_called_once()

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

    def test_review_menu_exposes_the_actual_choice_outside_the_sample(self):
        event = model(8)
        event["request"]["options"] = ["finish", "inspect", "read", "repeat", "submit the receipt"]
        event["response"]["index"] = 4
        view = trajectory([(16, event)], show_choices=True)[0][2]
        self.assertEqual((view["option_count"], view["selected_index"]), (5, 4))
        self.assertEqual(view["option_examples"], {0: "finish", 1: "inspect", 2: "read", 4: "submit the receipt"})
        self.assertNotIn("option_examples", trajectory([(16, event)])[0][2])

    def test_every_requested_review_window_reaches_sol_and_an_old_page_can_be_reopened(self):
        task = self.initialize()["batches"][0][0]
        data = [dict(event="task", task_id=task, datetime="now", instruction="read")]
        data += [{"event": "native_feedback", "reason": "large receipt " * 1500}] + [
            {"event": "native_feedback", "reason": f"issue {i}"} for i in range(5)]
        folder = self.root / "recording" / task
        folder.mkdir(parents=True)
        (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, data)), encoding="utf8")
        provider = Mock()
        provider.parameters.side_effect = lambda _instructions, payload: payload
        def respond(payload):
            if payload["turn"] == 1:
                msg = {"action": "inspect", "reads": [{"start": i, "lines": 1} for i in range(1, 8)]}
            elif payload["turn"] == 2:
                windows = payload["opened_windows"]
                self.assertEqual([w["request"]["start"] for w in windows], list(range(1, 8)))
                msg = {"action": "inspect", "reads": [windows[1]["next_read"], {"id": windows[0]["id"]}]}
            else:
                if payload["turn"] == 3:
                    pages = payload["opened_windows"]
                    expected = "2 " + json.dumps(data[1], ensure_ascii=False)
                    self.assertEqual(pages[0]["excerpt"], expected[10000:20000])
                    self.assertEqual(pages[0]["next_read"]["offset"], 20000)
                    self.assertEqual((pages[1]["id"], pages[1]["request"]["start"]), ("E1", 1))
                msg = {"action": "review", "findings": [{"start": 2, "end": 2, "cause": "rejection",
                        "expected": "actual read"}], "delivery": {"remaining": "read", "lines": [2]}}
            return json.dumps(msg), 5, 1
        provider.generate.side_effect = respond
        review = review_one(self.root, "b01", "repair_1", {**row(task), "folder": str(folder)}, provider, {})
        self.assertEqual(review["delivery"]["remaining"], "read")

    def test_full_failed_trial_access_is_stable_across_recheck_and_includes_every_old_task(self):
        stem = "b01/repair_1/draft_3/"
        trial = stem + "verification.json"
        recheck = stem + "recheck_08/verification.json"
        ref = {"trial_files": {key: self.root / key for key in (trial, recheck)}}
        data = {"impact": {"A": {"raw": "上游 " * 35000}}, "reason": "regression",
                "protected_results": {f"old{i}@1": {"status": "regression"} for i in range(9)},
                "finding_verdicts": {"A/1": {"status": "missing", "candidate_trace": ["line 25", "line 38"]}},
                "unresolved_findings": ["A/1"]}
        sources = {"draft": {"A": row("A")}}
        save(ref["trial_files"][trial], data)
        save(ref["trial_files"][trial].with_name("evidence_sources.json"), sources)
        save(ref["trial_files"][recheck], {"reason": "other outcome"})
        packet = failed_trial_feedback(data, trial, sources)
        pg = packet["impact"]["A"]["page"]
        joined = pg["excerpt"]
        while "next_read" in pg:
            pg = excerpt(pg["next_read"], self.root, ref)
            joined += pg["excerpt"]
        self.assertEqual(json.loads(joined), data["impact"]["A"])
        self.assertEqual(packet["protected_results"], data["protected_results"])
        self.assertEqual(json.loads(excerpt(packet["evidence_access"]["unresolved"]["A/1"]["candidate_trace"],
                                            self.root, ref)["excerpt"]), ["line 25", "line 38"])
        access = excerpt({"index": "verification_sources", "trial": trial}, self.root, ref)
        self.assertEqual(json.loads(access["excerpt"]), packet["evidence_access"]["traces"])
        self.assertEqual(json.loads(excerpt({"index": "verification", "trial": recheck, "section": "reason"},
                                            self.root, ref)["excerpt"]), "other outcome")

    def test_old_rechecks_find_their_own_parent_and_candidate_without_a_source_manifest(self):
        from optimizer_campaign import trial_sources
        batch = self.root / "rounds" / "b03"
        save(batch / "completed.json", {"phases": [{"phase": "repair_1"}, {"phase": "repair_2"}]})
        save(batch / "initial/rows.json", {"A": row("A")})
        save(batch / "repair_1/after_patch/rows.json", {"A": row("A", version="first_repair"), "B": row("B")})
        draft = batch / "repair_2/draft_3"
        save(draft / "targets/rows.json", {"A": row("A", version="third_draft")})
        view = trial_sources(draft / "recheck_06/verification.json")
        self.assertEqual(list(view["current"]), ["A"])
        self.assertEqual((view["current"]["A"]["version"], view["draft"]["A"]["version"]), ("first_repair", "third_draft"))
        self.assertEqual(trial_sources(batch / "repair_2/preparation_07.json"), {})

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_unrunnable_edit_returns_the_submitted_change_and_exact_error(self, _):
        self.initialize()
        w = self.workflow({"A": ["missing option"]})
        edit = {"action": "draft", "components": ["programs"], "edits": [
            {"resource": "programs.py", "old": "no such original line", "new": "new body"}]}
        provider = Mock()
        replies = [{"action": "select", "categories": [{"name": "missing", "members": ["A/1"]}],
                    "selected": "missing", "reason": "observed", "reuse": "existing comparison"}, edit,
                   {"action": "skip", "reason": "end of test"}]
        provider.generate.side_effect = [(json.dumps(x), 4, 2) for x in replies]
        d = run_phase(self.root, "b01", w.phase, w.parent, w.current, w.current, {}, {},
                      w.runner, provider, {"turns": 3}, workflow=w)
        packet = provider.parameters.call_args_list[-1].args[1]["requested_evidence"][-1]
        self.assertFalse(packet["verification_performed"])
        self.assertEqual(packet["submitted_action"], edit)
        self.assertTrue(packet["error"])
        self.assertEqual(d["failed_preparations"], [packet["evidence_access"]["verification"]["trial"]])
        self.assertFalse(d["draft_history"])

    def test_reviewer_and_drafter_receive_the_marked_ballot_and_its_real_effect(self):
        task = self.initialize()["batches"][0][0]
        case = row(task)
        folder = self.root / "evidence" / task
        folder.mkdir(parents=True)
        case["folder"] = str(folder)
        ballot = model(5)
        ballot["request"].update(options=["a", "b", "c", "deliver", "receipt"], state="Jev state", skill="active rule")
        ballot["response"]["index"] = 4
        call = {"event": "api", "app": "app", "api": "send", "arguments": {"body": "receipt"},
                "response": {"value": "done", "api_calls": 1}}
        records = [dict(event="task", task_id=task, datetime="now", instruction="send"),
                   dict(event="work_state", requirements=[{"text": "deliver"}]),
                   ballot, dict(event="jev_choice", stage="action", selected="send", label="receipt", skill_rule="rule"),
                   call, dict(event="native_observation", source="app__send", ref="r1", count=1, complete=True, value="done"),
                   model(5), dict(event="summary", success=False)]
        (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf8")
        review = {"action": "review", "findings": [{"start": 3, "end": 5, "cause": "wrong option",
                  "expected": "deliver", "decision_line": 3}]}
        provider = Mock()
        provider.generate.return_value = (json.dumps(review), 1, 1)
        reviewed = review_one(self.root, "b01", "repair_1", case, provider, {})
        self.assertEqual(reviewed["calls_outside_budget"], 2)
        first, second = [c.args[1] for c in provider.parameters.call_args_list]
        self.assertNotIn(3, first["focused_sites"])
        packet = second["focused_sites"][3]
        self.assertEqual(packet["jev_input"], {k: ballot["request"][k] for k in ("question", "state", "skill", "options")})
        self.assertEqual(packet["selected_index"], 4)
        self.assertEqual(packet["choice_record"]["skill_rule"], "rule")
        self.assertEqual(packet["logged_work_state"]["line"], 2)
        self.assertEqual([item["line"] for item in packet["observed_steps"]], [5, 6])

        w = BatchWorkflow(self.root, "repair_1", "start", {task: case}, {task: reviewed}, None)
        w.incoming_feedback = {"patches": [{"version": "previous", "focus": "write"}],
                               "by_version": {"previous": {task: {"first_change": 3}}}}
        provider.reset_mock()
        provider.generate.side_effect = [(json.dumps({"action": "select", "selected": "binding",
            "categories": [{"name": "binding", "members": [task + "/1"]}], "reason": "observed", "reuse": "schema",
            "reads": [{"index": "incoming", "version": "previous", "task": task}]}), 1, 1),
            (json.dumps({"action": "skip", "reason": "example complete"}), 1, 1)]
        run_phase(self.root, "b01", "repair_1", "start", w.current, w.current, {}, {}, None, provider,
                  {"turns": 2}, workflow=w)
        select, draft = [c.args[1] for c in provider.parameters.call_args_list]
        self.assertEqual(select["incoming_patch_feedback"], {"patches": w.incoming_feedback["patches"]})
        self.assertIn("first_change", draft["requested_evidence"][0]["excerpt"])
        self.assertEqual(draft["focused_sites"][task + ":3"], packet)
        self.assertEqual(draft["class_trajectory_excerpts"][task + "/1"]["site"], task + ":3")

    def test_opening_a_decision_window_supplies_the_complete_site_in_the_same_turn(self):
        task = self.initialize()["batches"][0][0]
        folder = self.root / "recording" / task
        folder.mkdir(parents=True)
        ballot = model(5)
        ballot["request"].update(options=["wrong", "requested"], state="observed", skill="exact")
        ballot["response"]["index"] = 0
        trace = [dict(event="task", task_id=task), ballot, {"event": "work_state", "requirements": []},
                 model(5), dict(event="summary", success=False)]
        (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, trace)), encoding="utf8")
        provider = Mock()
        provider.parameters.side_effect = lambda _, data: data
        provider.generate.side_effect = [
            (json.dumps({"action": "inspect", "reads": [{"start": 2, "lines": 1}]}), 1, 1),
            (json.dumps({"action": "review", "findings": [dict(start=2, end=3, decision_line=2,
                                                               cause="wrong", expected="requested")]}), 1, 1)]
        result = review_one(self.root, "b01", "repair_1", {**row(task), "folder": str(folder)}, provider, {})
        self.assertEqual(result["calls_outside_budget"], 2)
        evidence = provider.parameters.call_args_list[1].args[1]["focused_sites"][2]
        self.assertEqual(evidence["jev_input"]["options"], ["wrong", "requested"])
        self.assertEqual(evidence["jev_input"]["skill"], "exact")

    def test_re_review_exposes_only_earlier_findings_with_matching_cited_events(self):
        folder = self.root / "previous" / "task"
        folder.mkdir(parents=True)
        (folder / "trace.jsonl").touch()
        early, late = {"id": "task/1", "end": 2}, {"id": "task/2", "end": 3}
        previous = dict(task="task", seed=1, folder=str(folder), findings=[early, late])
        start = {"event": "task", "task_id": "task", "seed": 1}
        original = list(enumerate([start, effect("same"), effect("old")], 1))
        revised = list(enumerate([start, effect("same"), effect("new")], 1))
        with patch("optimizer_review.training_trace", return_value=iter(original)):
            self.assertEqual(previous_prefix_findings(revised, row("task"), previous), [early])

    def test_handoff_evidence_identifies_the_intervening_generation_before_the_rejection(self):
        from optimizer_review import decision_site, site_evidence

        generated = {"event": "model", "operation": "generate", "request": {"purpose": "binding"},
                     "response": {"text": "missing field"}}
        events = list(enumerate([model(5), {"event": "handoff"}, generated, {"event": "native_generated_binding"},
                                {"event": "native_feedback", "reason": "argument is not an integer"}], 1))
        step = site_evidence(events, 1, ballot=True)["next_observed_outcome"]
        self.assertEqual((step["line"], step["intervening_model_lines"], step["event"]), (5, [3], "native_feedback"))
        self.assertIsNone(decision_site(events, 4, 5))
        self.assertEqual(site_evidence(events, 5)["generated_step"]["line"], 3)

    def test_first_dispatch_is_anchored_and_distinct_from_a_successful_read(self):
        tool = "files__list"
        binding = {"args": {"folder": "inbox", "recursive": False}, "tool": tool}
        first = normalize_checks([{**binding, "dispatch": "first"}])
        defaults = {tool: {"recursive": False}}
        prepared = dict(event="native_operation", tool=tool, arguments=[{"folder": "inbox"}])
        actual = dict(event="api", app="files", api="list", arguments={"folder": "inbox"},
                      response={"api_calls": 1, "value": "Execution failed. 422: missing"})
        session = {**actual, "node": "session"}
        def check(events, specs=first):
            return evaluate_checks(specs, None, defaults, {}, events=list(enumerate(events, 1)))[0]
        self.assertIs(check([prepared, session, actual])["passed"], True)
        self.assertIs(check([prepared, session, actual], normalize_checks([{**binding, "complete": True}]))["passed"], False)
        parent = check([{**prepared, "tool": "files__read"}, session, {**actual, "api": "read"}, actual])
        self.assertEqual((parent["passed"], parent["operation_line"], parent["call_line"]), (False, 1, 3))
        self.assertTrue(observed_failure({"start": 3, "end": 3}, [parent]))
        self.assertFalse(observed_failure({"start": 4, "end": 5}, [parent]))
        self.assertIs(check([{**actual, "arguments": {"folder": "outbox"}}, actual])["passed"], False)
        for prefix in ([prepared], [session], [{"event": "tool_batch"}, actual],
                       [{**actual, "response": {"api_calls": 0, "api_budget_hit": True, "value": "Task API budget exhausted"}}, actual],
                       [{**actual, "response": {"value": "untallied"}}]):
            with self.subTest(prefix=prefix):
                self.assertIsNone(check(prefix)["passed"])
        self.assertTrue(check([actual, {"event": "tool_batch"}])["passed"])
        with self.assertRaises(ValueError):
            normalize_checks([{**first[0], "complete": True}])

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
        failure = Mock(returncode=1, stderr="NameError in the draft candidate builder", stdout="")
        with patch("optimizer_campaign.subprocess.run", return_value=failure):
            result = runner.probe("start", row("task"), {"before": 7, "synthetic_receipts": []})
        self.assertEqual(json.loads(result), {"exit_code": 1, "execution_error": failure.stderr})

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

    def test_plan_has_eight_disjoint_batches_and_held_out_scenarios(self):
        plan = self.initialize()
        self.assertEqual([len(b) for b in plan["batches"]], [30] * 8)
        tasks = sum(plan["batches"], [])
        self.assertEqual(len(set(tasks)), 240)
        scenes = {t.rsplit("_", 1)[0] for t in tasks}
        earlier = {t.rsplit("_", 1)[0] for t in tasks[:180]}
        for batch in plan["batches"][6:]:
            fresh = {t.rsplit("_", 1)[0] for t in batch}
            self.assertEqual(len(fresh), 10)
            self.assertTrue(fresh.isdisjoint(earlier))
            earlier.update(fresh)
        for held_out in plan["evaluation"].values():
            self.assertTrue(scenes.isdisjoint(t.rsplit("_", 1)[0] for t in held_out))
        self.assertEqual(plan["limits"], {s: {"turns": 30} for s in STAGES})
        self.assertEqual(plan["category_turns"], 10)
        self.assertEqual(plan["merge_min_scenarios"], 2)
        self.assertEqual(plan["adaptive_review_from_batch"], 1)

    def test_default_cli_uses_the_bundled_starting_harness(self):
        from optimizer_campaign import main
        from optimizer_sol import FILES

        with patch("sys.argv", ["optimizer_campaign", "init", "--out", str(self.root)]):
            main()
        plan = read(self.root / "plan.json")
        self.assertEqual(Path(plan["start_source"]), DEFAULT_VERSION)
        self.assertNotIn("repair_turns", plan)
        self.assertEqual(plan["repair_categories_per_stage"], 3)
        self.assertEqual(plan["limits"]["repair_3"], {"turns": 30})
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

    def test_state_repair_can_cite_recorded_jev_input_as_state_evidence(self):
        state = json.dumps({"requirements": [{"remaining_writes": [9], "confirmed_writes": [7]}]})
        events = [
            (7, {"event": "model", "operation": "decide", "request": {"state": state, "options": ["Read", "Write"]},
                 "response": {"index": 1, "reasoning": "private"}}),
            (8, {"event": "model", "operation": "generate", "request": {"messages": []}, "response": {"text": "{}"}}),
        ]
        replies = [{"action": "inspect", "reads": [{"side": "candidate", "line": 7}, {"side": "candidate", "line": 8}]},
                   {"action": "decide", "index": 2, "reason": "Line 7 supplies remaining write 9.", "witness_line": 7}]
        outcomes = {"work_state": "resolved", "writeback": "resolved", "execution": "unresolved"}
        for site, expected in outcomes.items():
            with self.subTest(site=site):
                provider = Mock()
                provider.generate.side_effect = [(json.dumps(reply), 1, 1) for reply in replies]
                finding = dict(id="A/1", start=1, end=2, cause="pending write disappeared",
                               expected="Jev receives remaining write 9", failure_site=site)
                result = local_defect(finding, row("A"), [], [], None, self.root / site, events=events,
                                      semantic_judge=SolJudge(provider))
                self.assertEqual(result["verdict"], expected)
                first, second = provider.parameters.call_args.args[1]["supplement"]
                self.assertEqual(first["evidence"]["event"]["state"], state)
                self.assertNotIn("reasoning", first["evidence"]["event"])
                self.assertEqual(second["evidence"]["status"], "public record unavailable")

    def test_invalid_witness_can_be_corrected_only_inside_the_existing_judge_turns(self):
        receipt = {"event": "native_observation", "source": "records__read", "ref": "r1",
                   "value": [{"id": 7}], "complete": True}
        finding = dict(id="A/1", start=1, end=1, cause="wrong ID", expected="observe ID 7")
        invalid = {"action": "decide", "index": 2, "reason": "The call is planned", "witness_line": 77}
        proper = {**invalid, "reason": "The receipt contains ID 7", "witness_ref": "r1"}
        for name, second, expected in (("corrected", proper, "resolved"), ("unsupported", invalid, "unresolved")):
            with self.subTest(name=name):
                provider = Mock()
                provider.generate.side_effect = [(json.dumps(r), 1, 1) for r in (invalid, second)]
                result = local_defect(finding, row("A"), [], [], None, self.root / name, events=[(7, receipt)],
                                      semantic_judge=SolJudge(provider))
                self.assertEqual((result["verdict"], result["judge"]["calls"]), (expected, 2))
                self.assertEqual(provider.parameters.call_args.args[1]["supplement"][0]["invalid_witness"], 77)

    def test_recorded_choice_can_correct_a_finding_that_includes_the_later_submission(self):
        from optimizer_evidence import ExecutionEvidence

        parent = ExecutionEvidence([
            (3, model(3)),
            (4, {"event": "jev_choice", "stage": "delivery", "selected": "ready", "index": 0}),
            (5, {"event": "api", "app": "supervisor", "api": "complete_task", "arguments": {},
                 "response": {"done": True, "api_calls": 1}}),
        ])
        events = [(6, model(3)), (7, {"event": "jev_choice", "stage": "delivery", "selected": "pending", "index": 1})]
        for site, line, expected in (("jev_choice", 7, "resolved"), ("jev_choice", 6, "unresolved"),
                                     ("execution", 7, "unresolved")):
            with self.subTest(site=site, line=line):
                provider = Mock()
                provider.generate.return_value = (json.dumps({"action": "decide", "index": 2,
                    "reason": "The recorded decision leaves the task pending", "witness_line": line}), 10, 2)
                finding = dict(id="A/1", start=3, end=5, cause="premature completion", expected="choose Continue",
                               failure_site=site, decision_line=3)
                result = local_defect(finding, row("A"), [], trajectory(events), None, self.root / f"{site}-{line}",
                                      events=events, parent_evidence=parent, semantic_judge=SolJudge(provider))
                self.assertEqual(result["verdict"], expected)
                if expected == "unresolved":
                    self.assertEqual(result["judge"]["invalid_candidate_line"], line)
                    self.assertIn("does not support", result["judge"]["witness_problem"])

    def test_dispatched_arguments_witness_a_binding_but_do_not_prove_an_effect(self):
        args = {"item_id": 7}
        operation = {"event": "native_operation", "tool": "app__approve", "arguments": [args],
                     "count": 1, "scope": "approve the selected item"}
        call = {"event": "api", "app": "app", "api": "approve", "arguments": args,
                "response": {"api_calls": 1, "value": "Execution failed. Insufficient balance."}}
        budget_rejection = {**call, "response": {"api_calls": 0, "value": "Task API budget exhausted"}}
        for site, result_call, expected in (("candidate_presentation", call, "resolved"),
                                            ("execution", call, "unresolved"),
                                            ("candidate_generation", budget_rejection, "unresolved")):
            with self.subTest(site=site):
                events = [(4, operation), (5, result_call)]
                provider = Mock()
                provider.generate.return_value = (json.dumps({"action": "decide", "index": 2,
                    "reason": "The registered binding used item 7", "witness_line": 4}), 10, 2)
                finding = dict(id="A/1", start=1, end=1, cause="bound the wrong item",
                               expected="bind item 7", failure_site=site)
                result = local_defect(finding, row("A"), [], trajectory(events), None, self.root / site,
                                      events=events, semantic_judge=SolJudge(provider))
                self.assertEqual(result["verdict"], expected)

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

    def test_semantic_judge_gets_selection_criteria_and_the_actual_matching_call(self):
        from optimizer_review import trajectory

        finding = dict(id="A/1", start=1, end=1, cause="repeat a rejected binding", expected="recover the correct ID")
        criteria = "An executed replacement with the correct ID also establishes prevention."
        args = {"item_id": 7}
        checkpoint = {"event": "call", "tool": "app__apply", "arguments": {**args, "raise_on_failure": True}}
        operation = {"event": "native_operation", "tool": "app__apply", "arguments": [args],
                     "count": 1, "scope": "apply to the selected item"}
        call = {"event": "api", "app": "app", "api": "apply", "arguments": args, "response": {"value": "saved"}}
        receipt = {"event": "native_observation", "ref": "r1", "source": "app__apply", "scope": "observed write",
                   "count": 1, "value": {"item_id": 7}, "complete": True}
        replay = {"parent_line": 1, "candidate_steps": [operation], "next_checkpoint": checkpoint}
        judge = Mock()
        judge.judge.return_value = {"index": 2, "witness_line": 4}
        events = [(3, operation), (4, call), (5, receipt)]
        verdict = local_defect(finding, row("A"), [], trajectory(events), None, self.root / "executed",
                               events=events, criteria=criteria, replay=replay, semantic_judge=judge)
        evidence = verdict["evidence"]
        self.assertEqual(evidence["selected_acceptance_criteria"], criteria)
        self.assertEqual(evidence["matching_executed_call"], {"line": 4, "operation_line": 3, "receipt_line": 5})
        self.assertEqual(evidence["candidate_windows"]["3"]["observed_calls"][0]["response"], "saved")
        self.assertEqual((verdict["verdict"], verdict["witness_line"]), ("resolved", 4))

        judge.judge.return_value = {"index": 2, "witness_replay_step": 1}
        pending = local_defect(finding, row("A"), [], [], None, self.root / "pending", replay=replay,
                               criteria=criteria, semantic_judge=judge)
        self.assertNotIn("matching_executed_call", pending["evidence"])
        self.assertEqual(pending["verdict"], "unresolved")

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
        lane = Mock(semantic_judge=None)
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
        lane.judge.assert_not_called()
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
            workflow.runner.semantic_judge.judge.return_value = {
                "index": 0, "reason": "The submitted answer does not match the checked answer."}
            ok, _, _, feedback = workflow.verify("draft3", focus, {}, self.root)
            self.assertFalse(ok)
            self.assertEqual(feedback["finding_verdicts"]["A/1"]["verdict"], "still_present")
            self.assertEqual(feedback["finding_verdicts"]["A/1"]["program_verdict"], "still_present")
            check.assert_called_once()
            workflow.runner.semantic_judge.judge.assert_called_once()

    @patch("optimizer_batch_verify.trace_events")
    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    def test_sol_can_correct_rejected_program_check_then_protect_old_successes(self, sample, _, traces):
        workflow = self.workflow({"A": ["read a directory instead of the listed file"]})
        path = "/home/user/report.csv"
        tool = "file_system__show_file"
        original = [(1, {"event": "api", "app": "file_system", "api": "show_file", "arguments": {"file_path": "~/"},
                         "response": {"value": "Execution failed. Expected a file."}})]
        candidate = [
            (1, {"event": "native_operation", "tool": tool, "count": 1, "arguments": [{"file_path": "~/report.csv"}]}),
            (2, {"event": "api", "app": "file_system", "api": "show_file", "arguments": {"file_path": "~/report.csv"},
                 "response": {"value": {"path": path, "content": "included"}}}),
            (3, {"event": "native_observation", "source": tool, "ref": "r1",
                 "value": {"path": path, "content": "included"}, "complete": True}),
        ]
        traces.side_effect = lambda case: original if case["version"] == "start" else candidate
        lane = workflow.runner
        provider = Mock()
        provider.generate.return_value = (json.dumps({"action": "decide", "index": 2,
            "reason": "The complete read of ~/report.csv returns the required absolute path.", "witness_ref": "r1"}), 10, 2)
        lane.semantic_judge = SolJudge(provider)
        old = row("older", True)
        lane.retain.return_value = {"older": {**old, "status": "regression"}}
        sample.return_value = ({"A": row("A", version="draft")}, {"A": {"reuse": True, "reference": "previous_draft"}})
        check = {"tool": tool, "args": {"file_path": path}, "complete": True, "fields": ["path", "content"]}
        focus = workflow.select({"categories": [{"name": "file read", "members": ["A/1"]}],
                                 "selected": "file read", "reason": "wrong file target", "reuse": "read listed file",
                                 "checks": {"A/1": [check]}})
        accepted, _, _, report = workflow.verify("draft", focus, {"older@1": old}, self.root / "first")
        verdict = report["finding_verdicts"]["A/1"]
        self.assertFalse(accepted)
        self.assertEqual(report["lost"], ["older@1"])
        self.assertEqual((verdict["verdict"], verdict["witness_line"]), ("resolved", 3))
        self.assertEqual(verdict["program_verdict"], "still_present")
        self.assertFalse(verdict["observed_checks"][0]["passed"])
        self.assertEqual(verdict["judge_evidence"]["mechanical_check_context"]["checks"][0]["args"], check["args"])
        self.assertIn("1", verdict["judge_evidence"]["candidate_windows"])
        lane.retain.assert_called_once()
        _, _, _, replayed = workflow.verify("draft2", focus, {"older@1": old}, self.root / "second")
        self.assertTrue(replayed["finding_verdicts"]["A/1"]["judgment_reused"])
        provider.generate.assert_called_once()

    def test_unbound_candidate_check_locates_receipt_without_deciding_the_verdict(self):
        workflow = self.workflow({"A": ["selected lookup did not return details"]})
        finding = workflow.findings["A/1"]
        initial = [(1, {"event": "native_observation", "source": "app__list", "ref": "r1",
                        "complete": True, "value": [{"id": 7}]})]
        observed = [*initial, (3, {"event": "native_observation", "source": "app__detail", "ref": "r2",
                                  "complete": True, "value": [{"id": 7, "title": "Observed"}]})]
        check = {"coverage": {"expected": [{"source": "app__list", "keys": ["id"]}],
                              "actual": [{"source": "app__detail", "keys": ["id"], "fields": ["title"]}],
                              "relation": "nonempty_subset", "parent_at": 1}}
        focus = {"unbound_checks": {"A/1": [check]}, "check_fallback": {"A/1": "Parent failure was not established"},
                 "check_setup": {"A/1": {"parent_checks": [{"passed": None}]}}}
        lane = workflow.runner
        provider = Mock()
        provider.generate.return_value = (json.dumps({"action": "decide", "index": 1,
                                                     "reason": "The task relation still needs interpretation."}), 10, 2)
        lane.semantic_judge = SolJudge(provider)
        result = workflow.verify_defect(finding, focus, lane, workflow.current["A"], row("A", version="draft"),
                                        initial, observed, {}, self.root, {"reuse": False})
        self.assertEqual((result["verdict"], result["status"]), ("unresolved", "unbound_check"))
        supplied = result["judge_evidence"]
        self.assertEqual(supplied["mechanical_checks"][0]["outputs"][0]["line"], 3)
        self.assertTrue(supplied["mechanical_checks"][0]["passed"])
        self.assertEqual(supplied["candidate_windows"]["3"]["ref"], "r2")
        self.assertIn("parent_check_error", supplied["mechanical_check_context"])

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

    @patch("optimizer_batch_verify.trace_events")
    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    def test_semantic_recheck_accepts_observed_lines_without_rerunning_or_skipping_protection(self, sample, _, traces):
        self.initialize()
        w = self.workflow({"A": ["repeat rejected binding"]})
        receipt = {"event": "native_observation", "ref": "r1", "source": "app__apply", "scope": "observed write",
                   "count": 1, "value": {"item_id": 7}, "complete": True}
        traces.side_effect = lambda case: [] if case["version"] == "start" else [(4, receipt)]
        w.runner.semantic_judge = Mock()
        w.runner.semantic_judge.judge.side_effect = [
            {"index": 1, "reason": "Need the executed receipt"},
            {"index": 2, "reason": "The actual receipt has the correct ID", "witness_ref": "r1"},
        ]
        sample.return_value = ({"A": row("A", version="draft")}, {"A": {"reuse": False}})
        old = row("older", True)
        w.runner.retain.return_value = {"older": {**old, "status": "regression"}}
        replies = [
            {"action": "select", "categories": [{"name": "binding", "members": ["A/1"]}],
             "selected": "binding", "reason": "wrong ID", "reuse": "resolve from receipt",
             "criteria": {"A/1": "Observe the target ID in the executed receipt."}},
            {"action": "draft", "components": ["programs"], "edits": [
                {"resource": "programs.py", "old": "def identity(value):", "new": "# draft\ndef identity(value):"}]},
            {"action": "verify", "evidence": {"A/1": {"witness_ref": "r1", "candidate_lines": [4]}}},
        ]
        provider = Mock()
        provider.generate.side_effect = [(json.dumps(reply), 5, 2) for reply in replies]
        decision = run_phase(self.root, "b01", w.phase, w.parent, w.current, w.current, {},
                             {"older@1": old}, w.runner, provider, {"turns": 3}, workflow=w)
        directory = self.root / "rounds/b01/repair_1/draft_1"
        self.assertEqual(read(directory / "verification.json")["unresolved_findings"], ["A/1"])
        rechecked = read(directory / "recheck_03/verification.json")
        self.assertEqual(rechecked["rechecked_evidence"], {"A/1": [4]})
        self.assertEqual(rechecked["finding_verdicts"]["A/1"]["witness_line"], 4)
        self.assertEqual(rechecked["lost"], ["older@1"])
        self.assertEqual(decision["outcome"], "unchanged")
        evidence = json.loads(w.runner.semantic_judge.judge.call_args.args[0]["state"])
        self.assertEqual(evidence["requested_candidate_lines"], [4])
        self.assertEqual(evidence["selected_acceptance_criteria"], replies[0]["criteria"]["A/1"])
        sample.assert_called_once()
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
            bad, bad, bad,
        ]
        provider = Mock()
        provider.generate.side_effect = [(json.dumps(reply), 5, 2) for reply in replies]
        decision = run_phase(self.root, "b01", workflow.phase, workflow.parent, workflow.current, workflow.current,
                             {}, {}, workflow.runner, provider, {"turns": 25}, workflow=workflow)
        self.assertEqual(decision["reason"], "same draft and verification request already tried")
        self.assertEqual(decision["sol_usage"]["calls"], 5)
        last = provider.parameters.call_args_list[-1].args[1]
        self.assertEqual(last["requested_evidence"][-1]["read"], last["latest_verification"]["evidence_access"]["verification"])
        sample.assert_called_once()
        self.assertTrue((self.root / "rounds/b01/repair_1/repeated_check_04.json").is_file())

    @patch("optimizer_batch_verify.target_execution_feedback", return_value={})
    @patch("optimizer_batch_verify.sampled_rows")
    @patch("optimizer_batch_verify.trace_events")
    def test_bare_verify_uses_linked_call_once_and_repeated_malformed_evidence_reuses_the_error(self, traces, sample, _):
        self.initialize()
        call = {"event": "api", "app": "records", "api": "read", "arguments": {"id": 2}, "response": {"value": {"id": 2}}}
        parent_events = [(1, {"event": "native_feedback", "reason": "item binding rejected"})]
        traces.side_effect = lambda row: parent_events if row["version"] == "start" else [(7, call)]
        replay = {"parent_line": 1, "parent": {"event": "native_feedback"}, "candidate_steps": [],
                  "next_checkpoint": {"event": "call", "tool": "records__read", "arguments": {"id": 2}}}
        sample.return_value = ({"A": row("A", version="draft")}, {"A": {"reuse": False, "replay": replay}})
        bare, malformed = {"action": "verify"}, {"action": "verify", "evidence": "look at line seven"}
        for phase, actions in (("repair_1", [bare]), ("repair_2", [malformed,
                {"action": "verify", "evidence": "try that line again"}, {"action": "verify", "evidence": {"A/1": {"candidate_lines": [7]}}}])):
            w = self.workflow({"A": ["binding"]}, phase=phase)
            w.runner.semantic_judge = Mock()
            w.runner.semantic_judge.judge.side_effect = [{"index": 1, "reason": "need a reference"},
                                                        {"index": 2, "witness_line": 7, "reason": "ID in actual call"}]
            protected = row("older", True)
            w.runner.retain.return_value = {"older": {**protected, "status": "unchanged"}}
            replies = [{"action": "select", "categories": [{"name": "binding", "members": ["A/1"]}],
                        "selected": "binding", "reason": "wrong ID", "reuse": "bind current record"},
                       {"action": "draft", "components": ["programs"], "edits": [
                           {"resource": "programs.py", "old": "def identity(value):", "new": "# draft\ndef identity(value):"}]},
                       *actions]
            provider = Mock()
            provider.generate.side_effect = [(json.dumps(reply), 5, 2) for reply in replies]
            sample.reset_mock()
            result = run_phase(self.root, "b01", phase, "start", w.current, w.current, {}, {"older@1": protected},
                               w.runner, provider, {"turns": 25}, workflow=w)
            sample.assert_called_once()
            if phase == "repair_1":
                self.assertEqual(result["outcome"], "accepted")
                self.assertEqual(result["sol_usage"]["calls"], 3)
                w.runner.retain.assert_called_once()
                trial = read(self.root / "rounds/b01" / phase / "draft_1/recheck_03/verification.json")
                self.assertEqual(trial["rechecked_evidence"], {"A/1": [7]})
            else:
                self.assertEqual(result["sol_usage"]["calls"], 5)
                self.assertEqual(result["outcome"], "accepted")
                error = read(self.root / "rounds/b01" / phase / "repeated_check_04.json")["previous_result"]
                self.assertEqual(error["example"]["evidence"]["A/1"]["candidate_lines"], [7])
                self.assertEqual(w.runner.semantic_judge.judge.call_count, 2)
                w.runner.retain.assert_called_once()

    def test_old_task_sol_judgments_overlap_other_replays_in_an_independent_pool(self):
        runner = ServiceTrials(self.root, ARCHIVE, self.root / "services", semantic_judge=Mock())
        rows = {task: row(task, True) for task in ("A", "B", "C")}
        lane = Mock()
        ready = Barrier(2)
        judged = Event()

        def replay(_parent, _version, cases, _out):
            task, reference = next(iter(cases.items()))
            if task == "C":
                self.assertTrue(judged.wait(5))
                return {task: {**reference, "status": "unchanged"}}
            return {task: {**reference, "pending_judgment": True}}

        lane.replay_retention.side_effect = replay

        def judge(record, _judge, _out):
            ready.wait(timeout=5)
            judged.set()
            return {"task_id": record["task_id"], "status": "valid_alternative"}

        directory = self.root / "retention"
        with (patch.object(runner, "endpoints", return_value={"endpoint": (lane, 3)}),
              patch("optimizer_sol_judge.finish_retention_judgment", side_effect=judge)):
            outcomes = runner.retain("start", "draft", rows, directory)
        self.assertEqual({task: result["status"] for task, result in outcomes.items()},
                         {"A": "valid_alternative", "B": "valid_alternative", "C": "unchanged"})
        for task in ("A", "B"):
            self.assertEqual(read(directory / task / task / "local.json"), outcomes[task])

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_multi_cause_membership_uses_selected_groups_and_rejects_invalid_ids(self, _):
        w = self.workflow({"A": ["binding", "paging"], "B": ["binding"]})
        groups = [dict(name="binding", members=["B/1", "A/1"]), dict(name="paging", members=["A/2"])]
        msg = dict(categories=groups, selected="binding", reason="repeated binding", reuse="runtime field")
        self.assertEqual(w.select(msg)["targets"], ["A", "B"])
        for bad in (["A/1", "A/1", "B/1"], ["A/1", "C/1"]):
            with self.assertRaises(ValueError):
                w.select({**msg, "categories": [dict(name="binding", members=bad), groups[1]]})

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_only_unchanged_evidence_carries_its_group_and_sol_can_reassign_it(self, _):
        workflow = self.workflow({"A": ["binding", "paging"], "B": ["unrelated"]})
        f = workflow.findings
        previous = {"A": dict(folder="one", seed=1, version="start", findings=[f["A/1"], f["A/2"]]),
                    "B": dict(folder="two", seed=1, version="start", findings=[f["B/1"]])}
        current = {"A": {**previous["A"], "findings": [f["A/1"], dict(f["A/2"], cause="changed")]},
                   "B": {**previous["B"], "folder": "latest"}}
        previous_categories = [{"name": "binding", "members": ["A/1", "B/1"]},
                               {"name": "paging", "members": ["A/2"]}]
        workflow.carried_categories = carry_categories(previous, previous_categories, current)
        self.assertEqual(workflow.carried_categories, [{"name": "binding", "members": ["A/1"]}])
        msg = dict(reuse_categories=True, categories=[dict(name="other", members=["A/2", "B/1"])],
                   selected="binding", reason="observed", reuse="runtime arguments")
        self.assertEqual(workflow.select(msg)["members"], ["A/1"])
        msg.update(categories=[dict(name="other", members=["A/1", "A/2", "B/1"])], selected="other")
        self.assertEqual(workflow.select(msg)["categories"], msg["categories"])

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
    def test_ungrouped_repairs_remain_available_for_a_later_selection(self, _):
        current = {"A": row("A"), "B": row("B")}
        reviews = {task: {"findings": [{"id": f"{task}/1", "start": 1, "end": 1}]} for task in current}
        workflow = BatchWorkflow(self.root, "repair_1", "start", current, reviews, None)

        def proposal(task):
            return {"categories": [{"name": task, "members": [f"{task}/1"], "note": "local repair and check"}],
                    "selected": task, "reason": "observed defect", "reuse": "shared operation"}

        first = workflow.select(proposal("A"))
        self.assertEqual(first["targets"], ["A"])
        self.assertEqual(first["ungrouped_findings"], ["B/1"])
        self.assertEqual(first["categories"][0]["note"], "local repair and check")
        self.assertEqual(workflow.select(proposal("B"))["targets"], ["B"])
        self.assertEqual(set(workflow.findings), {"A/1", "B/1"})
        with self.assertRaisesRegex(ValueError, "Use each known finding at most once"):
            workflow.select(proposal("unknown"))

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
        current["costly_failure"] = {**row("costly_failure"), "total_tokens": 190}
        decision = run_phase(self.root, "b01", workflow.phase, "start", current, current, {}, {}, workflow.runner,
                             provider, {"turns": 2}, workflow=workflow)
        self.assertEqual(decision["sol_usage"]["calls"], 2)
        self.assertEqual(decision["focus"]["kind"], "saving")
        self.assertEqual([c.args[1]["stage_budget"]["turns_remaining"] for c in provider.parameters.call_args_list], [2, 1])
        selection, draft_turn = [call.args[1] for call in provider.parameters.call_args_list]
        self.assertEqual(selection["batch_costs"], {"successful": {"tasks": 1, "online_tokens": 10}})
        self.assertNotIn("costly_failure", json.dumps([selection, draft_turn]))
        self.assertNotIn("batch_costs", draft_turn)

    @patch("optimizer_batch_verify.trace_events", return_value=[])
    def test_enforced_merge_slot_rejects_saving_and_distinguishes_refreshed_findings(self, _):
        budget = dict(stage="efficiency", category_number=1, max_categories=3, turns_remaining=25,
                      required_kind="consolidation", previous_categories=[])
        w = self.workflow({"A": ["repeated rule", "paid finish"]}, phase="efficiency", stage_budget=budget)
        w.findings["A/1"]["kind"] = "consolidation"
        groups = [dict(name="share", members=["A/1"]), dict(name="save", members=["A/2"])]
        msg = dict(categories=groups, selected="share", reason="same code", reuse="common rule",
                   merge=dict(resource="state.py", retired="fixed_rule", shared="generic_rule"))
        with self.assertRaisesRegex(ValueError, "requires consolidation"):
            w.select({**msg, "selected": "save"})
        focus = w.select(msg)
        budget["previous_categories"].append({**focus, "outcome": "deferred"})
        self.assertFalse(w.has_untried_opportunity())
        with self.assertRaisesRegex(ValueError, "already selected"):
            w.select(msg)
        # A new trace can reuse a finding ID for a different specialization.
        w.current["A"]["version"] = "next"
        self.assertTrue(w.has_untried_opportunity())
        with self.assertRaisesRegex(ValueError, "branch was already selected"):
            w.select(msg)
        self.assertEqual(w.select({**msg, "merge": {**msg["merge"], "retired": "second_rule"}})["kind"], "consolidation")

    def test_empty_merge_slots_continue_to_saving_without_exposing_failed_runs(self):
        plan = self.initialize()
        task, failed = plan["batches"][0][:2]
        plan["batches"] = [[task, failed]]
        runner = Mock()
        runner.run.return_value = {task: row(task, True), failed: row(failed)}
        finding = dict(id=task + "/1", kind="saving", start=1, end=1, cause="paid finish", expected="same finish")
        review = dict(findings=[finding], calls_outside_budget=1, input_tokens=1, output_tokens=1)
        provider = Mock()
        provider.generate.side_effect = [
            (json.dumps({"action": "select", "selected": "finish", "categories": [{"name": "finish", "members": [finding["id"]]}],
                         "reason": "paid finish", "reuse": "executor",
                         "reads": [{"origin": origin, "task": failed, "lines": 1} for origin in ("current", "initial", "history")]}), 1, 1),
            (json.dumps({"action": "skip", "reason": "no supported edit"}), 1, 1)]
        with patch("optimizer_review.review_all", side_effect=lambda r,b,p,*a,**k: {task:review} if p.startswith("efficiency") else {}), \
             patch("optimizer_batch_verify.trace_events", return_value=[]):
            train_batches(self.root, plan, runner, provider)
        end = read(self.root / "rounds/b01/completed.json")["phases"][-3:]
        self.assertEqual([(p["assigned_kind"], p["sol_usage"]["calls"]) for p in end],
                         [("consolidation", 0), ("consolidation", 0), ("saving", 2)])
        select, draft = [c.args[1] for c in provider.parameters.call_args_list]
        self.assertNotIn(failed, json.dumps(select))
        self.assertTrue(all("error" in v and "excerpt" not in v for v in draft["requested_evidence"]))

    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_review.review_all")
    def test_failed_merges_retry_before_saving_from_the_configured_batch(self, review, phase):
        plan = self.initialize()
        plan["batches"] = [tasks[:1] for tasks in plan["batches"][:3]]
        plan["merge_retry_first_batch"] = 3
        runner = Mock()
        runner.run.side_effect = lambda version, tasks, *args: {task: row(task, True, version) for task in tasks}

        def opportunities(root, batch, stage, version, current, *args, **kwargs):
            if not stage.startswith("efficiency"):
                return {}
            task = next(iter(current))
            kinds = ["consolidation"] * 4 + ["saving"]
            findings = [dict(id=f"{task}/{n}", kind=kind, cause=f"opportunity {n}", start=n, end=n)
                        for n, kind in enumerate(kinds, 1)]
            return {task: dict(findings=findings, calls_outside_budget=0, input_tokens=0, output_tokens=0)}

        def decide(root, batch, stage, parent, current, initial, history, protected, runner, provider,
                   limits, earlier, *, workflow):
            decision = dict(parent=parent, version=parent, outcome="unchanged", reason="skip",
                            focus=None, confirmed={}, sol_usage={"calls": 0})
            if workflow.efficiency and workflow.has_untried_opportunity():
                tried = [site for previous in workflow.stage_budget["previous_categories"]
                         for site in previous.get("member_sites", [])]
                kind = workflow.required_kind
                finding = next(f for f in workflow.findings.values()
                               if f["kind"] == kind and workflow.opportunity_site(f) not in tried)
                decision["focus"] = dict(focus=finding["cause"], kind=kind, members=[finding["id"]],
                                         member_sites=[workflow.opportunity_site(finding)])
                decision["sol_usage"]["calls"] = min(limits["turns"], 2 if kind == "saving" else 10)
            return decision

        review.side_effect = opportunities
        phase.side_effect = decide
        train_batches(self.root, plan, runner, None)
        old = [("consolidation", 10), ("consolidation", 10), ("saving", 2), ("consolidation", 8)]
        new = [("consolidation", 10), ("consolidation", 10), ("consolidation", 6),
               ("consolidation", 2), ("saving", 2)]
        for batch, expected in (("b01", old), ("b02", old), ("b03", new)):
            stages = read(self.root / "rounds" / batch / "completed.json")["phases"]
            actual = [(p["assigned_kind"], p["sol_usage"]["calls"]) for p in stages if "assigned_kind" in p]
            self.assertEqual(actual, expected)

    def test_incoming_feedback_attributes_only_a_confirmed_prefix_and_an_executed_consumer(self):
        from optimizer_incoming import compare_incoming

        operation = {"event": "native_operation", "tool": "app__write", "sources": {"r2": "values"}}
        call = {"event": "api", "app": "app", "api": "write", "arguments": {"value": 2},
                "response": {"api_calls": 1, "value": "ok"}}
        records = list(enumerate([model(5), {"event": "jev_choice", "selected": "program"},
                {"event": "program_run", "program": "project", "output": "r2", "arguments": {"ref": "r1"}},
                operation, call, {"event": "execution_error", "error": "later obstacle"}], 1))
        parent = {"reuse": False, "line": 1, "replay": {"parent": {"event": "decide"}}, "reason": "different"}
        full = {"reuse": True, "reason": "identical"}
        changed = compare_incoming(parent, full, records, False)
        self.assertEqual(changed["whole_task_from_recording"], {"parent": None, "child": False})
        self.assertEqual(changed["actual_call"]["line"], 5)
        self.assertEqual(changed["program"]["observed_use"]["line"], 4)
        self.assertEqual(changed["incoming_trace_feedback"]["line"], 6)
        partial = compare_incoming(parent, {**parent, "line": 5}, records, False)
        self.assertFalse(partial["incoming_delivery"]["child_matched_to_end"])
        self.assertEqual(partial["whole_task_from_recording"], {"parent": None, "child": None})
        self.assertNotIn("actual_call", partial)
        self.assertNotIn("observed_use", partial["program"])
        self.assertEqual(compare_incoming(parent, parent, records, False)["status"], "not_attributable")
        self.assertEqual(compare_incoming({**parent, "replay": None}, full, records, False)["status"], "not_attributable")
        self.assertEqual(compare_incoming(full, full, records, False)["status"], "identical_recorded_path")

    def test_old_local_fix_is_evidence_for_new_findings_and_cross_task_examples_stay_outside_targets(self):
        from optimizer_repair_history import previous_repairs, record_review, repair_outcomes, repair_selection
        tasks = ("contact_1", "song_1", "sms_1")
        w = self.workflow({t: ["unfulfilled requirement"] for t in tasks})
        reviews = {t: {"findings": [{**w.findings[t+"/1"], "operation": "directed difference" if t != "sms_1" else "send",
                    "consumer": "write outstanding objects"}], "delivery": {"remaining": t}} for t in tasks}
        v = {"finding_verdicts": {"contact_1/old": {"verdict": "resolved", "witness_line": 4}}}
        f = {"contact_1/old": {"task": "contact_1", "expected": "obtain both lists", "start": 1, "end": 2}}
        old = repair_outcomes({"outcome": "accepted", "focus": {"members": list(f), "targets": ["contact_1"]}}, v, w.current, f)
        prior = previous_repairs([{"batch": "b01", "phase": "repair_1", "focus": "read",
             "version": "previous", "targets": ["contact_1"], "outcome": "accepted", "repair_outcomes": old},
             {"batch": "b01", "phase": "repair_1_category_2", "focus": "send", "version": "previous",
              "targets": ["sms_1"], "outcome": "unchanged"}], "b01")
        historical = record_review("b00", "repair_1", "collection_1", row("collection_1"), reviews["song_1"])
        w.repair_history = {"collection_1": historical}
        panel = repair_selection(reviews, w.current, prior, w.repair_history, {}, [])
        w.repair_selection = panel
        self.assertEqual([panel["current_failures"][t]["selection"] for t in tasks], [
            "locally_repaired_still_failed", "not_selected_in_this_batch", "previously_deferred"])
        item = panel["current_failures"]["contact_1"]
        self.assertEqual(item["current_findings"], ["contact_1/1"])
        self.assertEqual(item["previous_attempts"][0]["selected_steps"][0]["witness_line"], 4)
        self.assertIs(item["previous_attempts"][0]["official_after"], False)
        self.assertEqual(item["delivery"], {"remaining": "contact_1"})
        self.assertEqual(panel["shared_operations"]["directed difference"]["scenarios"], 3)
        groups = [{"name": t, "members": [t + "/1"]} for t in tasks]
        with patch("optimizer_batch_verify.trace_events", return_value=[]):
            focus = w.select(dict(categories=groups, selected="contact_1", reason="observed inputs", reuse="runtime key"))
        self.assertEqual(focus["targets"], ["contact_1"])
        self.assertEqual({p["read"].get("task") or p["case"] for p in focus["design_comparisons"]},
                         {"song_1", historical["case"]})
        reviews["song_1"]["findings"][0]["operation"] = "Left set difference by identity."
        reviews["contact_1"]["findings"][0]["operation"] = "Directional set difference by identity"
        panel = repair_selection(reviews, w.current, prior, {}, {}, [])
        peer = panel["related_wording"]["directional set difference by identity"][0]
        self.assertEqual(peer["current_findings"], ["song_1/1"])
        self.assertFalse(panel["shared_operations"])

    def test_delivery_counts_only_effects_backed_by_successful_calls(self):
        from optimizer_tools import execution_highlights
        tool = "app__send"
        call = {"event": "api", "app": "app", "api": "send", "arguments": {"id": 6}}
        op = {"event": "native_operation", "tool": tool, "arguments": [{"id": 6}]}
        effect = {"event": "native_effect", "tool": tool}
        data = [op, {**call, "response": {"api_calls": 0, "value": "Task API budget exhausted"}}, effect,
                op, {**call, "response": {"api_calls": 1, "error": "rejected", "value": None}}, effect,
                op, {**call, "response": {"api_calls": 1, "value": {"message": "sent"}}}, effect, effect,
                {**op, "tool": "supervisor__complete_task"}]
        _, facts = execution_highlights(None, events=enumerate(data, 1))
        self.assertEqual(facts["confirmed_writes_by_tool"], {tool: {"effects": 1, "first_line": 9, "last_line": 9}})
        self.assertIn("submission", facts)
        self.assertNotIn("actual_submission", facts)

    def test_independent_verifier_can_read_an_entire_nested_value_and_next_rows(self):
        from optimizer_evidence import ExecutionEvidence
        from optimizer_sol_judge import trace_reader
        rows = [{"ids": list(range(6000))}] + [{"ids": [i]} for i in range(24)]
        event = dict(event="native_observation", ref="r3", source="app__list", value=rows, count=25, complete=True)
        index = ExecutionEvidence([(3, event)])
        lookup = trace_reader(index, index)
        page = lookup("candidate", ref="r3", fields=["ids"])
        next_rows = page["next_rows"]
        value = page["text"]
        while "next_read" in page:
            page = lookup(**page["next_read"])
            value += page["text"]
        self.assertEqual(json.loads(value), rows[:24])
        self.assertEqual(lookup(**next_rows)["rows"], rows[24:])

    @patch("optimizer_incoming.incoming_feedback")
    @patch("optimizer_review.review_all", return_value={})
    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_batches.refresh")
    def test_next_batch_uses_its_original_sample_for_repair_feedback_only(self, refresh_rows, phase, _, incoming):
        plan = self.initialize()
        plan["batches"] = [tasks[:2] for tasks in plan["batches"][:2]]
        runner = Mock()
        runner.run.side_effect = lambda v, tasks, seed, out: {t: row(t, i == 0, v) for i, t in enumerate(tasks)}
        incoming.return_value = {"patches": [{"version": "prior_update"}]}
        def decide(root, batch, stage, parent, current, initial, *args, workflow):
            self.assertEqual(workflow.incoming_feedback, incoming.return_value if batch == "b02" and
                             stage.startswith("repair") else (None if stage.startswith("efficiency") else {}))
            adopted = (batch, stage) == ("b01", "repair_1")
            return {"parent": parent, "version": "prior_update" if adopted else parent,
                    "focus": None, "outcome": "accepted" if adopted else "unchanged", "confirmed": {},
                    "reason": "example", "components": [], "sol_usage": {"calls": 0}}
        phase.side_effect = decide
        refresh_rows.side_effect = lambda root, runner, rows, decision, out: (rows, {"counts": {}})
        train_batches(self.root, plan, runner, None)
        incoming.assert_called_once()
        _, _, observed, earlier, directory = incoming.call_args.args
        self.assertEqual(observed, read(self.root / "rounds/b02/initial/rows.json"))
        self.assertEqual({r["version"] for r in observed.values()}, {"prior_update"})
        self.assertEqual({p["batch"] for p in earlier}, {"b01"})
        self.assertEqual(directory, self.root / "rounds/b02/initial")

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
        self.assertEqual(feedback["finding_verdicts"]["A/1"]["observed"], proof["observed"])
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

    def test_efficiency_reuses_success_facts_and_revisits_changed_components(self):
        task = self.initialize()["batches"][0][0]
        folder = self.root / "recording" / task
        folder.mkdir(parents=True)
        trace = [dict(event="task", task_id=task), model(8), effect("read"), dict(event="summary", success=True)]
        (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, trace)), encoding="utf8")
        current = {task: {**row(task, True), "folder": str(folder)}}
        provider = Mock()
        provider.parameters.side_effect = lambda _, data: data
        opportunity = dict(kind="saving", start=2, end=2, after=0, through=3,
                           cause="model after read", expected="same result", reuse="existing program")
        provider.generate.side_effect = [
            (json.dumps({"action": "review", "findings": [opportunity]}), 5, 1),
            (json.dumps({"action": "review", "revisions": {}}), 2, 1)]
        stages = self.root / "rounds/b01"
        initial = review_all(self.root, "b01", "efficiency", "start", current, provider)
        save(stages / "efficiency/reviewed.json", initial)
        versions = self.root / "versions"
        shutil.copytree(versions / "start", versions / "moved")
        state = versions / "moved/state.py"
        state.write_text("\n" + state.read_text(encoding="utf8"), encoding="utf8")
        unchanged = review_all(self.root, "b01", "efficiency_category_2", "moved", current, provider,
                               previous_stage="efficiency")
        self.assertEqual(unchanged[task]["calls_outside_budget"], 0)
        self.assertEqual(unchanged[task]["catalogue_version"], "moved")
        save(stages / "efficiency_category_2/reviewed.json", unchanged)
        shutil.copytree(versions / "moved", versions / "changed")
        state = versions / "changed/state.py"
        state.write_text(state.read_text(encoding="utf8") + "\ndef example_scope():\n    return 3\n", encoding="utf8")
        next_review = review_all(self.root, "b01", "efficiency_category_3", "changed", current, provider,
                                 previous_stage="efficiency_category_2")
        data = provider.parameters.call_args.args[1]
        self.assertNotIn("timeline", data)
        self.assertEqual(data["component_changes"], {"resources": ["state.py"], "symbols": {"state.py": ["example_scope"]}})
        changed_code = data["shared_source_changes"]["state.py"]
        self.assertIn("+def example_scope():", changed_code["excerpt"])
        self.assertEqual(changed_code["request"], {"index": "source_changes", "resource": "state.py"})
        self.assertIn("return 3", changed_code["current_definitions"]["example_scope"]["excerpt"])
        self.assertIn(3, data["cost_anchors"])
        self.assertEqual(next_review[task]["findings"], initial[task]["findings"])
        self.assertEqual(next_review[task]["reused_recording_evidence"], "efficiency_category_2")
        self.assertEqual(next_review[task]["reused_opportunities"], 1)
        self.assertEqual(provider.generate.call_count, 2)

    def test_efficiency_review_keeps_unchanged_ids_when_one_opportunity_changes(self):
        previous = {"findings": [{"id": "case/1", "cause": "fixed"},
                                 {"id": "case/3", "cause": "stays"},
                                 {"id": "case/7", "cause": "outdated"}]}
        review = {"revisions": {"case/1": None, "case/7": {"cause": "updated"}},
                  "findings": [{"cause": "new"}]}
        findings, _, kept = reviewed_findings("case", review, previous)
        self.assertEqual(findings, [{"id": "case/3", "cause": "stays"}, {"id": "case/7", "cause": "updated"},
                                    {"id": "case/8", "cause": "new"}])
        self.assertEqual(kept, 1)
        with self.assertRaises(ValueError):
            reviewed_findings("case", review, None)

    def test_shared_efficiency_source_diff_can_be_paged(self):
        change = "some old source\n" * 1000
        origins = {"source_changes": {"state.py": change}}
        first = excerpt({"index": "source_changes", "resource": "state.py"}, self.root, origins)
        second = excerpt(first["next_read"], self.root, origins)
        self.assertEqual(first["excerpt"] + second["excerpt"], change)

    @patch("optimizer_impact.version_stream")
    @patch("optimizer_impact.impact_case")
    def test_preview_returns_batchwide_scope_and_reuses_parent_replay_in_formal_trial(self, replay, _):
        rows = {t: {**row(t), "folder": str(self.root / "initial" / t)} for t in ("A", "B", "C")}
        for task in ("A", "B"):
            folder = Path(rows[task]["folder"])
            folder.mkdir(parents=True)
            (folder / "trace.jsonl").touch()
        runner = Mock()
        runner.archive = self.root
        save(self.root / "offline/public_functions.json", [])
        previous = {**rows["B"], "folder": "old draft", "version": "draft1", "success": True}
        replay.side_effect = lambda stream, case, functions: (
            {"reuse": True, "checkpoints": 6} if case["task_id"] == "A" or case["version"] == "draft1"
            else {"reuse": False, "reason": "different request or observable effect", "line": 9,
                  "recorded": "decide", "candidate": "decide", "replay": {"parent_line": 9}})
        path = self.root / "rounds/b01/repair_1/draft_2"
        origins = {"trial_files": {}}
        preview = saved_preview(self.root, path / "preview.json", runner, "start", "draft2",
                                {"edits": []}, origins, current=rows)
        result = preview["batch_impact"]
        self.assertEqual((result["unchanged"], result["diverged"], result["unverified"]), (["A"], ["B"], ["C"]))
        self.assertEqual(json.loads(excerpt(result["read"], self.root, origins)["excerpt"])["B"]["line"], 9)
        parent_impacts = read(path / "preview_impact/impact.json")
        candidates, proof = sampled_rows(self.root, runner, "draft2", rows, ["A", "B"], path / "targets",
                                         previous={"B": previous}, parent_impacts=parent_impacts)
        self.assertEqual([c.args[1]["version"] for c in replay.call_args_list], ["start", "start", "draft1"])
        self.assertEqual(candidates, {"A": rows["A"], "B": previous})
        self.assertEqual(proof["B"]["first_parent_difference"], parent_impacts["B"])
        runner.run.assert_not_called()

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

    @patch("optimizer_impact.version_stream")
    @patch("optimizer_impact.impact_case")
    def test_fresh_suffix_uses_the_longest_compatible_trial_prefix(self, replay, _):
        original = {"A": row("A"), "B": row("B"), "C": row("C")}
        previous = {t: {**original[t], "folder": "previous-" + t} for t in original}
        previous["C"]["seed"] = 2
        replay.side_effect = lambda stream, case, functions: {
            "reuse": False, "matched_model_calls": 7 if case["folder"] == "previous-A" else 2}
        runner = Mock()
        runner.archive = self.root / "archive"
        save(runner.archive / "offline/public_functions.json", [])
        runner.run.return_value = {t: row(t, version="draft2") for t in original}
        _, impact = sampled_rows(self.root, runner, "draft2", original, original, self.root / "trial",
                                previous=previous)
        self.assertEqual(impact["A"]["prefix_model_calls"], 7)
        self.assertEqual(runner.run.call_args.kwargs["prefix_references"],
                         {"A": previous["A"], "B": original["B"], "C": original["C"]})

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
        plan["limits"].pop("repair_3")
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
        usage = {"repair_1": 10, "repair_1_category_2": 7, "repair_1_category_3": 4, "repair_2": 10, "efficiency": 4,
                 "efficiency_category_2": 9, "efficiency_category_3": 6}

        def decide(root, batch, stage, parent, current, initial, history, protected, runner, provider,
                   limits, earlier, *, workflow):
            calls.append((stage, parent, limits["turns"]))
            if stage == "repair_1_category_2":
                self.assertTrue(current[tasks[0]]["success"])
                self.assertIn(f"{tasks[0]}@1", protected)
                self.assertEqual(workflow.stage_budget["previous_categories"][0]["focus"], "repair_1")
            if stage == "repair_1_category_3":
                self.assertTrue(current[tasks[1]]["success"])
                self.assertEqual(workflow.stage_budget["max_categories"], 3)
                self.assertEqual([item["focus"] for item in workflow.stage_budget["previous_categories"]],
                                 ["repair_1", "repair_1_category_2"])
            if stage == "repair_3":
                self.assertTrue(all(current[t]["success"] for t in tasks))
                return dict(parent=parent, version=parent, outcome="unchanged", reason="no eligible current tasks",
                            focus=None, confirmed={}, sol_usage={"calls": 0})
            if stage == "efficiency_category_2":
                self.assertTrue(workflow.efficiency)
                self.assertEqual(workflow.stage_budget["previous_categories"][0]["kind"], "consolidation")
                self.assertTrue(current[tasks[0]]["success"])
                self.assertIn(f"{tasks[0]}@1", protected)
            if stage == "efficiency_category_3":
                self.assertEqual(workflow.stage_budget["max_categories"], 3)
                self.assertEqual([item["kind"] for item in workflow.stage_budget["previous_categories"]],
                                 ["consolidation", "consolidation"])
            focus = {"focus": stage, "evidence": "observed", "reuse": "program", "members": [tasks[0]+"/1"]}
            if workflow.efficiency:
                focus["kind"] = workflow.required_kind
            return dict(parent=parent, version=f"{batch}_{stage}_1", outcome="accepted", reason="verified",
                        focus=focus, components=["candidates", "programs"], confirmed={},
                        sol_usage={"calls": usage[stage]})

        def refresh_rows(root, runner, current, decision, out):
            target = {"repair_1": tasks[0], "repair_1_category_2": tasks[1], "repair_2": tasks[2]}.get(out.name)
            return ({t: {**r, "success": r["success"] or t == target} for t, r in current.items()}, {"counts": {}})

        phase.side_effect = decide
        refreshed.side_effect = refresh_rows
        self.assertEqual(train_batches(self.root, plan, runner, None), ["b01_efficiency_category_3_1"])
        self.assertEqual(calls, [("repair_1", "start", 10),
                                 ("repair_1_category_2", "b01_repair_1_1", 10),
                                 ("repair_1_category_3", "b01_repair_1_category_2_1", 10),
                                 ("repair_2", "b01_repair_1_category_3_1", 10),
                                 ("repair_3", "b01_repair_2_1", 10),
                                 ("efficiency", "b01_repair_2_1", 10),
                                 ("efficiency_category_2", "b01_efficiency_1", 10),
                                 ("efficiency_category_3", "b01_efficiency_category_2_1", 10)])
        self.assertEqual([c.kwargs["previous_stage"] for c in review.call_args_list[:5]],
                         [None, "repair_1", "repair_1_category_2", "repair_1_category_3", "repair_2"])
        phases = read(self.root / "rounds/b01/completed.json")["phases"]
        self.assertEqual([(p["repair_stage"], p["category_number"], p["repair_turns_remaining"]) for p in phases[:5]],
                         [("repair_1", 1, 20), ("repair_1", 2, 13), ("repair_1", 3, 9), ("repair_2", 1, 20),
                          ("repair_3", 1, 30)])
        self.assertEqual([(p["focus_kind"], p["efficiency_turns_remaining"]) for p in phases[5:]],
                         [("consolidation", 26), ("consolidation", 17), ("saving", 11)])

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
            "repair_1", "repair_1_category_2", "repair_2", "repair_2_category_2", "repair_2_category_3",
            "repair_3", "repair_3_category_2", "repair_3_category_3", "efficiency",
        ])
        self.assertEqual(phase.call_args_list[2].args[3], "b01_repair_1_category_2_1")
        self.assertEqual(phase.call_args_list[5].args[3], "b01_repair_2_category_3_1")
        self.assertEqual(phase.call_args_list[-1].args[3], "b01_repair_3_category_3_1")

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
        self.assertEqual(calls[:3], [("repair_1", 10), ("repair_1_category_2", 10), ("repair_2", 10)])

    @patch("optimizer_review.review_all", return_value={})
    @patch("optimizer_campaign.run_phase")
    @patch("optimizer_batches.refresh")
    def test_third_attempt_at_its_cap_leaves_turns_for_a_fourth_repair(self, refreshed, phase, _):
        plan = self.initialize()
        tasks = plan["batches"][0][:5]
        plan["batches"] = [tasks]
        runner = Mock()
        runner.run.side_effect = lambda version, tasks, seed, out: {t: row(t, version=version) for t in tasks}
        attempts = dict(zip(("repair_1", "repair_1_category_2", "repair_1_category_3", "repair_1_category_4"),
                            (5, 8, 10, 4)))
        groups = [{"name": task, "members": [task + "/1"]} for task in tasks]
        calls = []

        def decide(root, batch, stage, parent, current, initial, history, protected, runner, provider,
                   limits, earlier, *, workflow):
            decision = dict(parent=parent, version=parent, outcome="unchanged", reason="no further repair",
                            focus=None, components=[], confirmed={}, sol_usage={"calls": 0})
            if stage in attempts:
                budget = workflow.stage_budget
                calls.append((stage, limits["turns"], budget["accepted_categories"]))
                group = groups[budget["category_number"] - 1]
                decision.update(focus={"focus": group["name"], "members": group["members"], "categories": groups},
                                sol_usage={"calls": attempts[stage]})
                if stage == "repair_1_category_3":
                    decision["reason"] = "Sol turn allowance exhausted"
                else:
                    decision.update(outcome="accepted", reason="verified", version=f"{batch}_{stage}_1")
                if stage == "repair_1_category_4":
                    self.assertEqual(budget["turns_remaining"], 7)
                    self.assertEqual(budget["previous_categories"][-1]["outcome"], "deferred")
                    self.assertEqual(parent, "b01_repair_1_category_2_1")
            return decision

        refreshed.side_effect = lambda root, runner, current, decision, out: (current, {"counts": {}})
        phase.side_effect = decide
        train_batches(self.root, plan, runner, None)
        self.assertEqual(calls, [("repair_1", 10, 0), ("repair_1_category_2", 10, 1),
                                 ("repair_1_category_3", 10, 2), ("repair_1_category_4", 7, 2)])
        self.assertNotIn("repair_1_category_5", [call.args[2] for call in phase.call_args_list])
        self.assertEqual(read(self.root / "rounds/b01/repair_1_category_4/summary.json")["repair_turns_remaining"], 3)

    def test_progress_reports_a_fourth_attempt_in_the_right_stage(self):
        from launch_experiment import progress

        batch = self.root / "rounds/b01"
        save(batch / "repair_1_category_4/turn_01.json", {})
        save(batch / "repair_1_category_3/turn_01.json", {})
        plan = {"batches": [["example"]]}
        self.assertEqual(progress(self.root, plan)["phase"], "repair_1_category_4")
        save(batch / "repair_2/turn_01.json", {})
        self.assertEqual(progress(self.root, plan)["phase"], "repair_2")
        save(batch / "repair_3_category_2/turn_01.json", {})
        self.assertEqual(progress(self.root, plan)["phase"], "repair_3_category_2")
        save(batch / "efficiency/turn_01.json", {})
        self.assertEqual(progress(self.root, plan)["phase"], "efficiency")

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
