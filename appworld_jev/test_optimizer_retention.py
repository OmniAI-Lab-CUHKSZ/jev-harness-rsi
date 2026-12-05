import json
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from optimizer_retention import compare_case, cursor, previous_judgments, version_stream, version_worker
from optimizer_replay import PrefixModel
from optimizer_sol import save
from optimizer_sol_judge import finish_retention_judgment
from optimizer_tools import ARCHIVE, read


START = {"event": "task", "task_id": "demo", "seed": 7, "supervisor": {}, "datetime": "2026-01-01",
         "instruction": "Read one qualifying record."}
SETTINGS = ["Jev", {"max_model_calls": 40, "api_budget": 300}]


@contextmanager
def scripted(frames, job):
    replies = iter(frames)
    yield next(replies), lambda value: next(replies)


def fail_on_suffix(*args, **kwargs):
    raise AssertionError("Unexpected suffix execution or external call")


def request(options):
    return "decide", {"state": "the public records", "options": options}, None


def action(value):
    return "native_operation", {"tool": "read", "arguments": [{"id": value}]}, None


def worker_with_controller_state(pipe, directory, archive, returns, watch):
    import state

    assert not hasattr(state, "REPLAY_FIXTURE_VERSION")
    version_worker(pipe, directory, archive, returns, watch)


class LocalRetentionTests(unittest.TestCase):
    def test_prefix_reuse_stops_on_a_typed_receipt_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            original = {"event": "native_observation", "value": {"id": 1}}
            decision = {"event": "model", "operation": "decide", "request": {"question": "which?"},
                        "response": {"index": 0, "input_tokens": 10, "output_tokens": 2, "readout_tokens": 1}}
            trace.write_text("\n".join(map(json.dumps, [decision, original, decision])), encoding="utf8")
            live = Mock()
            live.request.return_value = {"index": 1}
            replay = PrefixModel(live, trace)
            replay.executor = SimpleNamespace(trace=SimpleNamespace(events=[]))
            self.assertEqual(replay.request("decide", question="which?"), decision["response"])
            replay.executor.trace.events.extend([decision, {**original, "value": {"id": True}}])
            self.assertEqual(replay.request("decide", question="which?"), {"index": 1})
            live.request.assert_called_once_with("decide", question="which?")
            self.assertEqual(replay.summary(), {"reused_model_calls": 1, "live_model_calls": 1,
                                                "reused_model_tokens": 13, "first_change": "changed native_observation at trace line 2"})

    def test_spawned_replay_loads_the_requested_versions_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "state.py").write_text("REPLAY_FIXTURE_VERSION = True\n", encoding="utf8")
            (root / "semantic_harness.py").write_text(
                "from state import REPLAY_FIXTURE_VERSION\n"
                "class SemanticReceiptHarness:\n"
                "    def __init__(self, *channels, **settings):\n"
                "        self.done = REPLAY_FIXTURE_VERSION\n"
                "    def run(self, *args, **kwargs):\n"
                "        pass\n",
                encoding="utf8",
            )
            save(root / "catalog.json", {"programs": {}, "skills": {}})
            save(root / "returns.json", {})
            with patch("optimizer_retention.version_worker", worker_with_controller_state):
                with version_stream(root, ARCHIVE, root / "returns.json") as stream:
                    with cursor(stream, ({"task_id": "demo"}, 7, {}, False)) as (result, _):
                        self.assertEqual(result[:2], ("end", {"done": True}))

    def test_reordered_menu_and_alternative_are_checked_at_one_step(self):
        old = request(["one", "two"])
        new = request(["two", "one"])
        events = [START, dict(event="model", operation=old[0], request=old[1], response={"index": 0})]
        for value, judge, expected in [(1, None, "same_effect"), (2, 0, "valid_alternative"),
                                       (2, 1, "regression"), (2, 2, "undetermined")]:
            with self.subTest(expected=expected):
                replies = iter([{"index": 1 if value == 1 else 0}] + ([{"index": judge}] if judge is not None else []))
                # Each stream ends at its first concrete binding. Any additional advance fails.
                streams = ([old, action(1)], [new, action(value)])
                with patch("optimizer_retention.cursor", scripted):
                    result = compare_case(streams, events, SETTINGS, [], lambda *a, **kw: next(replies), fail_on_suffix)
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["candidate_selections"], 1)
                self.assertEqual(result["local_judgments"], int(judge is not None))
                self.assertEqual(result["first_change"]["reference_line"], 2)

    def test_comparison_uses_immediate_parent_when_it_differs_from_archived_version(self):
        earlier = request(["one", "two"])
        shared = request(["two", "one"])
        events = [START, dict(event="model", operation=earlier[0], request=earlier[1], response={"index": 0})]
        streams = ([shared, action(1)], [shared, action(2)])
        with patch("optimizer_retention.cursor", scripted):
            replies = iter([{"index": 1}, {"index": 1}])
            result = compare_case(streams, events, SETTINGS, [], lambda *a, **kw: next(replies), fail_on_suffix)
        self.assertEqual(result["status"], "regression")
        self.assertEqual(result["shared_model_calls"], 1)
        self.assertEqual(result["first_change"]["parent"], "native_operation")

    def test_shared_incomplete_end_records_its_cause_without_a_divergence(self):
        old = request(["one", "two"])
        changed = request(["one", "other"])
        events = [START, dict(event="model", operation=old[0], request=old[1], response={"index": 0})]
        error = {"error": "BudgetExhausted: Model call budget exhausted"}
        steps = [changed, ("execution_error", error, None), ("end", {"done": False}, None)]
        model = Mock(return_value={"index": 1})
        with patch("optimizer_retention.cursor", scripted):
            result = compare_case((steps, steps), events, SETTINGS, [], model, fail_on_suffix, defer_judgment=True)
        self.assertEqual(result["status"], "undetermined")
        self.assertIsNone(result["first_change"])
        self.assertNotIn("pending_judgment", result)
        self.assertEqual(result["shared_end"], {"done": False})
        self.assertEqual(result["last_execution_error"], {"checkpoint": 2, **error})
        model.assert_called_once_with("decide", **changed[1])

    def test_sol_can_judge_the_observed_divergence_after_jev_selects(self):
        old, new = request(["one", "two"]), request(["two", "one"])
        events = [START, dict(event="model", operation=old[0], request=old[1], response={"index": 0})]
        model = Mock(return_value={"index": 0})
        with patch("optimizer_retention.cursor", scripted), tempfile.TemporaryDirectory() as directory:
            pending = compare_case(([old, action(1)], [new, action(2)]), events, SETTINGS, [], model, fail_on_suffix,
                                   defer_judgment=True)
            self.assertEqual((pending["candidate_selections"], pending["local_judgments"]), (1, 0))
            self.assertEqual(pending["pending_judgment"]["evidence"]["draft"][1]["arguments"], [{"id": 2}])
            model.assert_called_once_with("decide", **new[1])
            judge = Mock()
            judge.judge.return_value = {"index": 1, "reason": "The new binding uses the wrong id"}
            result = finish_retention_judgment(pending, judge, Path(directory))
            self.assertEqual((result["status"], result["local_judgments"]), ("regression", 1))
            self.assertNotIn("pending_judgment", result)

    def test_program_regression_is_reviewed_at_the_first_difference(self):
        failure = ("execution_error", {"error": "Selected file could not be opened."}, None)
        with patch("optimizer_retention.cursor", scripted):
            result = compare_case(([action(1)], [failure]), [START], SETTINGS, [], fail_on_suffix, fail_on_suffix)
            pending = compare_case(([action(1)], [failure]), [START], SETTINGS, [], fail_on_suffix, fail_on_suffix,
                                   defer_judgment=True)
        self.assertEqual(result["status"], "regression")
        self.assertEqual(pending["program_verdict"], "regression")
        self.assertEqual(pending["pending_judgment"]["evidence"]["draft"], list(failure[:2]))
        self.assertEqual(pending["pending_judgment"]["evidence"]["parent"][1]["arguments"], [{"id": 1}])
        self.assertEqual(pending["first_change"]["after_shared_checkpoints"], 0)
        judge = Mock()
        judge.judge.side_effect = [{"index": 1, "reason": "The observed read failed."},
                                   {"index": 2, "reason": "No evidence of an equivalent action."}]
        for _ in range(2):
            reviewed = finish_retention_judgment(pending, judge, Path("unused"))
            self.assertEqual((reviewed["status"], reviewed["local_judgments"]), ("regression", 1))
            self.assertEqual(reviewed["program_verdict"], "regression")

    def test_recorded_terminal_error_cannot_pass_as_an_alternative(self):
        stopped = ("end", {"error": "Execution aborted."}, None)
        with patch("optimizer_retention.cursor", scripted):
            pending = compare_case(([action(1)], [stopped]), [START], SETTINGS, [], fail_on_suffix, fail_on_suffix,
                                   defer_judgment=True)
        judge = Mock()
        judge.judge.return_value = {"index": 0, "reason": "The new path may recover."}
        reviewed = finish_retention_judgment(pending, judge, Path("unused"))
        judge.judge.assert_called_once()
        self.assertEqual(reviewed["judge"]["index"], 0)
        self.assertEqual(reviewed["status"], "regression")
        self.assertIn("terminated", reviewed["reason"])
        self.assertIn("examined_prefix", reviewed)

    def test_sol_gets_recorded_recovery_only_while_the_followup_actions_match(self):
        old_notice, new_notice = "Invalid selector", "Selector has the wrong type"
        failed = ("generate", {"purpose": "G_binding"}, None)
        old_feedback = ("native_feedback", {"reason": old_notice}, None)
        new_feedback = ("native_feedback", {"reason": new_notice}, None)
        observed_data = {"observations": [{"recent_feedback": [old_notice]}]}
        old_choice = ("decide", {"options": ["Read the record"], "state": json.dumps(
            {**observed_data, "recent_feedback": [old_notice]})}, None)
        new_choice = ("decide", {**old_choice[1], "state": json.dumps(
            {**observed_data, "recent_feedback": [new_notice]})}, None)
        operation = ("native_operation", {"tool": "catalog__read", "arguments": [{"id": 3}], "count": 1}, None)
        call = ("call", {"app": "catalog", "api": "read", "arguments": {"id": 3}}, None)
        receipt = ("native_observation", {"ref": "r1", "source": "catalog__read", "count": 1,
                                          "complete": True, "value": [{"id": 3}]}, None)
        events = [
            START,
            {"event": "model", "operation": failed[0], "request": failed[1], "response": {"text": "{}"}},
            {"event": old_feedback[0], **old_feedback[1]},
            {"event": "model", "operation": old_choice[0], "request": old_choice[1], "response": {"index": 0}},
            {"event": operation[0], **operation[1]},
            {"event": "api", **call[1], "response": {"value": [{"id": 3}]}},
            {"event": receipt[0], **receipt[1]},
        ]
        parent = [failed, old_feedback, old_choice, operation, call, receipt]
        def compare(choice=new_choice, request=call, observed=receipt):
            draft = [failed, new_feedback, choice, operation, request, observed]
            with patch("optimizer_retention.cursor", scripted):
                return compare_case((parent, draft), events, SETTINGS, [], fail_on_suffix, fail_on_suffix,
                                    defer_judgment=True)

        pending = compare()
        evidence = pending["recorded_recovery"]
        self.assertEqual(pending["status"], "undetermined")
        self.assertEqual(evidence["after_recorded_line"], 3)
        self.assertEqual(evidence["matched_receipt"]["ref"], "r1")
        self.assertEqual(evidence["recorded_call_lines"], [6])
        self.assertEqual(evidence["diagnostic_only_inference_lines"], [4])
        self.assertEqual(json.loads(pending["pending_judgment"]["request"]["state"])["recorded_recovery"], evidence)
        judge = Mock()
        judge.judge.return_value = {"index": 0, "reason": "Same recovered read"}
        result = finish_retention_judgment(pending, judge, Path("unused"))
        self.assertEqual(result["status"], "valid_alternative")
        self.assertEqual(judge.judge.call_args.kwargs["lookup"]("recorded_recovery")["evidence"], evidence)

        changed_choice = ("decide", {**new_choice[1], "options": ["Read another record"]}, None)
        changed_state = ("decide", {**new_choice[1], "state": json.dumps({"recent_feedback": [new_notice],
                                          "observations": [{"recent_feedback": [new_notice]}]})}, None)
        changed_call = ("call", {**call[1], "arguments": {"id": 4}}, None)
        truncated = ("native_observation", {**receipt[1], "complete": False}, None)
        for changes, line in [({"choice": changed_choice}, 4), ({"choice": changed_state}, 4), ({"request": changed_call}, 6),
                              ({"observed": truncated}, 7)]:
            with self.subTest(line=line):
                evidence = compare(**changes)["recorded_recovery"]
                self.assertEqual(evidence["stopped"]["line"], line)
                self.assertNotIn("matched_receipt", evidence)

    def test_retention_judge_sees_only_shared_executed_writes_and_outstanding_work(self):
        call = ("call", {"app": "files", "api": "write", "arguments": {"path": "a", "content": "whole text"}}, None)
        write = ("native_effect", {"tool": "files__write", "effect": {"path": "a"}}, None)
        receipt = ("native_observation", {"ref": "r2", "source": "files__write", "count": 1,
                                          "complete": True, "value": [{"path": "a"}]}, None)
        state = ("work_state", {"requirements": [{"goal": 0, "text": "export", "status": "current",
                                                  "evidence": ["files__write"]}]}, None)
        trail = [START, {"event": "api", **call[1], "response": {"value": "saved"}},
                 *[{"event": k, **data} for k, data, _ in (write, receipt, state)],
                 {"event": "native_observation", **{**receipt[1], "ref": "later_unexecuted"}}]
        for live in (False, True):
            with self.subTest(live=live), patch("optimizer_retention.cursor", scripted):
                common = [call, write, receipt, state]
                recorded = [START] if live else trail
                @contextmanager
                def world():
                    yield Mock(request=Mock(return_value={"value": "saved"}))
                outcome = compare_case(([*common, action(1)], [*common, action(2)]), recorded, SETTINGS, [],
                                       fail_on_suffix, world if live else fail_on_suffix, defer_judgment=True)
                self.assertEqual(outcome["live_world"], live)
                pending = outcome["pending_judgment"]
                view = json.loads(pending["request"]["state"])["shared_prefix"]
                self.assertEqual(view["confirmed_effects_by_tool"]["files__write"]["count"], 1)
                self.assertEqual(view["latest_receipts"], [{"checkpoint": 3, "ref": "r2", "source": "files__write",
                                                          "count": 1, "complete": True}])
                self.assertEqual(view["outstanding"][0]["text"], "export")
                self.assertNotIn("later_unexecuted", json.dumps(pending))
                judge = Mock()
                judge.judge.return_value = {"index": 0}
                finish_retention_judgment(outcome, judge, Path("unused"))
                lookup = judge.judge.call_args.kwargs["lookup"]
                page = lookup("shared_records", source="files__write")
                self.assertEqual(page["total"], 2)
                write_detail = json.loads(lookup("shared_records", checkpoint=2)["text"])
                self.assertEqual(write_detail["call_arguments"]["content"], "whole text")
                self.assertTrue(write_detail["call_succeeded"])
                self.assertEqual(write_detail["call_response"]["value"], "saved")
                self.assertEqual("recorded_line" in write_detail, not live)
                with self.assertRaises(ValueError):
                    lookup("shared_records", checkpoint=99)

    def test_failed_or_unexecuted_writes_are_not_confirmed_in_shared_prefix(self):
        call = ("call", {"app": "files", "api": "write", "arguments": {"path": "a"}}, None)
        effect = ("native_effect", {"tool": "files__write", "effect": {"path": "a"}}, None)
        for reply in ({"value": "Execution failed. 422"}, {"value": "Task API budget exhausted", "api_calls": 0},
                      {"error": "unavailable"}, None):
            common = [call, effect] if reply is not None else [effect]
            trace = [START, *([{"event": "api", **call[1], "response": reply}] if reply is not None else []),
                     {"event": effect[0], **effect[1]}]
            with self.subTest(reply=reply), patch("optimizer_retention.cursor", scripted):
                outcome = compare_case(([*common, action(1)], [*common, action(2)]), trace, SETTINGS, [],
                                       fail_on_suffix, fail_on_suffix, defer_judgment=True)
                prefix = outcome["pending_judgment"]["evidence"]["shared_prefix"]
                self.assertEqual(prefix["confirmed_effects_by_tool"], {})
                self.assertEqual(prefix["effects_without_confirmed_call"], {"files__write": 1})

    def test_source_bindings_preserve_transformed_pairs_and_count_distinct_rows(self):
        from optimizer_retention import shared_prefix_summary

        size = 35
        source = {"ref": "r1", "source": "directory__list", "complete": True, "count": size,
                  "value": [{"name": f"Contact {n}", "id": n} for n in range(size)]}
        records = [{"checkpoint": 1, "event": "native_observation", "data": source}]
        # The final write repeats a source row. The count of acknowledgments alone would hide it.
        for pos, i in enumerate([*range(size - 1), size - 2], 2):
            records.append({"checkpoint": pos, "event": "native_effect", "call_succeeded": True,
                            "call_arguments": {"label": f"contact-{i}", "person": i},
                            "data": {"tool": "group__add", "count": size, "batch_index": i,
                                     "sources": {"r1": {"fields": {"label": "name", "person": "id"}}}}})
        summary = shared_prefix_summary(records)
        pairs = summary["confirmed_effects_by_tool"]["group__add"]["source_bindings"]["r1"]
        self.assertEqual(pairs["id -> person"]["exact_at_same_index"], size)
        comparison = pairs["name -> label"]
        self.assertEqual((comparison["distinct_source_rows"], comparison["source_rows"]), (34, 35))
        self.assertEqual(len(comparison["different_values_row_source_argument"]), 32)
        pending = {"request": {}, "evidence": {"shared_prefix": summary}, "shared_records": records}
        judge = Mock()
        judge.judge.return_value = {"index": 2}
        finish_retention_judgment({"pending_judgment": pending, "local_judgments": 0}, judge, Path("unused"))
        lookup = judge.judge.call_args.kwargs["lookup"]
        page = lookup("source_bindings", source="r1", tool="group__add", field="name", argument="label", offset=32)
        self.assertEqual(page["total"], size)
        self.assertEqual([(p["row"], p["argument_value"]) for p in page["pairs"]],
                         [(33, "contact-32"), (34, "contact-33"), (34, "contact-33")])

    def test_cross_draft_verdict_reuses_only_the_same_first_divergence_with_complete_evidence(self):
        saved = request(["one", "two"])
        different = request(["two", "one"])
        receipt = ("native_feedback", {"reason": "public source available"}, None)
        events = [START, {"event": receipt[0], **receipt[1]},
                  dict(event="model", operation=saved[0], request=saved[1], response={"index": 0})]
        value = "x" * 2500 + "old" + "y" * 1000
        changed = "x" * 2500 + "new" + "y" * 1000
        with tempfile.TemporaryDirectory() as directory, patch("optimizer_retention.cursor", scripted):
            phase = Path(directory)
            first, second = (phase / n / "local_7/demo" for n in ("draft_1", "draft_2"))
            reference = {"folder": "recorded-success", "seed": 7, "conditions": SETTINGS}
            spec = {"directories": ["phase-parent", "first-draft"], "archive": "archive", "returns": "returns",
                    "references": {"demo": reference}}
            save(first / "comparison.json", spec)
            spec = {**spec, "directories": ["phase-parent", "second-draft"]}

            def compare(candidate_frames, *votes, comparison=spec, prefix=receipt):
                streams = ([prefix, saved, action(1)], [prefix, *candidate_frames])
                model = Mock(side_effect=[{"index": vote} for vote in votes])
                result = compare_case(streams, events, SETTINGS, [], model, fail_on_suffix,
                                      prior_judgments=lambda: previous_judgments(second, comparison, "demo"))
                self.assertEqual(model.call_count, len(votes))
                return result, model

            original, original_model = compare([different, action(value)], 0, 0)
            save(first / "demo/local.json", {"task_id": "demo", "seed": 7, **original})
            repeated, _ = compare([different, action(value)], 0)
            self.assertEqual((repeated["status"], repeated["judgment_from"]), ("valid_alternative", "draft_1"))
            self.assertEqual((repeated["candidate_selections"], repeated["local_judgments"],
                              repeated["reused_local_judgments"]), (1, 0, 1))
            fresh, changed_model = compare([different, action(changed)], 0, 1)
            # The short prompt can look identical when a changed receipt value only appears in the middle.
            self.assertEqual(changed_model.call_args.kwargs, original_model.call_args.kwargs)
            self.assertEqual((fresh["status"], fresh["reused_local_judgments"]), ("regression", 0))
            refreshed, _ = compare([different, action(value)], 0, 1, prefix=(receipt[0], {"reason": "different receipt"}, None))
            self.assertEqual(refreshed["reused_local_judgments"], 0)
            for altered in ({**spec, "directories": ["other-parent", "second-draft"]},
                            {**spec, "defer_judgment": True},
                            {**spec, "references": {"demo": {**reference, "folder": "different-trace"}}}):
                refreshed, _ = compare([different, action(value)], 0, 1, comparison=altered)
                self.assertEqual(refreshed["local_judgments"], 1)
            save(first / "demo/local.json", {"task_id": "demo", "seed": 7, **original, "status": "undetermined"})
            refreshed, _ = compare([different, action(value)], 0, 1)
            self.assertEqual(refreshed["status"], "regression")

    def test_unrecorded_shared_api_only_reconstructs_the_common_prefix(self):
        prepare = ("prepare", {"task_id": "demo"}, None)
        same = ("call", {"app": "example", "api": "list", "arguments": {}}, None)
        streams = ([prepare, same, action(1)], [prepare, same, action(2)])
        world_calls = []
        @contextmanager
        def world():
            class World:
                def request(self, op, **args):
                    world_calls.append(op)
                    return START if op == "prepare" else {"value": [1, 2]}
            yield World()
        with patch("optimizer_retention.cursor", scripted):
            result = compare_case(streams, [START], SETTINGS, [], lambda *a, **kw: {"index": 0}, world,
                                  prior_judgments=fail_on_suffix)
        self.assertEqual(result["status"], "valid_alternative")
        self.assertEqual(world_calls, ["prepare", "call"])

    def test_real_venmo_recording_identical_and_changed_skill(self):
        case = Path(__file__).resolve().parents[1] / "outputs/appworld_optimizer_replay_check"
        if not (case / "check.json").is_file() or not (ARCHIVE / "offline/public_functions.json").is_file():
            self.skipTest("Archived AppWorld fixture unavailable")
        base = case / "cold/semantic/23cf851_1"
        record = read(base / "result.json")
        events = [json.loads(line) for line in (base / "trace.jsonl").read_text(encoding="utf-8-sig").splitlines()]
        changed = case / "changed_skill/semantic/23cf851_1/trace.jsonl"
        observed = [json.loads(x) for x in changed.read_text(encoding="utf-8-sig").splitlines()]
        vote = observed[20]
        def recorded_vote(kind, **args):
            self.assertEqual((kind, args), (vote["operation"], vote["request"]))
            return vote["response"]
        for version, expected in [("start", "unchanged"), ("scope_check", "same_effect")]:
            with self.subTest(version=version), ExitStack() as stack:
                pair = [stack.enter_context(version_stream(case / "versions" / name, ARCHIVE, case / "public_returns.json"))
                        for name in ("start", version)]
                outcome = compare_case(pair, events, [record["execution_model"], record["execution_settings"]],
                                       read(ARCHIVE / "offline/public_functions.json"), recorded_vote, fail_on_suffix)
                self.assertEqual(outcome["status"], expected)
                self.assertEqual(outcome["candidate_selections"], int(version == "scope_check"))
                self.assertEqual(outcome["local_judgments"], 0)
                if version == "scope_check":
                    self.assertEqual(outcome["first_change"]["reference_line"], 21)
                    self.assertEqual(outcome["draft_step"][0], "native_operation")


if __name__ == "__main__":
    unittest.main()
