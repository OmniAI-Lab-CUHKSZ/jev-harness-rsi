import json
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from optimizer_retention import compare_case, previous_judgments, version_stream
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


class LocalRetentionTests(unittest.TestCase):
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
