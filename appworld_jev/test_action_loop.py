"""Exercise the versioned action loop through its normal module imports."""

from pathlib import Path
import os
import subprocess
import sys

from active_version import DEFAULT_VERSION
from adaptive_choice import AdaptiveChoice
from optimizer_efficiency import shared_scenarios


def test_diff_preview_delivery_and_single_ballot():
    workspace = Path(__file__).resolve().parents[1]
    paths = [str(DEFAULT_VERSION), str(workspace / "deployment" / "src")]
    result = subprocess.run([sys.executable, "-c", """
from types import SimpleNamespace
from unittest.mock import Mock

from choices import Choice, apply_program
from harness import ReceiptHarness
from semantic_choices import typed_programs
from state import WorkState

harness = ReceiptHarness.__new__(ReceiptHarness)
harness._model = Mock(side_effect=AssertionError("The server needs at least two options"))
assert harness.ballot("Which?", [Choice("only", "one", 1)], "", "action", allow_gap=False).data == 1
assert harness.ballot("Which?", [Choice("only", "one", 1)], "", "action", render=lambda x: None) is None

library = SimpleNamespace(ref="r1", source="spotify__show_song_library", data=[{"song_id": 1}, {"song_id": 2}],
                          complete=True, scope="library")
liked = SimpleNamespace(ref="r2", source="spotify__show_liked_songs", data=[{"song_id": 2}, {"song_id": 3}],
                        complete=True, scope="liked")
choices, table = typed_programs("Use the songs I have in my library apart from the liked ones.",
                               "2023-01-01", [library, liked], {"match_records"})
exclude = {c.data["ref"]: c.data for c in choices if c.data.get("exclude")}
assert apply_program(exclude["r1"], table, "", "2023-01-01") == [{"song_id": 1}]
assert apply_program(exclude["r2"], table, "", "2023-01-01") == [{"song_id": 3}]
liked.complete = False
choices, _ = typed_programs("Use the songs except liked ones.", "2023-01-01", [library, liked], {"match_records"})
assert not any(c.data.get("exclude") for c in choices)

work = WorkState("Rate the remaining songs.")
work.current.selected_writes["spotify__rate"] = {"1", "2"}
work.effects.add((0, "spotify__rate", "1"))
assert work.view()[0]["unconfirmed_writes"] == {"spotify__rate": 1}
"""], cwd=workspace, env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_consolidation_requires_real_shared_success_in_two_scenarios():
    outcomes = {"scenario1_1": {"success": True}, "scenario1_2": {"success": True},
                "scenario2_1": {"success": True}}
    observed = {"scenario1_1": True, "scenario1_2": True, "scenario2_1": False}
    assert shared_scenarios(outcomes, observed, 2, {}, bool)["status"] == "insufficient_shared_scenarios"
    observed["scenario2_1"] = True
    assert shared_scenarios(outcomes, observed, 2, {}, bool)["shared_scenarios"] == ["scenario1", "scenario2"]
    outcomes["scenario2_1"]["success"] = False
    assert shared_scenarios(outcomes, observed, 2, {}, bool)["status"] == "insufficient_shared_scenarios"


def test_low_confidence_decision_uses_the_same_ballot_and_the_remaining_budget():
    class Backend:
        step_review_threshold = 0.6
        step_review_thinking_budget = 256
        max_calls = 2

        def __init__(self, probabilities):
            self.requests = 0
            self.calls = []
            self.probabilities = probabilities

        def _model(self, operation, **request):
            self.requests += 1
            self.calls.append(request)
            reviews = request["thinking"] == "auto" and max(self.probabilities) < request["threshold"]
            self.requests += int(reviews)
            return {"index": int(reviews), "probabilities": self.probabilities}

    class Harness(AdaptiveChoice, Backend):
        pass

    ballot = {"thinking": "off", "options": ["write all", "filter first"]}
    uncertain = Harness([0.51, 0.49])
    assert uncertain._model("decide", **ballot)["index"] == 1
    request = {**ballot, "thinking": "auto", "threshold": 0.6, "think_budget": 256}
    assert uncertain.calls == [request]
    assert uncertain.requests == 2
    confident = Harness([0.9, 0.1])
    assert confident._model("decide", **ballot)["index"] == 0
    assert confident.calls == [request]
    assert confident.requests == 1
    for score, remaining, threshold in [(0.51, 1, 0.6), (0.51, 2, None)]:
        harness = Harness([score, 1 - score])
        harness.max_calls = remaining
        harness.step_review_threshold = threshold
        assert harness._model("decide", **ballot)["index"] == 0
        assert harness.calls == [ballot]
