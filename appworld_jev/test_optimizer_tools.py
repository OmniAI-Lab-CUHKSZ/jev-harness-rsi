import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from choices import Choice
from harness import ReceiptHarness
from jev_harness.runtime import Trace
from optimizer_tools import TRAINING_SPLIT_ENV, compare, main, prepare_trial, probe, training_trace
from state import WorkState


class OfflineOptimizer(unittest.TestCase):
    def test_training_trial_dispatches_normal_entry_and_keeps_inputs_separate(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            inputs = folder / "input.json"
            inputs.write_text("{}")
            out = folder / "draft"
            with self.assertRaisesRegex(ValueError, "training pool"):
                prepare_trial(out, ["not_training"], inputs, inputs)
            self.assertFalse(out.exists())
            argv = ["optimizer_tools", "trial", "--tasks", "23cf851_1", "--out", str(out),
                    "--catalog", str(inputs), "--returns", str(inputs), "--ports", "1234", "--seed", "7"]
            with patch("sys.argv", argv), patch("optimizer_tools.subprocess.run") as dispatch:
                main()
            command = dispatch.call_args.args[0]
            self.assertEqual(Path(command[1]).name, "run_pilot.py")
            self.assertEqual(command[command.index("--arm") + 1], "semantic")
            self.assertEqual(command[command.index("--seed") + 1], "7")
            self.assertEqual(json.loads((out / "sample.json").read_text())["tasks"], ["23cf851_1"])
            with self.assertRaises(FileExistsError):
                prepare_trial(out, ["23cf851_1"], inputs, inputs)

    def test_historical_successes_outside_this_batch_are_compared(self):
        with tempfile.TemporaryDirectory() as folder:
            parent, draft, old = (Path(folder) / arm for arm in ("parent", "draft", "old"))

            def save(run, task, success, seed=42):
                path = run / task
                path.mkdir(parents=True)
                record = dict(task_id=task, success=success, seed=seed, execution_settings={"max_model_calls": 40})
                (path / "result.json").write_text(json.dumps(record))

            for task, a, b in (("new", False, True), ("lost", True, False), ("earlier", False, False)):
                save(parent, task, a)
                save(draft, task, b)
            save(old, "earlier", True)
            save(old, "missing", True)
            save(old, "no_parent", True)
            save(draft, "no_parent", False)
            save(parent, "seed_changed", True)
            save(draft, "seed_changed", False, seed=7)
            ids = {"new", "lost", "earlier", "missing", "no_parent", "seed_changed"}
            r = compare(parent, draft, [old], ["new"], ids)
            self.assertEqual(r["expected"], 6)
            self.assertEqual(r["gained"], ["new"])
            self.assertEqual(r["lost"], ["lost"])
            self.assertEqual(r["lost_ever_solved"], ["earlier", "lost", "no_parent"])
            self.assertEqual(r["missing_candidate"], ["missing"])
            self.assertEqual(r["unmatched_settings"], ["seed_changed"])

    def test_probe_uses_only_receipts_before_the_requested_line(self):
        events = [
            {"event": "task", "instruction": "Find the total.", "datetime": "2023-05-18"},
            {"event": "native_observation", "ref": "r1", "source": "billing__list", "scope": "all",
             "value": [{"amount": 4}, {"amount": 7}], "complete": True},
            {"event": "model"},
            {"event": "native_observation", "ref": "r2", "source": "program:aggregate_rows",
             "scope": "result", "value": 11, "complete": True},
        ]
        binding = dict(name="aggregate_rows", op="sum", field="amount", ref="r1")
        catalog = {"programs": ["aggregate_rows"]}
        result = probe(enumerate(events, 1), 3, binding, catalog)
        self.assertTrue(result["enumerated"])
        self.assertLessEqual(result["binding_rank"], result["candidate_count"])
        self.assertEqual(result["computed"], 11)
        hypothetical = probe(enumerate(events, 1), 3, binding, catalog, wording="Add up the amounts.")
        self.assertTrue(hypothetical["hypothetical_wording"])
        self.assertEqual(hypothetical["recorded_requirement"], "Find the total.")
        self.assertEqual(hypothetical["computed"], result["computed"])
        early = probe(enumerate(events, 1), 2, binding, catalog)
        self.assertFalse(early["enumerated"])
        self.assertIsNone(early["binding_rank"])
        self.assertIn("program_error", early)

    def test_probe_surfaces_nested_receipts_that_do_not_bind(self):
        events = [
            {"event": "task", "instruction": "Find the matching record.", "datetime": "2023-05-18"},
            {"event": "native_observation", "ref": "r1", "source": "example__show_records", "scope": "all",
             "value": [[{"record_id": 4}], []], "complete": True},
            {"event": "model"},
        ]
        args = (enumerate(events, 1), 3, None, {"programs": ["project_unique"]})
        result = probe(*args)
        self.assertEqual(result["observations"], [{
            "ref": "r1", "source": "example__show_records", "shape": "list_of_lists", "complete": True,
            "scopes": [], "items": 2, "total_group_items": 1
        }])
        invalid = probe(enumerate(events, 1), 3, {"program": "project_unique"}, {"programs": ["project_unique"]})
        self.assertIn("binding_error", invalid)
        self.assertEqual(invalid["observations"], result["observations"])

    def test_synthetic_category_replaces_all_inputs_and_preserves_scope(self):
        events = [
            {"event": "task", "instruction": "Total the amounts.", "datetime": "2023-05-18"},
            {"event": "native_observation", "ref": "r1", "source": "billing__list", "scope": "all",
             "value": [{"amount": 100}], "complete": True},
            {"event": "model"},
        ]
        catalog = {"programs": ["aggregate_rows"]}
        binding = {"name": "aggregate_rows", "op": "sum", "field": "hours", "ref": "r2"}
        new = {"ref": "r2", "source": "calendar__list_events", "value": [{"hours": 3}, {"hours": 4}],
               "scope": "all", "complete": True}

        def run(receipts, args=binding):
            return probe(enumerate(events, 1), 3, args, catalog, wording="How many hours in total?",
                         synthetic_receipts=receipts)

        result = run([new])
        self.assertTrue(result["hypothetical_receipts"])
        self.assertEqual((result["enumerated"], result["computed"]), (True, 7))
        self.assertFalse(run([{**new, "complete": False}])["enumerated"])
        self.assertIn("program_error", run([new], {**binding, "ref": "r1", "field": "amount"}))
        self.assertEqual(run([], None)["observations"], [])

    def test_probe_checks_actual_api_bindings_before_the_chosen_line(self):
        events = [
            {"event": "task", "instruction": 'Show item "7".', "datetime": "2023-05-18"},
            {"event": "native_observation", "ref": "r1", "source": "example__list", "scope": "all",
             "value": [{"item_id": 7}], "complete": True},
            {"event": "model"},
        ]
        def tool(name):
            return {"name": name, "description": "Show an item", "parameters": {
                "properties": {"item_id": {"type": "integer"}}, "required": ["item_id"]}}

        binding = {"tool": "example__show_item"}
        early = probe(enumerate(events, 1), 2, binding, {"programs": {}}, get_tool=tool)
        late = probe(enumerate(events, 1), 3, binding, {"programs": {}}, get_tool=tool)
        self.assertFalse(any("r1" in c["source_refs"] for c in early["candidates"]))
        self.assertTrue(any(c["arguments"] == [{"item_id": 7}] and "r1" in c["source_refs"]
                            for c in late["candidates"]))

    def test_only_the_selected_training_attempt_is_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            task = "23cf851_1"
            attempt = run / task / "attempt_2"
            attempt.mkdir(parents=True)
            (run / task / "record.json").write_text(json.dumps({
                "task_id": task, "trace_path": f"old/runs/{task}/attempt_2/trace.jsonl"}))
            (attempt / "trace.jsonl").write_text(json.dumps({"event": "task", "task_id": task}))
            self.assertEqual(list(training_trace(run, task))[0][1]["task_id"], task)
            with self.assertRaisesRegex(ValueError, "outside"):
                list(training_trace(run, "not_training"))

    def test_live_probe_applies_the_chosen_program_and_stops_before_api_dispatch(self):
        from jev_harness.schema_tools import Observation
        from optimizer_decision_probe import decide_from_receipts

        class Chooser:
            def __init__(self, prefix):
                self.prefix = prefix

            def request(self, operation, **request):
                assert operation == "decide"
                index = next(i for i, label in enumerate(request["options"]) if label.startswith(self.prefix))
                return {"index": index, "input_tokens": 31, "readout_tokens": 1}

        task = {"task_id": "example", "datetime": "2023-05-18", "seed": 42}
        obs = [Observation("r1", "example__list", [{"amount": 3}, {"amount": 4}], "all", True)]
        lib = {"programs": {"aggregate_rows": {}}, "public_returns": {},
               "skills": {"binding": "", "scope": "", "progress": "", "handoff": ""}}
        tool = {"name": "example__mark", "description": "Mark this collection",
                "parameters": {"properties": {}, "required": []}}
        total = decide_from_receipts(Chooser("Sum"), task, "Find the total amount.", obs, [tool], lib, {})
        self.assertEqual((total["outcome"], total["selected_output"]), ("executed_program", 7))
        self.assertEqual((total["model_calls"], total["tokens"]), (1, 32))
        choices = total["choices"][0]
        self.assertTrue(choices["options"][choices["index"]].startswith("Sum"))
        self.assertIn("Find the total amount.", choices["state"])

        count = decide_from_receipts(Chooser("Count"), task, "How many payments?", obs, [tool], lib, {})
        self.assertEqual((count["selected_binding"]["op"], count["selected_output"]), ("count", 2))

        action = decide_from_receipts(Chooser("example.mark"), task, "Mark this collection.", obs, [tool], lib, {})
        self.assertEqual((action["outcome"], action["selected_tool"]), ("bound_official_call", "example__mark"))
        self.assertEqual(action["selected_arguments"], [{}])
        self.assertFalse(action["dispatched"])

    def test_campaign_split_controls_training_trace_access(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            split = run / "split.json"
            split.write_text(json.dumps({
                "scenarios": {"train": ["added"], "validation_normal": ["23cf851"],
                              "test_challenge": ["held_out"]},
                "instances_per_scenario": [1],
                "batch30_expansion": {"scenarios": ["23cf851"]},
            }), encoding="utf-8")
            for task in ("added_1", "23cf851_1", "held_out_1"):
                (run / task).mkdir()
                (run / task / "trace.jsonl").write_text(
                    json.dumps({"event": "task", "task_id": task}), encoding="utf-8")
            with patch.dict(os.environ, {TRAINING_SPLIT_ENV: str(split)}):
                self.assertEqual(list(training_trace(run, "added_1"))[0][1]["task_id"], "added_1")
                for task in ("23cf851_1", "held_out_1"):
                    with self.subTest(task=task), self.assertRaisesRegex(ValueError, "outside"):
                        list(training_trace(run, task))

    def test_ballot_records_bindings_on_the_pages_actually_judged(self):
        harness = object.__new__(ReceiptHarness)
        harness.trace = Trace()
        harness.work = WorkState("Choose a field.")
        harness.facts = lambda: {}
        votes = iter([12, 0])  # Expand page one, then select the first program on page two.
        harness._model = lambda *args, **kwargs: {"index": next(votes)}
        options = [Choice("program", f"Sum field {i}", {"field": i}) for i in range(13)]
        self.assertEqual(harness.ballot("Which field?", options, "", "program_result"), options[-1])
        first, second = harness.trace.events
        self.assertEqual(len(first["program_options"]), 12)
        self.assertEqual(second["page_start"], 12)
        self.assertEqual(second["program_options"], [{"index": 0, "arguments": {"field": 12}}])
