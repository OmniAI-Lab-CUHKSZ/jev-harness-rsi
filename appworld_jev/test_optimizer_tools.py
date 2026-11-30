import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from choices import Choice
from harness import ReceiptHarness
from jev_harness.runtime import Trace
from optimizer_tools import compare, main, prepare_trial, probe, training_trace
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
        self.assertEqual(result["computed"], 11)
        early = probe(enumerate(events, 1), 2, binding, catalog)
        self.assertFalse(early["enumerated"])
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
