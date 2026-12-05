import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from optimizer_campaign import (CandidateError, NativeTrials, evaluate, excerpt, initialize, paired_outcomes,
                                read, run_experiment, run_phase, score, successes, trace_row, train, verify)
from optimizer_replay import ModelUsage, PrefixModel
from optimizer_sol import BudgetSpent, LIMITS, budgeted_turn, materialize, phase_limits, resource_text, save
from report import landmarks


class ScriptedSol:
    def __init__(self):
        self.calls = 0

    def parameters(self, instructions, payload):
        return payload

    def generate(self, request):
        self.calls += 1
        if "phase" not in request:
            return '{"action":"skip"}', 50, 8
        fix = request["phase"] == "repair"
        if not request["focus"]:
            targets = [r["task_id"] for r in request["current"] if r["success"] != fix]
            count = 1 if fix else request["limits"].get("min_saving_scenarios", 1)
            if count > 1:
                examples = {}
                for task in targets:
                    examples.setdefault(task.rsplit("_", 1)[0], task)
                targets = list(examples.values())
            reply = dict(action="diagnose", focus="one cause", causes=["one cause"], targets=targets[:count],
                         evidence="training trajectory", applies_when="one observed condition")
            if not fix:
                reply["reuse"] = {"saved_step": "generated arithmetic", "runtime_bindings": ["records", "field"]}
        else:
            reply = dict(action="draft", components=["programs"], edits=[{
                "resource": "programs.py", "old": "def money_mentions(text):",
                "new": "# " + request["phase"] + "\ndef money_mentions(text):"}], prediction="change target")
        return json.dumps(reply), 50, 8


class SimulatedTrials:
    """A deterministic state-machine fixture; these scores do not describe AppWorld performance."""
    def __init__(self, root, failing):
        self.root, self.failing = root, failing
        self.calls = []
        self.break_old = None

    def run(self, version, tasks, seed, out, references=None):
        self.calls.append((out.name, version, set(tasks), bool(references), seed))
        rows = {}
        for task in tasks:
            passed = task not in self.failing or version != "start"
            if version != "start" and task == self.break_old:
                passed = False
            rows[task] = dict(task_id=task, instruction="training task", seed=seed, success=passed,
                              conditions=["model", {"max_model_calls": 40}], version=version,
                              total_tokens=60 if "efficiency" in version else 100, folder=str(out / task))
        return rows

    def retain(self, parent, version, rows, out):
        self.calls.append((out.name, version, set(rows), True, next(iter(rows.values()))["seed"]))
        return {t: dict(task_id=t, seed=r["seed"], status="regression" if t == self.break_old else "unchanged",
                        first_change="local step" if t == self.break_old else None) for t, r in rows.items()}


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "campaign"
        catalog = Path(self.tmp.name) / "catalog.json"
        save(catalog, {"programs": {}, "skills": {}})
        initialize(self.root, catalog, catalog, 7)
        self.plan = read(self.root / "plan.json")

    def test_two_stages_resample_protect_and_select_only_after_training(self):
        all_batches = self.plan["batches"]
        self.assertEqual([len(b) for b in all_batches], [20] * 7)
        self.assertEqual(len(set(sum(all_batches, []) + self.plan["tail"])), 147)
        self.assertEqual(self.plan["limits"]["efficiency"]["min_saving_scenarios"], 2)
        self.plan["batches"] = all_batches[:2]
        self.plan["limits"]["efficiency"]["drafts"] = 2
        runner, sol = SimulatedTrials(self.root, {all_batches[0][0]}), ScriptedSol()
        with self.assertRaises(FileNotFoundError):
            evaluate(self.root, self.plan, runner, "dev")
        candidates = train(self.root, self.plan, runner, sol)
        self.assertEqual(candidates, ["start", "b01_repair_1", "b01_efficiency_1"])
        self.assertEqual(sol.calls, 7)  # batch 2 repair is empty, two equal-cost efficiency drafts fail
        resamples = [(v, t, replay) for name, v, t, replay, seed in runner.calls if name == "resample"]
        self.assertEqual(resamples, [("b01_repair_1", set(all_batches[0]), False),
                                     ("b01_efficiency_1", set(all_batches[1]), False)])
        self.assertTrue((self.root / "rounds/b01/repair/accepted_patch.json").is_file())
        self.assertEqual(read(self.root / "rounds/b02/completed.json")["version"], candidates[-1])
        self.assertEqual(train(self.root, self.plan, runner, sol), candidates)
        self.assertEqual(sol.calls, 7)
        totals = read(self.root / "trained.json")["sol_usage"]
        self.assertEqual(totals, {"calls": 7, "reads": 0, "probes": 0, "drafts": 4,
                                  "input": 350, "output": 56, "unsettled": 0})
        patch = read(self.root / "rounds/b01/efficiency/accepted_patch.json")
        self.assertEqual(patch["focus"]["reuse"]["runtime_bindings"], ["records", "field"])
        winner = evaluate(self.root, self.plan, runner, "dev")
        self.assertEqual(winner["selected"], "b01_efficiency_1")
        self.assertEqual(winner["scores"][winner["selected"]]["tasks"], 51)
        final = evaluate(self.root, self.plan, runner, "test")
        self.assertEqual((final["test_normal"]["tasks"], final["test_challenge"]["tasks"]), (39, 390))
        self.assertEqual(runner.calls[-2][1], winner["selected"])
        self.assertEqual(runner.calls[-1][1], winner["selected"])

    def test_bad_draft_can_be_revised_and_failed_efficiency_retains_accepted_repair(self):
        class Trials(SimulatedTrials):
            def run(self, version, tasks, seed, out, references=None):
                if version == "b01_repair_1":
                    raise CandidateError("edited module imports an unknown name")
                rows = super().run(version, tasks, seed, out, references)
                for row in rows.values():
                    row["total_tokens"] = 100
                return rows

        self.plan["batches"] = self.plan["batches"][:1]
        runner = Trials(self.root, {self.plan["batches"][0][0]})
        candidates = train(self.root, self.plan, runner, ScriptedSol())
        self.assertEqual(candidates, ["start", "b01_repair_2"])
        phases = read(self.root / "trained.json")["phases"]
        self.assertEqual([p["outcome"] for p in phases], ["accepted", "unchanged"])
        folder = self.root / "rounds/b01"
        self.assertEqual(read(folder / "repair/draft_1/verification.json")["reason"], "candidate could not run")
        self.assertEqual(read(folder / "completed.json")["version"], "b01_repair_2")

    def test_sol_receives_failed_draft_execution_evidence_with_no_read_or_probe_budget(self):
        class Trials(SimulatedTrials):
            def run(self, version, tasks, seed, out, references=None):
                rows = super().run(version, tasks, seed, out, references)
                for task, row in rows.items():
                    first_draft = version == "b01_repair_1"
                    passed = version == "b01_repair_2"
                    row.update(success=passed, status="passed" if passed else "unfinished", api_calls=2)
                    tool = "example__create" if first_draft else "example__update"
                    args = [{"item_id": 1}, {"item_id": 2}]
                    events = [
                        {"event": "task", "task_id": task},
                        {"event": "native_operation", "tool": tool, "arguments": args, "sources": {"r1": {}}},
                    ]
                    if first_draft:
                        events.extend([
                            {"event": "native_effect", "tool": tool, "batch_index": 0},
                            {"event": "api", "app": "example", "api": "create", "arguments": args[1],
                             "response": {"value": "Execution failed. 409: item already exists"}},
                            {"event": "native_feedback", "reason": "item already exists"},
                            {"event": "execution_error", "error": "Model call budget exhausted"},
                        ])
                    events.append({"event": "summary", "failures": ["private verifier details"]})
                    folder = Path(row["folder"])
                    folder.mkdir(parents=True)
                    (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
                return rows

        class ReviewingSol(ScriptedSol):
            def __init__(self):
                super().__init__()
                self.requests = []

            def generate(self, request):
                self.requests.append(request)
                return super().generate(request)

        task = self.plan["batches"][0][0]
        runner, sol = Trials(self.root, {task}), ReviewingSol()
        current = runner.run("start", [task], 3, self.root / "current")
        decision = run_phase(self.root, "b01", "repair", "start", current, current, {}, {}, runner, sol,
                             dict(LIMITS["repair"], turns=3, reads=0, probes=0))
        self.assertEqual((decision["version"], decision["sol_usage"]["reads"]), ("b01_repair_2", 0))
        revision = sol.requests[2]
        self.assertEqual((revision["remaining_budget"]["reads"], revision["remaining_budget"]["probes"]), (0, 0))
        feedback = revision["latest_verification"]
        self.assertEqual(feedback, read(self.root / "rounds/b01/repair/draft_1/verification.json"))
        pair = feedback["target_results"][f"{task}@3"]
        self.assertFalse(pair["draft"]["success"])
        self.assertEqual(pair["draft"]["api_calls"], 2)
        changed = pair["first_changed_operation"]
        self.assertEqual((changed["parent"]["tool"], changed["draft"]["tool"]),
                         ("example__update", "example__create"))
        failure = pair["draft"]["trace"]["first_api_error"]
        self.assertEqual((failure["line"], failure["planned_calls"], failure["confirmed_writes_before_error"]), (4, 2, 1))
        self.assertEqual(failure["arguments"], {"item_id": 2})
        self.assertEqual(pair["draft"]["trace"]["execution_error"]["message"], "Model call budget exhausted")
        self.assertNotIn("private verifier details", json.dumps(feedback))

    def test_default_turn_budget_allows_more_reads_and_a_third_draft_for_twenty_tasks(self):
        class Trials(SimulatedTrials):
            def run(self, version, tasks, seed, out, references=None):
                rows = super().run(version, tasks, seed, out, references)
                for row in rows.values():
                    row["success"] = version == "b01_repair_3"
                return rows

        class ReadingSol(ScriptedSol):
            def generate(self, request):
                if request["turn"] <= 5:
                    self.calls += 1
                    windows = [{"resource": "harness.py", "start": i, "lines": 1} for i in range(1, 5)]
                    return json.dumps({"action": "inspect", "reads": windows}), 50, 8
                return super().generate(request)

        tasks = self.plan["batches"][0]
        runner, sol = Trials(self.root, set(tasks)), ReadingSol()
        current = runner.run("start", tasks, 3, self.root / "current")
        self.assertEqual(self.plan["limits"]["repair"], {"turns": 24})
        decision = run_phase(self.root, "b01", "repair", "start", current, current, {}, {},
                             runner, sol, self.plan["limits"]["repair"])
        self.assertEqual((decision["version"], sol.calls), ("b01_repair_3", 9))
        self.assertEqual((decision["sol_usage"]["reads"], decision["drafts"]), (20, 3))

    def test_repair_remembers_evidence_and_revises_the_previous_draft(self):
        class Trials(SimulatedTrials):
            def run(self, version, tasks, seed, out, references=None):
                rows = super().run(version, tasks, seed, out, references)
                for task, row in rows.items():
                    row["success"] = version == "b01_repair_2"
                    answer = 123 if version == "b01_repair_1" else None
                    folder = Path(row["folder"])
                    save(folder / "result.json", {"success": row["success"], "failures": [
                        {"requirement": "assert answers match.", "trace": "private expected answer"}
                    ] if answer else []})
                    events = [
                        {"event": "task", "task_id": task},
                        {"event": "native_operation", "tool": "example__update", "arguments": [{"item_id": 42}]},
                        {"event": "native_effect", "tool": "example__update"},
                        {"event": "native_operation", "tool": "supervisor__complete_task",
                         "arguments": [{"answer": answer}] if answer else [{"status": "success"}]},
                    ]
                    (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
                return rows

        class RevisingSol(ScriptedSol):
            requests = []

            def generate(self, request):
                self.requests.append(request)
                turn = request["turn"]
                if turn == 1:
                    return json.dumps({"action": "inspect", "reads": [
                        {"resource": "harness.py", "symbol": "finish_action"}]}), 50, 8
                reply, inputs, outputs = super().generate(request)
                reply = json.loads(reply)
                if turn == 2:
                    reply.update(reads=[{"resource": "harness.py", "symbol": "answers"}],
                                 reuse={"operation": "complete with or without an informational answer"})
                if turn == 4:
                    reply.update(base="draft", edits=[{"resource": "programs.py", "old": "# repair",
                                                      "new": "# repair revised"}])
                return json.dumps(reply), inputs, outputs

        task = self.plan["batches"][0][0]
        runner, sol = Trials(self.root, {task}), RevisingSol()
        current = runner.run("start", [task], 3, self.root / "current")
        decision = run_phase(self.root, "b01", "repair", "start", current, current, {}, {}, runner, sol,
                             {"turns": 6})
        self.assertEqual(decision["version"], "b01_repair_2")
        revision = sol.requests[-1]
        self.assertEqual(revision["draft_history"][0]["tested_turn"], 3)
        self.assertEqual([x["request"]["symbol"] for x in revision["evidence_so_far"]["excerpts"]],
                         ["answers", "finish_action"])
        self.assertIn("def finish_action", revision["evidence_so_far"]["excerpts"][1]["excerpt"])
        draft = revision["latest_verification"]["target_results"][f"{task}@3"]["draft"]
        self.assertEqual(draft["official_checks"]["outcome"], "answer_check_only_failed")
        self.assertEqual(draft["trace"]["writes"][0]["confirmed_writes"], 1)
        self.assertEqual(draft["trace"]["submission"]["arguments_sample"], [{"answer": 123}])
        self.assertNotIn("private expected answer", json.dumps(revision))
        accepted = read(self.root / "rounds/b01/repair/accepted_patch.json")
        self.assertEqual([(edit["base"], edit["version"]) for edit in accepted["changes"]],
                         [("start", "b01_repair_1"), ("b01_repair_1", "b01_repair_2")])
        self.assertIn("# repair revised", resource_text(self.root / "versions/b01_repair_2", "programs.py"))

    def test_structured_skill_edits_reject_an_overlong_shared_hint_and_offer_a_scoped_rule(self):
        parent = self.root / "versions/start"
        old = resource_text(parent, "catalog.skills")
        def edit(new):
            return [{"resource": "catalog.skills", "old": old, "new": json.dumps(new)}]
        with self.assertRaisesRegex(ValueError, "shared handoff skill"):
            materialize(parent, self.root / "invalid", edit({"handoff": "a" * 241}), ["skills"])
        rules = {"resolve_partial_write": {
            "stages": ["action"], "signals": ["api_conflict"], "text": "Resolve the conflicted item and keep successful writes."
        }}
        destination = self.root / "valid"
        self.assertEqual(materialize(parent, destination, edit({"rules": rules}), ["skills"]), ["skills"])
        self.assertEqual(read(destination / "catalog.json")["skills"]["rules"], rules)

    def test_run_resumes_after_selection_and_only_tests_the_winner(self):
        class InterruptedTrials(SimulatedTrials):
            interrupted = False

            def run(self, version, tasks, seed, out, references=None):
                if out.parent.name == "test_normal" and not self.interrupted:
                    self.interrupted = True
                    raise RuntimeError("test service interrupted")
                return super().run(version, tasks, seed, out, references)

        tasks = self.plan["batches"][0]
        self.plan["batches"] = [tasks]
        runner, sol = InterruptedTrials(self.root, {tasks[0]}), ScriptedSol()
        with self.assertRaisesRegex(RuntimeError, "test service interrupted"):
            run_experiment(self.root, self.plan, runner, lambda: sol)
        selected = read(self.root / "selected.json")["selected"]
        self.assertEqual(selected, "b01_efficiency_1")
        batch = read(self.root / "rounds/b01/completed.json")
        self.assertEqual((batch["initial_version"], batch["resample_version"]), ("start", "b01_repair_1"))
        self.assertEqual((batch["initial_seed"], batch["resample_seed"]),
                         (self.plan["execution_seed"], self.plan["execution_seed"] + 1))
        count = len(runner.calls)
        def no_optimizer():
            self.fail("A completed training run requested a new Sol client")
        final = run_experiment(self.root, self.plan, runner, no_optimizer)
        self.assertEqual(final["selected"], selected)
        self.assertEqual([(name, version, len(ids)) for name, version, ids, _, _ in runner.calls[count:]],
                         [(selected, selected, 39), (selected, selected, 390)])
        self.assertEqual(run_experiment(self.root, self.plan, runner, no_optimizer), final)
        self.assertEqual(len(runner.calls), count + 2)

    def test_paired_dev_outcomes_compare_costs_on_the_same_successful_tasks(self):
        def results(flags, costs):
            return {task: dict(task_id=task, success=ok, total_tokens=cost, seed=3, conditions=["Jev", {}])
                    for task, ok, cost in zip("abcde", flags, costs)}
        start = results([True, False, True, True, False], [10, 20, 30, 40, 50])
        candidate = results([True, True, False, False, False], [16, 15, 25, 35, 45])
        self.assertEqual(paired_outcomes(start, candidate), {
            "both_passed": 1, "gained": 1, "lost": 2, "both_failed": 1,
            "all_tokens_start_then_candidate": [150, 136], "both_passed_tokens_start_then_candidate": [10, 16]})
        candidate["d"]["seed"] += 1
        with self.assertRaisesRegex(RuntimeError, "Unmatched"):
            paired_outcomes(start, candidate)

    def test_dev_ranking_prioritizes_task_passes_then_complete_scenarios_then_cost(self):
        tasks = [f"{scene}_{i}" for scene in "abc" for i in (1, 2, 3)]
        complete = {"a_1", "a_2", "a_3", "b_1", "c_1"}
        profiles = {"start": (complete - {"c_1"}, 1),
                    "spread": ({"a_1", "a_2", "b_1", "b_2", "c_1"}, 2),
                    "costly": (complete, 20), "chosen": (complete, 15), "later": (complete, 15)}
        class Trials:
            def run(self, version, ids, seed, out):
                passed, cost = profiles[version]
                return {t: dict(task_id=t, seed=seed, conditions=["Jev", {}], success=t in passed,
                                total_tokens=cost) for t in ids}
        self.plan["evaluation"]["validation_normal"] = tasks
        for count, expected in ((2, "spread"), (3, "costly"), (5, "chosen")):
            with self.subTest(expected=expected):
                save(self.root / "trained.json", {"candidates": list(profiles)[:count]})
                result = evaluate(self.root, self.plan, Trials(), "dev")
                self.assertEqual(result["selected"], expected)
                self.assertEqual(result["scores"]["spread"]["sgc"], 0)
                self.assertEqual(result["scores"]["start"]["sgc"], 1/3)

    def test_efficiency_excludes_previous_repair_diagnoses_from_stage_reads(self):
        class HistorySol(ScriptedSol):
            def generate(self, request):
                raw, inp, out = super().generate(request)
                msg = json.loads(raw)
                if request["phase"] == "efficiency":
                    self.saw.append(request)
                    if request["turn"] == 1:
                        msg = {"action": "inspect", "reads": [{"index": "stages", "lines": 1}]}
                return json.dumps(msg), inp, out

        self.plan["batches"] = self.plan["batches"][:1]
        target = self.plan["batches"][0][0]
        self.plan["limits"]["efficiency"]["reads"] = 16
        runner, sol = SimulatedTrials(self.root, {target}), HistorySol()
        sol.saw = []
        train(self.root, self.plan, runner, sol)
        self.assertEqual(sol.saw[0]["completed_training_stages"], 0)
        window = sol.saw[1]["requested_evidence"][0]
        self.assertEqual((window["completed_stages"], window["excerpt"]), (0, ""))
        self.assertEqual(sol.saw[2]["focus"]["reuse"]["runtime_bindings"], ["records", "field"])
        self.assertEqual(sol.saw[2]["remaining_budget"]["reads"], 15)
        receipt = read(self.root / "rounds/b01/efficiency/decision.json")
        self.assertEqual((receipt["outcome"], receipt["sol_usage"]["reads"]), ("accepted", 1))

    def test_native_campaign_score_contains_trace_costs_and_program_use(self):
        task = "scene_1"
        out = self.root / "trial"
        folder = out / "semantic" / task
        save(folder / "result.json", dict(task_id=task, seed=8, success=True, input_tokens=30, output_tokens=4,
             api_calls=2, error=None, seconds=2.0, execution_model="Jev", execution_settings={},
             campaign_evaluation=dict(success=True, total_tokens=35, jev_choices=1, open_calls=1)))
        events = [{"event": "task", "instruction": "count rows"},
                  {"event": "model", "operation": "decide", "response": {"input_tokens": 10, "readout_tokens": 1}},
                  {"event": "model", "operation": "generate", "response": {"input_tokens": 20, "output_tokens": 4}},
                  {"event": "program_run", "program": "count_rows", "output": "r2"},
                  {"event": "native_operation", "sources": {"r2": {}}}]
        (folder / "trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
        runner = NativeTrials(self.root, self.root, "unused", "")
        rows = runner.run("start", [task], 8, out)
        self.assertEqual(runner.run("start", [task], 8, out, prefix_references={task: {"folder": "other"}}), rows)
        self.assertNotIn("trial_prefixes", read(out / "sample.json"))
        totals = score(rows)
        execution = totals["execution"]
        self.assertEqual(totals["online_tokens"], 35)
        self.assertEqual((totals["tgc"], totals["sgc"]), (1, None))
        self.assertEqual([execution[k] for k in ("input_tokens", "generation_tokens", "readout_tokens",
                                                 "total_model_calls", "program_outputs_used_by_api")], [30, 4, 1, 2, 1])
        self.assertEqual(execution["program_events"], {"count_rows": 1})
        self.assertEqual(rows[task]["trace_lines"]["most_expensive_call"]["line"], 3)

    def test_efficiency_only_compares_target_cost_and_preserves_every_success(self):
        class ExpensiveOffTarget(SimulatedTrials):
            def run(self, version, tasks, seed, out, references=None):
                rows = super().run(version, tasks, seed, out, references)
                for task, row in rows.items():
                    if version == "efficiency" and task != "target":
                        row.update(total_tokens=6000, open_calls=9, programs={"alternate_route": 2})
                return rows

        runner = ExpensiveOffTarget(self.root, set())
        current = runner.run("start", ["target", "other"], 3, self.root / "current")
        past = runner.run("start", ["old"], 2, self.root / "old")
        for loss in (None, "other", "old"):
            with self.subTest(loss=loss):
                runner.break_old = loss
                ok, _, retained, evidence = verify("efficiency", runner, "start", "efficiency", current,
                                                   successes(past), ["target"], self.root / str(loss))
                self.assertEqual(evidence["target_tokens"], [100, 60])
                self.assertEqual(evidence["repeat_tokens"], [100, 60])
                self.assertEqual(set(evidence["target_usage"]), {"target@3", "target@4"})
                self.assertEqual(ok, loss is None)
                if ok:
                    self.assertEqual(set(retained), {"target@3", "target@4", "other@3", "old@2"})
                    self.assertEqual(retained["other@3"], current["other"])
                    self.assertEqual(retained["old@2"], past["old"])
                    self.assertEqual(evidence["local_outcomes"], {"unchanged": 2})
                    self.assertFalse(any("old" in tasks and not replay and ver == "efficiency"
                                         for _, ver, tasks, replay, _ in runner.calls))
                    self.assertEqual(evidence["lost"], [])
                else:
                    self.assertEqual(evidence["lost"], ["other@3" if loss == "other" else "old@2"])

    def test_efficiency_saving_must_repeat_on_the_declared_targets(self):
        class OneSeedSaving(SimulatedTrials):
            def run(self, version, tasks, seed, out, references=None):
                rows = super().run(version, tasks, seed, out, references)
                if version == "efficiency" and seed == 4:
                    rows["target"]["total_tokens"] = 100
                return rows

        runner = OneSeedSaving(self.root, set())
        current = runner.run("start", ["target"], 3, self.root / "current")
        ok, drafts, _, evidence = verify("efficiency", runner, "start", "efficiency", current,
                                         successes(current), ["target"], self.root / "d")
        self.assertFalse(ok)
        self.assertEqual(evidence["repeat_tokens"], [100, 100])
        self.assertEqual(evidence["target_results"]["target@3"]["draft"]["total_tokens"], 60)
        self.assertEqual(evidence["target_results"]["target@4"]["draft"]["total_tokens"], 100)
        self.assertEqual(drafts["target@4"]["seed"], 4)

    def test_efficiency_measures_repeated_savings_by_scenario_after_full_runs(self):
        class ScenarioTrials(SimulatedTrials):
            def run(self, version, tasks, seed, out, references=None):
                rows = super().run(version, tasks, seed, out, references)
                if version == "efficiency":
                    for task, row in rows.items():
                        row["total_tokens"] = self.costs[task][seed - 3]
                return rows

        cases = {
            "one task": ({"a_1": (60, 60)}, ["a"], False),
            "two siblings": ({"a_1": (60, 60), "a_2": (60, 60)}, ["a"], False),
            "all saving comes from one scenario": ({"a_1": (60, 60), "b_1": (100, 110)}, ["a"], False),
            "a different scenario saves on each seed": ({"a_1": (60, 110), "b_1": (110, 60)}, [], False),
            "two repeatable savings": (
                {"a_1": (60, 70), "a_2": (115, 105), "b_1": (70, 80), "c_1": (105, 105)}, ["a", "b"], True
            ),
        }
        for index, (name, (costs, saving_scenarios, accepted)) in enumerate(cases.items()):
            with self.subTest(name=name):
                runner = ScenarioTrials(self.root, set())
                runner.costs = costs
                current = runner.run("start", list(costs), 3, self.root / "current")
                ok, _, _, evidence = verify("efficiency", runner, "start", "efficiency", current, {},
                                            list(costs), self.root / str(index), min_saving_scenarios=2)
                self.assertEqual(ok, accepted)
                self.assertEqual(evidence["scenarios_with_repeated_savings"], saving_scenarios)
                self.assertLess(evidence["target_tokens"][1], evidence["target_tokens"][0])
                self.assertLess(evidence["repeat_tokens"][1], evidence["repeat_tokens"][0])
                self.assertEqual(set(evidence["scenario_tokens"]), {"3", "4"})
                self.assertTrue(any(name == "repeat_draft" and tasks == set(costs)
                                    for name, _, tasks, _, _ in runner.calls))
                if not accepted:
                    self.assertEqual(evidence["reason"], "too few distinct scenarios saved tokens on both seeds")

    def test_undetermined_old_step_is_reported_without_becoming_an_official_pass_or_a_veto(self):
        class Trials(SimulatedTrials):
            def retain(self, parent, version, rows, out):
                return {t: {"task_id": t, "seed": r["seed"], "status": "undetermined"} for t, r in rows.items()}

        runner = Trials(self.root, {"new"})
        current = runner.run("start", ["new"], 3, self.root / "current")
        old = runner.run("start", ["old"], 2, self.root / "old")
        ok, _, retained, evidence = verify("repair", runner, "start", "draft", current, successes(old),
                                           ["new"], self.root / "verify")
        self.assertTrue(ok)
        self.assertEqual(evidence["lost"], [])
        self.assertEqual(evidence["undetermined"], ["old@2"])
        self.assertEqual(retained["old@2"], old["old"])

    def test_old_success_is_protected_even_if_absent_from_new_batch_or_original_program_users(self):
        runner = SimulatedTrials(self.root, {"new"})
        current = runner.run("start", ["new"], 3, self.root / "current")
        old = runner.run("start", ["previous"], 2, self.root / "old")
        runner.break_old = "previous"
        ok, _, _, info = verify("repair", runner, "start", "draft", current, successes(old), ["new"],
                                self.root / "draft")
        self.assertFalse(ok)
        self.assertEqual(info["target_passed"], ["new"])
        self.assertEqual(info["lost"], ["previous@2"])
        self.assertTrue(any(t == {"previous"} and replay for _, _, t, replay, _ in runner.calls))

    def test_three_components_count_on_the_resulting_patch_against_its_parent(self):
        parent = self.root / "versions/start"
        first = self.root / "first"
        names = ("state.py", "programs.py", "choices.py", "harness.py")
        source = {name: (parent / name).read_text(encoding="utf8") for name in names}
        edits = [{"resource": name, "old": text, "new": "# Draft edit\n" + text}
                 for name, text in source.items()]
        self.assertEqual(materialize(parent, first, edits[:3], ["state", "programs", "candidates"]),
                         ["candidates", "programs", "state"])
        with self.assertRaisesRegex(ValueError, "three components"):
            materialize(parent, self.root / "invalid", edits[3:], ["executor"], base=first)
        revert = {"resource": "state.py", "old": edits[0]["new"], "new": edits[0]["old"]}
        revision = materialize(parent, self.root / "revision", [revert, edits[3]],
                               ["programs", "candidates", "executor"], base=first)
        self.assertEqual(revision, ["candidates", "executor", "programs"])
        self.assertEqual(materialize(first, self.root / "next_category", edits[3:], ["executor"]), ["executor"])

    def test_paid_turn_caps_include_interrupted_calls_and_resume(self):
        sol = ScriptedSol()
        out = self.root / "ledger"
        caps = phase_limits("repair", {"calls": 3, "input": 1, "output": 1, "drafts": 2})
        self.assertEqual(caps, {"turns": 3, "drafts": 2})
        self.assertEqual(budgeted_turn(sol, out, 1, caps, "", {})["action"], "skip")
        self.assertEqual(budgeted_turn(sol, out, 1, caps, "", {})["action"], "skip")
        self.assertEqual(sol.calls, 1)
        save(out / "turn_02.json", {"input_tokens": None, "output_tokens": None, "reserved": True})
        self.assertEqual(budgeted_turn(sol, out, 2, caps, "", {})["action"], "invalid")
        self.assertEqual(budgeted_turn(sol, out, 3, caps, "", {})["action"], "skip")
        with self.assertRaises(BudgetSpent):
            budgeted_turn(sol, out, 4, caps, "", {})
        self.assertEqual(sol.calls, 2)

    def test_budget_stop_keeps_stage_parent_without_submitting_inference(self):
        runner = SimulatedTrials(self.root, {"new"})
        current = runner.run("start", ["new"], 3, self.root / "current")
        sol = ScriptedSol()
        decision = run_phase(self.root, "b01", "repair", "start", current, current, {}, {}, runner, sol,
                             dict(LIMITS["repair"], turns=0))
        self.assertEqual(decision["outcome"], "unchanged")
        self.assertEqual(decision["version"], "start")
        self.assertEqual(sol.calls, 0)
        self.assertIn("turn allowance exhausted", decision["reason"])

    def test_last_turn_preview_is_verified_unless_explicitly_skipped(self):
        class PreviewTrials(SimulatedTrials):
            def probe(self, version, row, request):
                return version

        class PreviewSol(ScriptedSol):
            def generate(self, request):
                reply, inputs, outputs = super().generate(request)
                message = json.loads(reply)
                if request["turn"] == 2:
                    message.update(action="preview", probes=[dict(task="target", before=2, binding={})])
                elif request["turn"] == 3:
                    message = {"action": "skip", "reason": "discard this preview"}
                return json.dumps(message), inputs, outputs

        for batch, turn_limit, accepted in (("turns", 2, True), ("skip", 3, False)):
            with self.subTest(batch=batch):
                runner, sol = PreviewTrials(self.root, {"target"}), PreviewSol()
                current = runner.run("start", ["target", "old"], 3, self.root / batch)
                limits = dict(LIMITS["repair"], turns=turn_limit, drafts=1)
                decision = run_phase(self.root, batch, "repair", "start", current, current, {},
                                     successes(current), runner, sol, limits)
                folder = self.root / "rounds" / batch / "repair" / "draft_1"
                self.assertEqual(read(folder / "preview.json")["prefix_comparisons"][0]["parent"], "start")
                self.assertEqual(decision["outcome"], "accepted" if accepted else "unchanged")
                self.assertEqual(decision["drafts"], 1)
                self.assertEqual(sol.calls, 2 if accepted else 3)
                if accepted:
                    verification = read(folder / "verification.json")
                    self.assertTrue(verification["verified_after_sol_budget"])
                    self.assertEqual(verification["protected"], 1)
                else:
                    self.assertFalse((folder / "verification.json").exists())

    def test_direct_draft_returns_variant_evidence_and_allows_more_probes_before_verification(self):
        class Runner(SimulatedTrials):
            def probe(self, version, row, request):
                return json.dumps({"enumerated": request["wording"] == "second", "computed": True})

        class Sol(ScriptedSol):
            def generate(self, request):
                seen.append(json.loads(json.dumps(request)))
                if request["turn"] == 3:
                    reply = {"action": "probe", "probes": [{**case, "wording": "second"}]}
                elif request["turn"] == 4:
                    reply = {"action": "verify"}
                else:
                    raw, _, _ = super().generate(request)
                    reply = json.loads(raw)
                    if request["turn"] == 2:
                        reply["probes"] = [case]
                return json.dumps(reply), 10, 1

        seen = []
        case = {"task": "target", "before": 2, "wording": "first",
                "expect": {"enumerated": True, "computed": 1, "same_computed_as_recorded": True}}
        runner = Runner(self.root, {"target"})
        current = runner.run("start", ["target", "old"], 3, self.root / "example")
        decision = run_phase(self.root, "b02", "repair", "start", current, current, {}, successes(current),
                             runner, Sol(), {"turns": 4})
        first, second = (payload["requested_evidence"][0] for payload in seen[2:])
        self.assertEqual(first["prefix_comparisons"][0]["expectation_result"],
                         {"enumerated": "different", "computed": "different", "same_computed_as_recorded": "unmeasured"})
        self.assertEqual(second["prefix_comparisons"][0]["expectation_result"]["enumerated"], "matched")
        for payload, page in zip(seen[2:], [first, second]):
            self.assertEqual(payload["pending_preview"], "b02_repair_1")
            self.assertFalse(payload["draft_history"])
            self.assertIn(page["read"], payload["last_draft"]["probe_reads"])
            archive = self.root / "rounds" / page["read"]["trial"]
            self.assertEqual(read(archive)["prefix_comparisons"], page["prefix_comparisons"])
        self.assertEqual((decision["outcome"], decision["drafts"], decision["sol_usage"]["probes"]),
                         ("accepted", 1, 2))

    def test_probe_and_excerpt_resolve_the_exact_earlier_review(self):
        case = {"case": "b01/repair_1/song_1", "task": "song_1", "folder": "earlier", "seed": 4}
        origins = {"current": {"song_1": {"folder": "later"}}, "repair_history": {"song_1": case}}
        request = {"origin": "reviewed", "case": case["case"]}
        self.assertEqual(trace_row(request, origins)["folder"], "earlier")
        with self.assertRaises(ValueError):
            trace_row({**request, "task": "song_2"}, origins)
        with self.assertRaises(ValueError):
            trace_row(request, {"current": origins["current"]})

    def test_read_and_probe_budgets_cover_paging_previews_and_resume(self):
        class Trials(SimulatedTrials):
            interrupted = False

            def probe(self, version, row, request):
                self.probed.append(version)
                return version

            def run(self, version, tasks, seed, out, references=None):
                if out.name == "targets" and not self.interrupted:
                    self.interrupted = True
                    raise RuntimeError("simulator offline")
                return super().run(version, tasks, seed, out, references)

        class ReadingSol(ScriptedSol):
            def generate(self, request):
                normal, _, _ = super().generate(request)
                self.requests.append(request)
                window = {"resource": "state.py", "lines": 2}
                probe = {"task": "target", "before": 2, "binding": {}}
                turn = request["turn"]
                if turn == 1:
                    message = {"action": "inspect", "reads": [window, dict(window, start=3)]}
                elif turn == 2:
                    message = {"action": "inspect", "reads": [dict(window, offset=3)]}
                elif turn in (3, 7):
                    message = dict(probe, action="probe")
                elif turn in (5, 6):
                    message = dict(json.loads(normal), action="preview", probes=[probe] * (2 if turn == 5 else 1))
                elif turn == 8:
                    message = {"action": "verify"}
                else:
                    message = json.loads(normal)
                return json.dumps(message), None, None

        runner, sol = Trials(self.root, {"target"}), ReadingSol()
        runner.probed, sol.requests = [], []
        current = runner.run("start", ["target", "old"], 3, self.root / "current")
        args = (self.root, "quota", "repair", "start", current, current, {}, successes(current), runner, sol,
                {"turns": 8, "reads": 2, "probes": 2, "drafts": 1})
        with self.assertRaisesRegex(RuntimeError, "simulator offline"):
            run_phase(*args)
        decision = run_phase(*args)
        self.assertEqual(decision["outcome"], "accepted")
        self.assertEqual(decision["sol_usage"], {"calls": 8, "reads": 2, "probes": 2, "drafts": 1,
                                                "input": 0, "output": 0, "unsettled": 8})
        self.assertEqual(runner.probed, ["start", "start", decision["version"]])
        self.assertEqual(sol.calls, 8)
        self.assertIn("0 reads remain", sol.requests[2]["requested_evidence"][0]["error"])
        self.assertIn("1 probes remain", sol.requests[5]["requested_evidence"][0]["error"])
        self.assertEqual(sol.requests[-1]["remaining_budget"],
                         {"turns_including_this": 1, "reads": 0, "probes": 0, "drafts": 0})

    def test_reuse_index_locates_an_opened_success_and_a_matching_seed(self):
        a = {"task_id": "a", "instruction": "Spotify total", "programs": {"aggregate_rows": 1}}
        b = {"task_id": "b", "instruction": "Spotify total", "programs": {},
             "trace_lines": {"inference_by_purpose": {"G_binding": {"calls": 1}}}}
        sources = {"protected": {"a@7": a, "a@8": dict(a, programs={}), "b@8": b},
                   "draft": {"unaccepted": dict(a, task_id="unaccepted")}}
        def lookup(query, **values):
            return excerpt(dict(index="successes", query=query, **values), self.root, sources)
        by_program = lookup("Spotify AGGREGATE_rows")
        self.assertEqual(by_program["matching_tasks"], 1)
        self.assertIn("a@7", by_program["excerpt"])
        self.assertIn("b@8", lookup("g_binding")["excerpt"])
        page = lookup("spotify", start=2, lines=1)
        self.assertEqual(page["matching_tasks"], 2)
        self.assertTrue(page["excerpt"].startswith("b@8"))

    def test_success_trace_costs_and_explicit_program_uses(self):
        def inference(operation, cost, purpose=None):
            return dict(event="model", operation=operation, request={"purpose": purpose},
                        response={"input_tokens": cost, "output_tokens": 2, "readout_tokens": 1})

        trace = [inference("decide", 10), {"event": "program_run", "program": "sum", "output": "r2"},
                 {"event": "native_observation", "sources": {"r2[0].amount": {}}},
                 {"event": "native_operation", "sources": {"r2": {}}},
                 {"event": "program_run", "program": "sum", "output": "r4"},
                 inference("generate", 20, "G_binding"), inference("generate", 30, "G_binding")]
        index = landmarks(trace)
        self.assertEqual(index["inference_by_purpose"]["decide"]["output"], 3)
        self.assertEqual(index["inference_by_purpose"]["G_binding"], dict(calls=2, input=50, output=4, first_line=6))
        self.assertEqual(index["program_output_references"]["sum"], {
            "outputs": 2, "with_explicit_use": 1, "example_producer_and_use": [2, 3],
            "example_without_explicit_use": 5})

    def test_changed_menu_rejudges_and_never_consumes_the_recorded_suffix(self):
        trace = self.root / "trace.jsonl"
        req = {"skill": "choose", "options": ["read", "write"]}
        output = {"index": 0, "input_tokens": 30, "output_tokens": 0, "readout_tokens": 1}
        vote = {"event": "model", "operation": "decide", "request": req, "response": output}
        api = {"event": "api", "app": "example", "api": "read", "arguments": {}, "response": {"value": 5}}
        trace.write_text("\n".join(map(json.dumps, [vote, api, vote, vote])), encoding="utf8")
        calls = []
        def live(op, **values):
            calls.append(values)
            return dict(output, index=1)
        replay = PrefixModel(SimpleNamespace(request=live), trace)
        replay.executor = SimpleNamespace(trace=SimpleNamespace(events=[]))
        meter = ModelUsage(replay)
        self.assertEqual(meter.request("decide", **req)["index"], 0)
        replay.executor.trace.events.extend([vote, api])
        self.assertEqual(meter.request("decide", skill="choose", options=["new", "read", "write"])["index"], 1)
        self.assertEqual(meter.request("decide", **req)["index"], 1)
        self.assertEqual((replay.reused, len(calls), meter.tokens), (1, 2, 93))
        other = PrefixModel(SimpleNamespace(request=live), trace)
        other.executor = SimpleNamespace(trace=SimpleNamespace(events=[]))
        other.request("decide", **req)
        other.executor.trace.events.extend([vote, dict(api, response={"value": 6})])
        self.assertEqual(other.request("decide", **req)["index"], 1)
        self.assertIn("changed api", other.summary()["first_change"])


if __name__ == "__main__":
    unittest.main()
