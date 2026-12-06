"""Optimize the AppWorld harness in training batches and select a version on held-out scenarios."""

import argparse
import ast
import errno
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

from active_version import DEFAULT_HISTORY, DEFAULT_RETURNS, DEFAULT_VERSION
from adaptive_choice import review_settings
from optimizer_sol import (BudgetSpent, EFFORT, FILES, LIMITS, MODEL, RESOURCES, ResponsesSol,
                           budgeted_turn, materialize, phase_kind, phase_limits, resource_text, save)
from optimizer_tools import (ARCHIVE, SPLIT, TRAINING_SPLIT_ENV, compact_value, evidence_page, execution_highlights, official_check_summary,
                             public_event, read, target_execution_feedback, training_trace)
from report import TOTAL_FIELDS, collect, summarize


HERE = Path(__file__).resolve().parent
VARIANT_PROBES = """
When drafting a change to program availability or a binding, design examples that could expose a narrow entry.
Attach up to two probes to the edits. Try an independently worded request or another task category with
different sources, keys or value types. Use a nearby contrary intent or incomplete input where that distinction
matters. State the expected behavior before running the example. For contextual alternatives, offering a choice
can be legitimate even when the user would not select it. Probe the behavior the candidate builder actually owns.
If widening eligibility adds a competing operation, try the opposite intent on equally complete inputs. Compare
binding_rank for the intended and competing bindings. This rank is in the program pool before Jev's ballot.
Each probe names a training task and a line (before). For a direct program test, include its binding.
For a live choice, leave the binding to Jev. Use wording to replace the requirement.
Use a different current or previously opened training case when suitable. During repair a reviewed case is
addressable as {"origin":"reviewed","case":"BATCH/PHASE/TASK","before":20,...}. To invent a different category
locally, give wording and synthetic_receipts: an array of {ref,source,value,complete,scope?} replacing ALL prefix
receipts. Its clock comes from the named training prefix. For a pure program, optional expect keys are
enumerated (boolean), computed (exact JSON), and same_computed_as_recorded (boolean). Compare the parent and
draft on identical test inputs. The recorded_binding field shows the same binding on the unmodified prefix.
The direct binding test measures candidate enumeration and computation. Downstream effects, official success
and old-task protection are assessed on real executions. Do not count invented
examples as independent training or held-out successes. Avoid extra probes for an unrelated code change.
For a semantic choice use "choose":true on a probe. The version runs its normal action loop with a fresh
goal, the supplied public receipts and live Jev. No expected binding or family is shown to Jev. Read choices,
selected_binding and selected_output for actual pure execution, or selected_tool and selected_arguments for a
proposed API call. The probe stops before a world call or open generation. "expect" can compare these fields.
This is a conditional decision test. Official trials provide the preceding history and downstream world effects.
A draft carrying probes returns their observations to your next turn before official verification. Explain any
consequential mismatch; revise with base:"draft", run more comparisons with {"action":"probe","probes":[...]},
or verify the pending version with {"action":"verify"}. A draft without probes goes straight to verification.
Use probes before your last turn if you want to act on their results. At the turn limit an outstanding runnable
preview proceeds to normal verification.
"""
PROTOCOL = """
Return one JSON object per turn. Read only supplied training evidence. Drafts start from the phase parent by default.
The current protocol takes precedence over older campaign instructions. Each message costs one Sol turn.
By default only turns have a phase-wide limit. An explicit limit for reads, probes or drafts appears in remaining_budget.
Follow work_this_turn. With 24 turns, aim to diagnose by turn 6 and run the first official draft by turn 8.
After a failed trial, turn its feedback into the next experimentally distinct revision within 4 turns. Use remaining
turns for actual trials while there is a testable repair hypothesis. Add reads to a diagnosis, preview or draft to
get additional evidence on that turn. No separate inspection-only turn is needed for these reads.
inspect: {"action":"inspect","reads":[{"resource":"state.py","start":1,"lines":60},
 {"origin":"current","task":"TASK","start":5,"lines":6,"offset":0}]}. Origins: current, initial, history, draft.
For a named function, use {"resource":"harness.py","symbol":"finish_action"}. Evidence already read stays in
evidence_so_far. Its index retains addresses of older windows. Reuse available excerpts before reading them again.
For a historical pass at a specific seed, use origin "protected" and task "TASK@SEED".
An inspect window {"index":"successes","query":"spotify","start":1,"lines":8} searches the opened successes by
instruction, program name or inference purpose. Each result gives one matching TASK@SEED for inspection or probing.
An inspect window {"index":"stages","start":1,"lines":5} shows previously completed training stages, their chosen
focus, cited evidence, target tasks, reuse rationale, component scope, parent, adopted version and outcome.
Use the task ids to inspect evidence.
Use offset for a long trace event. Up to 4 windows per inspect.
Task summaries include the initial official check classes and operational landmarks. After a full draft trial, read
latest_verification.target_results for the paired official outcome, usage and public trace excerpts for each TASK@SEED.
If `answer_check_only_failed`, the evaluator reported no other failed checks. Preserve the observed state changes
when they pass, and examine the task's required final answer, the submitted arguments and the Jev answer choice.
The feedback includes the actual writes, first changed operation, errors and trace lines. It never gives expected answers.
Use these results to revise the draft for the declared targets. Use origin "draft" with TASK
for the primary run or TASK@SEED for the efficiency repeat run. Resources include catalog.skills and catalog.programs.
Add "code":"draft" to inspect or probe the latest draft. Any action can include a short string "note" for later turns.
probe: {"action":"probe","origin":"draft","task":"TASK","before":10} shows observed shapes, available scopes and
some concrete bindings. Add "binding":{"name":"project_unique","refs":["r1"],"field":"song_id"} to test a
specific pure operation, or "binding":{"tool":"APP__API"} to compare actual API argument candidates without invoking
the API. Probe the layer the patch changes. Use the result to distinguish a missing binding from a wrong Jev selection.
diagnose: {"action":"diagnose","causes":["first cause","second cause"],"focus":"first cause","targets":["TASK"],
 "evidence":"task ids and trace lines","applies_when":"visible condition and a counterexample",
 "reuse":{"operation":"shared operation", "runtime_bindings":["inputs from receipts"], "boundary":"similar case to distinguish"}}.
Summarize the failure mechanisms, then choose one entry from causes as focus. Declare targets once, all from the current batch. Repair targets must have failed,
efficiency targets passed. For both phases include a "reuse" object. Describe the repaired or saved step, shared operation,
runtime bindings and a different example or boundary. Use opened training prefixes when available.
Only the declared efficiency targets are compared on tokens, on two paired seeds. If limits.min_saving_scenarios
is set, select targets from enough distinct scenarios that share the same saving opportunity. Task variants with
the same ID prefix before the last underscore count as one scenario. At least that many of the same scenarios
must show a lower combined cost for their declared targets on both seeds. A single-scene trial can still be run
for evidence. Other current and past successes are compared up to their first local divergence. Only a locally identified
correct-to-wrong change rejects a draft. Unresolved local judgments are listed separately from passes.
Inspect the archived successful prefix using origin "protected" and the local comparison in latest_verification.
If a needed result or binding is missing, change the component that creates it. Use a skill when the available choices
already include a valid way forward. Bind fields, objects and parameters at runtime. Describe the reusable condition
and a similar case that should behave differently. Prefer one small behavior change at the first demonstrated fault.
Keep parsing, selection of the source and criterion, and execution of a write as separate responsibilities. When the
same operation can already be done by a generic program, make that program available with the right inputs instead of
introducing a composite program for the whole task. Never key behavior to task IDs, examples, archived answers or evaluators.
For a skill catalogue with "rules", keep shared scope, binding, progress and handoff text short. Add or refine a
keyed rule under "rules", e.g. {"recover_conflict":{"stages":["action"],"signals":["api_conflict"],"text":"..."}}.
Allowed signals: failed_step, api_conflict, partial_scope, nested_records, multiple_bindings. Each text is up to
240 characters. Rules apply to observable conditions across apps. Earlier experience belongs in the training history.
draft: {"action":"draft","components":["candidates"],"edits":[{"resource":"choices.py","old":"unique text",
 "new":"replacement"}],"prediction":"observable behavior change"}. Valid components: state, programs, candidates,
 skills, executor. The controller verifies each executable draft and promotes the first passing one.
Use "base":"draft" to revise only the faulty part of the latest materialized draft. Edits then refer to its source
and the official run still compares against the original phase parent. Use a parent-based draft for a new approach.
To preview an edit first, use action "preview" with the same fields as "draft". Either can include "probes":
[{"origin":"current","task":"TASK","before":10,"binding":{...}}], at most two. The controller compares the
parent and this draft on those training prefixes. Use a different observed shape or a nearby case outside the proposed
scope when a relevant training prefix is available. Use a cheap preview to check a mechanical hypothesis before a
full task run. {"action":"verify"} tests those exact edits on target and retention tasks. To revise, send
another "preview" or "draft".
When the Sol budget ends, the controller verifies the last pending valid preview itself.
skip: {"action":"skip","reason":"..."} discards pending previews and retains the phase parent. Diagnose before editing.
""" + VARIANT_PROBES


def ids_for(split, role):
    return sorted(f"{scene}_{i}" for scene in split["scenarios"][role] for i in split["instances_per_scenario"])


def runner_env():
    return {**{k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "AZURE_OPENAI_"))},
            "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}


def initialize(root, catalog, returns, seed, budget=None, source=HERE):
    split = read(SPLIT)
    tasks = ids_for(split, "train")
    random.Random(seed).shuffle(tasks)
    count = len(tasks) // 20 * 20
    configured = read(budget) if budget else {}
    configured.setdefault("efficiency", {}).setdefault("min_saving_scenarios", 2)
    limits = {phase: phase_limits(phase, configured.get(phase, {})) for phase in LIMITS}
    root.mkdir(parents=True, exist_ok=False)
    start = root / "versions/start"
    start.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(source / name, start / name)
    library = read(catalog)
    library["skills"].setdefault("rules", {})
    save(start / "catalog.json", library)
    save(root / "public_returns.json", read(returns))
    shutil.copyfile(HERE / "sol_optimizer.md", root / "sol_instructions.md")
    save(root / "plan.json", {"model": MODEL, "effort": EFFORT, "shuffle_seed": seed,
                              "execution_seed": 20261119, "limits": limits,
                              "batches": [tasks[i:i+20] for i in range(0, count, 20)], "tail": tasks[count:],
                              "evaluation": {k: ids_for(split, k) for k in
                                             ("validation_normal", "test_normal", "test_challenge")}})


@contextmanager
def wsl_controller_lock(path):
    distro = path.drive.rsplit("\\", 1)[-1]
    linux_path = "/" + "/".join(path.parts[1:])
    command = ["wsl.exe", "-d", distro, "--", "flock", "-n", linux_path,
               "sh", "-c", "printf 'locked\\n'; cat >/dev/null"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as holder:
        if holder.stdout.readline() != b"locked\n":
            raise RuntimeError(f"Could not acquire the AppWorld controller lock at {path}")
        try:
            yield
        finally:
            # Closing the pipe also releases the actual file lock if this controller exits.
            holder.stdin.close()


@contextmanager
def single_controller(root):
    # A second process could otherwise submit the same paid turn while the first is in flight.
    path = root / "controller.lock"
    stream = path.open("a+b")
    try:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno != errno.EINVAL or not path.drive.lower().startswith(("\\\\wsl.localhost\\", "\\\\wsl$\\")):
                    raise
                # The WSL share cannot take a Win32 byte-range lock. Lock the same file in Linux.
                with wsl_controller_lock(path):
                    yield
                return
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        stream.close()


def probe_prefix(root, archive, version, row, request, *, service=None):
    code = root / "versions" / version
    command = [sys.executable, str(HERE / "optimizer_tools.py"), "probe",
                          "--version-dir", str(code), "--catalog", str(code / "catalog.json"),
                          "--run", str(Path(row["folder"]).parent), "--task", row["task_id"],
                          "--before", str(request["before"]), "--binding", json.dumps(request.get("binding")),
                          "--archive-root", str(archive)]
    if "wording" in request:
        command.extend(["--wording", request["wording"]])
    if request.get("choose") is True:
        if service is None:
            raise ValueError("A live Jev choice needs an available inference service")
        command.extend(["--live-choice", *service, "--returns", str(root / "public_returns.json")])
    input_data = None
    if "synthetic_receipts" in request:
        if not isinstance(request["synthetic_receipts"], list):
            raise ValueError("synthetic_receipts must be a list")
        command.append("--synthetic-receipts")
        input_data = json.dumps(request["synthetic_receipts"], ensure_ascii=False)
    job = subprocess.run(command, input=input_data, text=True, encoding="utf8", capture_output=True, env=runner_env())
    if job.returncode:
        return json.dumps({"execution_error": job.stderr or job.stdout, "exit_code": job.returncode},
                          ensure_ascii=False)
    return job.stdout


class NativeTrials:
    def __init__(self, root, archive, node, ports, *, semantic_judge=None, adaptive_review=False):
        self.root, self.archive, self.node, self.ports = root, archive, node, ports
        self.semantic_judge = semantic_judge
        self.adaptive_review = adaptive_review

    def run(self, version, tasks, seed, out, references=None, *, prefix_references=None, execution_settings=None):
        tasks = sorted(set(tasks))
        if not tasks:
            return {}
        out.mkdir(parents=True, exist_ok=True)
        spec = {"tasks": tasks, "version": version, "seed": seed, "replay": bool(references)}
        if execution_settings is None and self.adaptive_review:
            execution_settings = read(self.archive / "configuration.json")["execution"]
        review = review_settings(execution_settings or {})
        if review:
            spec["step_review"] = review
        if prefix_references:
            prefixes = {t: prefix_references[t]["folder"] for t in tasks if t in prefix_references}
            if prefixes:
                spec["trial_prefixes"] = prefixes
        sample = out / "sample.json"
        if sample.exists():
            previous = read(sample)
            if {k: v for k, v in previous.items() if k != "trial_prefixes"} != {
                    k: v for k, v in spec.items() if k != "trial_prefixes"}:
                raise ValueError(f"Different trial already occupies {out}")
            # Finish interrupted trials with their original prefix choice, including older cold runs.
            spec = previous
        source = self.root / "versions" / version
        save(sample, spec)
        shutil.copyfile(source / "catalog.json", out / "catalog.json")
        shutil.copyfile(self.root / "public_returns.json", out / "public_returns.json")
        arm = out / "semantic"
        if any(not (arm / t / "result.json").exists() for t in tasks):
            error_file = arm / "candidate_error.json"
            if error_file.is_file():
                raise CandidateError(read(error_file)["error"])
            cmd = [sys.executable, str(HERE / "run_pilot.py"), "--version-dir", str(source), "--arm", "semantic",
                   "--out", str(out), "--archive-root", str(self.archive), "--seed", str(seed),
                   "--node", self.node, "--ports", self.ports]
            if review:
                cmd.extend(["--step-review-threshold", str(review["step_review_threshold"]),
                            "--step-review-thinking-budget", str(review["step_review_thinking_budget"])])
            if references:
                index = out / "replay_index.json"
                save(index, {t: references[t]["folder"] for t in tasks})
                cmd.extend(["--replay-index", str(index)])
            elif prefixes := spec.get("trial_prefixes"):
                index = out / "trial_replay_index.json"
                save(index, prefixes)
                cmd.extend(["--trial-replay-index", str(index)])
            limit = read(self.archive / "configuration.json")["execution"]["timeout_seconds"]
            # A component can loop without producing any trace, model request or API call.
            # Allow startup and scoring in addition to the existing per-task wall-clock limit.
            missing = sum(not (arm / t / "result.json").is_file() for t in tasks)
            timeout = missing * (limit + 60)
            try:
                for delay in (0, 4, 12, 30):
                    if delay:
                        time.sleep(delay)
                    attempt = subprocess.run(cmd, env=runner_env(), timeout=timeout)
                    if attempt.returncode != 2 or not (arm / "incomplete.json").is_file():
                        break
            except subprocess.TimeoutExpired as exc:
                if any((arm / t / "infrastructure.json").is_file() for t in tasks
                       if not (arm / t / "result.json").is_file()):
                    raise RuntimeError("Official environment or model timed out during sampling") from exc
                message = f"Candidate did not return before the task deadline and startup allowance ({timeout}s)."
                save(error_file, {"error": message, "tasks": tasks})
                raise CandidateError(message) from exc
            if attempt.returncode == 3 and error_file.is_file():
                raise CandidateError(read(error_file)["error"])
            attempt.check_returncode()
        rows = {}
        for task in tasks:
            folder = arm / task
            score = read(folder / "result.json")
            if score["task_id"] != task or score["seed"] != seed or type(score["success"]) is not bool:
                raise ValueError(f"Incomplete official score for {task}")
            metrics = collect(folder, trace_index=True)
            rows[task] = {k: metrics[k] for k in (*TOTAL_FIELDS, "task_id", "instruction", "status", "programs",
                                                  "handoffs", "menu_stages", "seconds", "trace_lines")}
            rows[task].update(score["campaign_evaluation"])
            if "retention_replay" in score:
                rows[task]["replay"] = score["retention_replay"]
            rows[task].update(seed=seed, version=version, folder=str(folder.resolve()),
                              conditions=[score["execution_model"], score["execution_settings"]])
        return rows

    def probe(self, version, row, request):
        return probe_prefix(self.root, self.archive, version, row, request,
                            service=(self.node, self.ports.split(",")[0]))

    def judge(self, request, out):
        from jev_harness.transport import Worker

        cfg = read(self.archive / "deployment/connections.json")["model_nodes"][self.node]
        cfg["args"] += ["--attach-port", self.ports.split(",")[0]]
        worker = Worker(cfg, out / "jev.stderr.log")
        try:
            profile = worker.request("info")["profile"]["model"]
            answer = worker.request("decide", **request)
            return {"model": profile, **{k: answer[k] for k in ("index", "input_tokens", "output_tokens",
                                                                "readout_tokens") if k in answer}}
        finally:
            worker.close()

    def replay_retention(self, parent, version, rows, out):
        out.mkdir(parents=True, exist_ok=True)
        spec = {"directories": [str(self.root / "versions" / v) for v in (parent, version)],
                "archive": str(self.archive), "returns": str(self.root / "public_returns.json"),
                "node": self.node, "ports": list(dict.fromkeys(int(port) for port in self.ports.split(","))),
                "references": {t: {k: r[k] for k in ("folder", "seed", "conditions")} for t, r in rows.items()}}
        if self.semantic_judge is not None:
            spec["defer_judgment"] = True
        file = out / "comparison.json"
        if file.exists():
            # A service port may be reassigned when resuming the same comparison.
            previous = read(file)
            if any(previous.get(k) != spec.get(k) for k in (
                    "directories", "references", "archive", "returns", "defer_judgment")):
                raise ValueError(f"Different local comparison already occupies {out}")
        save(file, spec)
        if any(not (out / t / "local.json").is_file() for t in rows):
            command = [sys.executable, str(HERE / "optimizer_retention.py"), str(file)]
            attempt = subprocess.run(command, env=runner_env())
            if attempt.returncode == 2:
                attempt = subprocess.run(command, env=runner_env())
            attempt.check_returncode()
        return {t: read(out / t / "local.json") for t in rows}

    def retain(self, parent, version, rows, out):
        results = self.replay_retention(parent, version, rows, out)
        if self.semantic_judge is None:
            return results
        from optimizer_sol_judge import finish_retention_judgments

        return finish_retention_judgments(results, self.semantic_judge, {t: out / t for t in results})


class CandidateError(Exception):
    """The edited harness could not execute a trial. Sol may revise it within this phase."""


def pair_key(row):
    return f"{row['task_id']}@{row['seed']}"


def successes(rows):
    return {pair_key(row): row for row in rows.values() if row["success"]}


def public_row(row):
    return {k: v for k, v in row.items() if k not in {"folder", "conditions"}}


def training_case(row):
    case = public_row(row)
    if checks := official_check_summary(row):
        case["official_checks"] = checks
    _, trace = execution_highlights(row)
    landmarks = ("first_api_error", "last_feedback", "repeated_feedback", "execution_error", "last_choice", "last_data_operation",
                 "writes", "confirmed_writes_by_tool", "submission")
    case["observed"] = {k: trace[k] for k in landmarks if k in trace}
    return case


def token_sum(rows):
    return sum(r["total_tokens"] for r in rows.values())


def scenario_token_pairs(parents, drafts):
    totals = defaultdict(lambda: [0, 0])
    for task, parent in parents.items():
        scene = parent["task_id"].rsplit("_", 1)[0]
        totals[scene][0] += parent["total_tokens"]
        totals[scene][1] += drafts[task]["total_tokens"]
    return dict(sorted(totals.items()))


def target_usage(parents, candidates):
    fields = ("total_tokens", "input_tokens", "generation_tokens", "readout_tokens", "open_calls",
              "jev_choices", "programs", "handoffs")
    pairs = {}
    for task, parent in parents.items():
        pairs[pair_key(parent)] = {
            side: {field: row[field] for field in fields if field in row}
            for side, row in (("parent", parent), ("draft", candidates[task]))
        }
    return pairs


def check_pairs(originals, new):
    for k, a in originals.items():
        b = new[k]
        if pair_key(a) != pair_key(b) or a["conditions"] != b["conditions"]:
            raise RuntimeError("Unmatched execution settings for " + a["task_id"])


def verify(phase, runner, parent, version, current, protected, targets, out, *, min_saving_scenarios=None):
    """Official full runs for targets. First-divergence comparisons for other observed successes."""
    selected = {t: current[t] for t in targets}
    seed = next(iter(selected.values()))["seed"]
    trials = runner.run(version, targets, seed, out / "targets")
    check_pairs(selected, trials)
    evidence = {"target_passed": [t for t, r in trials.items() if r["success"]],
                "target_tokens": [token_sum(selected), token_sum(trials)],
                "target_results": target_execution_feedback(selected, trials)}
    if phase == "efficiency":
        evidence["target_usage"] = target_usage(selected, trials)
        first_costs = scenario_token_pairs(selected, trials)
        evidence["scenario_tokens"] = {str(seed): first_costs}
        if min_saving_scenarios is not None:
            evidence["min_saving_scenarios"] = min_saving_scenarios
    if not all(r["success"] for r in trials.values()):
        return False, trials, {}, {**evidence, "reason": "target did not pass"}
    checked = successes(trials)
    protected.update(successes(current))
    if phase == "efficiency":
        if token_sum(trials) >= token_sum(selected):
            return False, trials, {}, {**evidence, "reason": "target tokens did not decrease"}
        # Confirm the target cost on a second paired seed. Both sides run cold.
        again = runner.run(parent, targets, seed + 1, out.parent / "repeat_parent")
        protected.update(successes(again))
        revised = runner.run(version, targets, seed + 1, out / "repeat_draft")
        check_pairs(again, revised)
        evidence["repeat_tokens"] = [token_sum(again), token_sum(revised)]
        repeat_costs = scenario_token_pairs(again, revised)
        evidence["scenario_tokens"][str(seed + 1)] = repeat_costs
        evidence["target_usage"].update(target_usage(again, revised))
        evidence["target_results"].update(target_execution_feedback(again, revised))
        trials.update({pair_key(r): r for r in revised.values()})
        if (not all(r["success"] for r in [*again.values(), *revised.values()])
                or token_sum(revised) >= token_sum(again)):
            evidence["repeat_failed"] = [pair_key(row) for row in revised.values() if not row["success"]]
            return False, trials, {}, {**evidence, "reason": "paired cost saving did not repeat"}
        saving_scenarios = [scene for scene, (old, new) in first_costs.items()
                            if new < old and repeat_costs[scene][1] < repeat_costs[scene][0]]
        evidence["scenarios_with_repeated_savings"] = saving_scenarios
        if min_saving_scenarios is not None and len(saving_scenarios) < min_saving_scenarios:
            return False, trials, {}, {**evidence, "reason": "too few distinct scenarios saved tokens on both seeds"}
        checked.update(successes(revised))

    return retain_successes(runner, parent, version, protected, checked, out, evidence, trials)


def confirm_shared_stop(runner, parent, version, original, comparison, draft_trial, out):
    from optimizer_batches import ServiceTrials

    task, seed = original["task_id"], original["seed"]
    official = {}
    result = {**comparison, "official_trials": official}

    def score(side, expected_version, row):
        def matches(row):
            return (row is not None and row.get("task_id") == task and row.get("seed") == seed
                    and row.get("version") == expected_version and row.get("conditions") == original["conditions"]
                    and type(row.get("success")) is bool)

        if not matches(row):
            try:
                options = ({"execution_settings": original["conditions"][1]}
                           if isinstance(runner, (NativeTrials, ServiceTrials)) else {})
                row = runner.run(expected_version, [task], seed, out / side, **options).get(task)
            except CandidateError as error:
                official[side] = {"version": expected_version, "status": "execution_error", "error": str(error)}
                return None
        if not matches(row):
            official[side] = {"version": expected_version, "status": "unmatched_official_score",
                              "expected_conditions": original["conditions"],
                              "observed": {k: v for k, v in (row or {}).items()
                                           if k in ("task_id", "seed", "version", "conditions")}}
            return None
        official[side] = {k: row[k] for k in ("task_id", "seed", "version", "success", "status", "folder") if k in row}
        if checks := official_check_summary(row):
            official[side]["official_checks"] = checks
        return row

    revised = score("draft", version, draft_trial)
    if revised is not None and revised["success"]:
        return {**result, "status": "official_success", "success": True}, revised
    reason = "The shared replay ended unfinished and the draft has no matching official result."
    if revised is not None:
        before = score("parent", parent, original)
        if before is not None and before["success"]:
            return {**result, "status": "regression", "reason": "The matched official parent passed and the draft failed."}, None
        reason = ("The draft and parent both failed matched official runs on this formerly successful task."
                  if before is not None else "The draft failed and the parent has no matching official result.")
    return {**result, "reason": reason,
            "next_action": "review_old_task_outcome_or_defer_without_retesting_targets"}, None


def retain_successes(runner, parent, version, protected, checked, out, evidence, trials, *, require_determined=False,
                     replayed_successes=None):
    replayed_successes = replayed_successes or {}
    by_seed = defaultdict(dict)
    for key, row in protected.items():
        if key not in checked and key not in replayed_successes:
            by_seed[row["seed"]][row["task_id"]] = row
    losses, unresolved = {}, {}
    checked_steps = {key: {"status": "official_success", "success": True,
                           **{k: checked[key][k] for k in ("task_id", "seed", "version") if k in checked[key]}}
                     for key in protected if key in checked}
    for key, proof in replayed_successes.items():
        original = protected[key]
        checked_steps[key] = {"task_id": original["task_id"], "seed": original["seed"], "status": "unchanged",
                              "first_change": None, "replay_checkpoints": proof["checkpoints"]}
    judgments_reused = 0
    for old_seed, group in sorted(by_seed.items()):
        rows = runner.retain(parent, version, group, out / f"local_{old_seed}")
        for task, original in group.items():
            key, row = pair_key(original), rows[task]
            checked_steps[key] = row
            if pair_key(row) != key or row["status"] not in {
                    "unchanged", "same_effect", "valid_alternative", "undetermined", "regression"}:
                raise ValueError(f"Incomplete local comparison for {key}")
            judgments_reused += row.get("reused_local_judgments", 0)
            if row["status"] == "regression":
                losses[key] = row
            elif row["status"] == "undetermined":
                unresolved[key] = row
    official, confirmed = {}, {}
    if require_determined and not losses and unresolved:
        trial_scores = {pair_key(row): row for row in trials.values()}
        for key, row in list(unresolved.items()):
            # A shared incomplete end is also identifiable in older records lacking its terminal payload.
            if row.get("first_change", False) is not None or "shared_checkpoints" not in row:
                continue
            original = protected[key]
            folder = out / "protected_official" / str(original["seed"]) / original["task_id"]
            settled, passed = confirm_shared_stop(runner, parent, version, original, row, trial_scores.get(key), folder)
            checked_steps[key] = official[key] = settled
            if passed is not None:
                confirmed[key] = passed
                del unresolved[key]
            elif settled["status"] == "regression":
                losses[key] = settled
                del unresolved[key]
                break
            else:
                unresolved[key] = settled
    outcomes = Counter(row["status"] for key, row in checked_steps.items() if key not in checked)
    evidence.update(protected=len(protected), local_outcomes=dict(outcomes), lost=list(losses),
                    undetermined=list(unresolved), local_feedback=[*losses.values(), *unresolved.values()])
    if official:
        evidence["official_protection"] = official
    if judgments_reused:
        evidence["reused_local_judgments"] = judgments_reused
    if replayed_successes:
        evidence["exact_replays_also_used_for_refresh"] = len(replayed_successes)
    if losses:
        if official.keys() & losses.keys():
            return False, trials, {}, {**evidence, "protected_results": checked_steps,
                                      "reason": "official rerun regressed on a protected task",
                                      "next_action": "inspect_paired_protected_runs_and_revise_draft"}
        return False, trials, {}, {**evidence, "protected_results": checked_steps, "reason": "first step regressed on a protected task",
                                  "next_action": "repair_first_divergent_action_on_protected_task"}
    if require_determined and unresolved:
        if official.keys() & unresolved.keys():
            return False, trials, {}, {**evidence, "protected_results": checked_steps,
                                      "reason": "shared incomplete old task still lacks a verified draft success",
                                      "next_action": "review_old_task_outcome_or_defer_without_retesting_targets"}
        return False, trials, {}, {**evidence, "protected_results": checked_steps, "reason": "first affected step on a protected task remains unresolved",
                                  "next_action": "settle_protected_prefix_or_defer_without_retesting_target_findings"}
    # Local verdicts never become official successes or replace a complete reference trajectory.
    return True, trials, {**protected, **checked, **confirmed}, {**evidence, "reason": "verified"}


def matching_successes(rows, query):
    if not isinstance(query, str):
        raise ValueError("Use plain text to search the success index")
    words = query.casefold().split()
    matches = {}
    for key, row in rows.items():
        programs = ", ".join(row.get("programs", {}))
        purposes = ", ".join(row.get("trace_lines", {}).get("inference_by_purpose", {}))
        entry = f"{key} | {row['instruction']} | programs: {programs} | inference: {purposes}"
        searchable = entry.casefold()
        if all(word in searchable for word in words):
            matches[row["task_id"]] = entry
    return [matches[t] for t in sorted(matches)]


def trial_sources(path):
    manifest = path.with_name("evidence_sources.json")
    if manifest.is_file():
        return read(manifest)
    if path.name != "verification.json":
        return {}
    draft = path.parent.parent if path.parent.name.startswith("recheck_") else path.parent
    stage, batch = draft.parent, draft.parent.parent
    candidate = draft / "targets" / "rows.json"
    sources = {"draft": read(candidate)} if candidate.is_file() else {}
    phase_order = read(batch / "completed.json")["phases"] if (batch / "completed.json").is_file() else []
    before = batch / "initial" / "rows.json"
    for entry in phase_order:
        if entry["phase"] == stage.name:
            break
        before = batch / entry["phase"] / "after_patch" / "rows.json"
    else:
        before = batch / "initial" / "rows.json" if stage.name == "repair_1" else None
    if before and before.is_file() and "draft" in sources:
        sources["current"] = {k: v for k, v in read(before).items() if k in sources["draft"]}
    if path.is_file():
        evidence = read(path)
        keys = set(evidence.get("lost", ())) | set(evidence.get("undetermined", ())) | set(evidence.get("protected_results", ()))
        for key in sorted(keys):
            task, _, seed = key.rpartition("@")
            if not task or not seed.isdigit():
                continue
            local = path.parent / ("local_" + seed)
            for spec in (local / task / "comparison.json", local / "comparison.json"):
                if spec.is_file() and (row := read(spec).get("references", {}).get(task)) and "folder" in row:
                    sources.setdefault("protected", {})[key] = {**row, "task_id": task}
                    break
    return sources


def trace_row(request, origins):
    origin = request.get("origin", "current")
    if origin == "reviewed":
        for case in origins.get("repair_history", {}).values():
            if case["case"] == request.get("case") and case["task"] == request.get("task", case["task"]):
                return {**case, "task_id": case["task"]}
        raise ValueError("Choose an available earlier training review with its matching case and task")
    if origin not in ("current", "initial", "history", "protected", "draft"):
        raise ValueError("Choose an available training trace origin")
    return origins[origin][request["task"]]


def excerpt(read_request, version, origins, *, recordings=None):
    start = max(1, int(read_request.get("start", 1)))
    count = max(1, min(120, int(read_request.get("lines", 20))))
    trial = read_request.get("trial")
    if trial is not None:
        path = origins["trial_files"][trial]
        if read_request.get("index") == "verification_sources":
            manifest = trial_sources(path)
            reads = {side: {task: {"origin": side, "trial": trial, "task": task, "start": 1} for task in rows}
                     for side, rows in manifest.items()}
            return evidence_page(read_request, json.dumps(reads, ensure_ascii=False, indent=2))
        if read_request.get("index") != "verification":
            sources = trial_sources(path)
            side = read_request.get("origin", "draft")
            origins = {side: sources[side]}
    more_lines = None
    if read_request.get("index") == "successes":
        matches = matching_successes(origins["protected"], read_request.get("query", ""))
        content = "\n".join(matches[start - 1:start - 1 + count])
        return evidence_page(read_request, content, matching_tasks=len(matches),
                             more_lines=start + count if start + count <= len(matches) else None)
    if read_request.get("index") == "stages":
        stages = origins["stages"]
        content = "\n".join(json.dumps(stage, ensure_ascii=False) for stage in stages[start - 1:start - 1 + count])
        return evidence_page(read_request, content, completed_stages=len(stages),
                             more_lines=start + count if start + count <= len(stages) else None)
    if read_request.get("index") == "incoming":
        tasks = origins["incoming"][read_request["version"]]
        rows = [(task, record) for task, record in tasks.items()
                if read_request.get("task", task) == task]
        content = "\n".join(json.dumps([t, r], ensure_ascii=False) for t, r in rows[start - 1:start - 1 + count])
        return evidence_page(read_request, content, more_lines=start + count if start + count <= len(rows) else None)
    if read_request.get("index") == "repair_history":
        from optimizer_repair_history import search_reviews
        return search_reviews(read_request, origins["repair_history"], start, count)
    if read_request.get("index") == "findings":
        findings = origins["findings"]
        if key := read_request.get("finding"):
            return evidence_page(read_request, json.dumps(findings[key], ensure_ascii=False, indent=2))
        rows = list(findings.values())
        content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows[start - 1:start - 1 + count])
        return evidence_page(read_request, content, more_lines=start + count if start + count <= len(rows) else None)
    if read_request.get("index") == "source_changes":
        resource = read_request["resource"]
        if symbol := read_request.get("symbol"):
            content = origins["source_definitions"][resource][symbol]
        else:
            content = origins["source_changes"][resource]
        return evidence_page(read_request, content, size=8000)
    if read_request.get("index") == "verification":
        record = read(path if trial is not None else origins["verifications"][read_request["draft"]])
        for key in ("section", "entry", "field"):
            if key in read_request:
                record = record[read_request[key]]
        content = json.dumps(record, ensure_ascii=False, indent=2)
        if "start" in read_request or "lines" in read_request:
            all_lines = content.splitlines()
            more_lines = start + count if start + count <= len(all_lines) else None
            content = "\n".join(all_lines[start - 1:start - 1 + count])
        return evidence_page(read_request, content, more_lines=more_lines)
    if "resource" in read_request:
        source = resource_text(version, read_request["resource"])
        if symbol := read_request.get("symbol"):
            nodes = [node for node in ast.walk(ast.parse(source))
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol]
            if len(nodes) != 1:
                raise ValueError(f"Use a line range to locate {symbol} in {read_request['resource']}")
            node = nodes[0]
            start = node.lineno + start - 1
            count = min(count, node.end_lineno - start + 1) if "lines" in read_request else node.end_lineno - start + 1
            count = max(0, count)
        all_lines = source.splitlines()
        last = node.end_lineno if symbol else len(all_lines)
        if start + count <= last:
            more_lines = int(read_request.get("start", 1)) + count
        lines = all_lines[start - 1:start - 1 + count]
        content = "\n".join(f"{i} {line}" for i, line in enumerate(lines, start))
    else:
        row = trace_row(read_request, origins)
        lines = []
        trace = (recordings or {}).get((row["folder"], row["task_id"]))
        if trace is None:
            trace = training_trace(Path(row["folder"]).parent, row["task_id"])
        for n, event in trace:
            if n >= start + count:
                more_lines = start + count
                break
            if n >= start and (item := public_event(event)):
                lines.append(f"{n} " + json.dumps(item, ensure_ascii=False))
        content = "\n".join(lines)
    return evidence_page(read_request, content, more_lines=more_lines)


def source_index(version):
    result = {}
    for filename in FILES:
        tree = ast.parse(resource_text(version, filename))
        result[filename] = [[n.name, n.lineno] for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    return result


def saved_feedback(path, produce):
    """Return the original result when resuming a tool action Sol already requested."""
    if path.is_file():
        return read(path)
    value = produce()
    save(path, value)
    return value


def remembered_evidence(windows, latest):
    recent = {item.get("id") for item in latest if isinstance(item, dict)}
    index, excerpts = [], []
    characters = 0
    for item in reversed(windows.values()):
        index.append({k: v for k, v in item.items() if k != "excerpt"})
        size = len(item["excerpt"])
        if item["id"] not in recent and characters + size <= 16_000:
            excerpts.append(item)
            characters += size
    return {"index": index, "excerpts": excerpts}


def inspect_windows(requests, path, code, draft_code, origins, windows, *, recordings=None):
    known_by_id = {window["id"]: key for key, window in windows.items()}
    sources, keys = [], []
    for req in requests:
        source = draft_code if req.get("code") == "draft" or req.get("origin") == "draft" else code
        sources.append(source)
        if "id" in req:
            keys.append(known_by_id.get(str(req["id"])))
        else:
            identity = req
            if req.get("index") == "verification" and "trial" not in req:
                # The numeric shorthand denotes the latest recheck; only that file is reusable.
                identity = {**req, "recorded_at": str(origins["verifications"].get(req.get("draft")))}
            keys.append((source.name, json.dumps(identity, sort_keys=True)))

    def get_excerpts():
        output = []
        for req, source, key in zip(requests, sources, keys):
            try:
                if key is None:
                    output.append({"request": req, "error": "Unknown evidence ID"})
                elif key in windows and req.get("index") != "successes":
                    output.append(windows[key])
                else:
                    output.append(excerpt(req, source, origins, recordings=recordings))
            except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
                output.append({"request": req, "error": str(exc)})
        return output

    results = []
    for response, key in zip(saved_feedback(path, get_excerpts), keys):
        if "excerpt" in response:
            known = windows.pop(key, None)
            identifier = known["id"] if known else f"E{len(windows) + 1}"
            response = {**response, "id": identifier, "version": key[0]}
            windows[key] = response
        results.append(response)
    return results


def turn_work(turn, total, focus, pending, last_trial_turn):
    if not focus:
        return ("Diagnose now from the available evidence; attach any further reads."
                if turn >= max(1, total // 4) else "Compare the cases and diagnose one focus.")
    if pending:
        return "Use the returned comparisons to revise, compare a different example, or verify the pending preview."
    if last_trial_turn is None:
        return ("Run the first official draft now; attach any further reads."
                if turn >= max(2, total // 3) else "Build the first executable draft for the chosen focus.")
    if turn >= min(total - 1, last_trial_turn + max(2, total // 6)):
        return "Run the next revised draft now if a testable change remains; attach any further reads."
    return "Use the official feedback to revise the draft. Preserve parts already verified by the trial."


def probe_expectations(result, expected):
    from optimizer_retention import equal

    facts = {k: result[k] for k in ("enumerated", "computed") if k in result}
    decision = result.get("live_choice", {})
    facts.update({k: decision[k] for k in ("outcome", "selected_program", "selected_binding", "selected_output",
                                           "selected_tool", "selected_arguments") if k in decision})
    recorded = result.get("recorded_binding", {})
    if "computed" in result and "computed" in recorded:
        facts["same_computed_as_recorded"] = equal(result["computed"], recorded["computed"])
    comparison = {}
    for key, wanted in expected.items():
        if key not in facts:
            comparison[key] = "unmeasured"
        else:
            comparison[key] = "matched" if equal(facts[key], wanted) else "different"
    return comparison


def preview_edits(runner, parent, version, message, origins):
    comparisons = []
    for probe in message.get("probes", []):
        comparison = {"probe": probe}
        comparisons.append(comparison)
        try:
            row = trace_row(probe, origins)
            for side, code in (("parent", parent), ("draft", version)):
                result = runner.probe(code, row, probe)
                if isinstance(result, str):
                    try:
                        result = json.loads(result)
                    except json.JSONDecodeError:
                        pass
                comparison[side] = result
            if isinstance(probe.get("expect"), dict):
                observed = comparison["draft"]
                comparison["expectation_result"] = probe_expectations(
                    observed if isinstance(observed, dict) else {}, probe["expect"])
        except (KeyError, TypeError, ValueError) as exc:
            comparison["error"] = str(exc)
    return {"version": version, "resources": list(dict.fromkeys(e["resource"] for e in message.get("edits", []))),
            "review_before_trial": True,
            "prefix_comparisons": comparisons}


def saved_preview(root, path, runner, parent, version, message, origins, *, current=None):
    from optimizer_impact import preview_impact

    impact_dir = path.parent / "preview_impact"

    def compare():
        preview = preview_edits(runner, parent, version, message, origins)
        if current is not None:
            preview["batch_impact"] = preview_impact(root, runner.archive, version, current, impact_dir)
        return preview

    preview = saved_feedback(path, compare)
    impact_file = impact_dir / "impact.json"
    if "batch_impact" in preview and impact_file.is_file():
        ref = impact_file.relative_to(root / "rounds").as_posix()
        origins["trial_files"][ref] = impact_file
        preview["batch_impact"]["read"] = {"index": "verification", "trial": ref}
    ref = path.relative_to(root / "rounds").as_posix()
    origins["trial_files"][ref] = path
    return {**preview, "read": {"index": "verification", "trial": ref}}


def run_phase(root, batch, phase, parent, current, initial, history, protected, runner, provider, limits, earlier=(),
              workflow=None):
    from optimizer_review import AccountSol

    context = provider.conversation() if workflow is not None and isinstance(provider, AccountSol) else nullcontext(provider)
    with context as actor:
        return run_category(root, batch, phase, parent, current, initial, history, protected, runner, actor, limits,
                            earlier, workflow)


def run_category(root, batch, phase, parent, current, initial, history, protected, runner, provider, limits, earlier,
                 workflow):
    out = root / "rounds" / batch / phase
    final = out / "decision.json"
    if final.is_file():
        return read(final)
    kind = phase_kind(phase)
    efficiency = kind == "efficiency"
    limits = phase_limits(kind, limits)
    eligible = {t for t, r in current.items() if r["success"] == efficiency}
    reason = "no eligible current tasks"
    if workflow and not workflow.findings and eligible:
        eligible.clear()
        reason = "no actionable opportunity in the individual reviews"
    if workflow and workflow.required_kind and not workflow.has_untried_opportunity():
        eligible.clear()
        reason = f"No untried {workflow.required_kind} finding on the current successful traces"
    chosen, confirmed = parent, {}
    focus, draft_components, drafts = None, [], 0
    draft_limit = limits.get("drafts", limits["turns"])
    reads_used = probes_used = 0
    references = dict(protected)
    notes, latest_edit, pending = [], None, None
    reply_data, last_feedback, draft_rows = [], {}, {}
    verification_files = {}
    trial_files, last_failed_trial = {}, None
    earlier_verification = latest_complete = None
    windows, attempts, proposals = {}, [], {}
    preparation_failures = []
    attempted_rechecks = {}
    duplicate_notices = set()
    last_trial_turn = None
    budget_key = None
    if eligible:
        code = root / "versions" / parent
        instructions = workflow.instructions if workflow else (root / "sol_instructions.md").read_text(encoding="utf8") + "\n" + PROTOCOL
        sources = {"current": current, "initial": initial, "history": history, "protected": references}
        visible_stages = earlier
        if efficiency:
            sources = {origin: {key: row for key, row in rows.items() if row["success"]}
                       for origin, rows in sources.items()}
            visible_stages = [{k: s[k] for k in ("batch", "phase", "focus", "focus_kind", "targets", "outcome", "trial_records", "accepted_trial")
                               if k in s} for s in earlier if s["phase"].startswith("efficiency")]
        info = {"batch": batch, "phase": phase, "limits": limits,
                "current": list(map(training_case, sources["current"].values())),
                "previous_successes": sorted(sources["protected"]), "history_task_ids": sorted(sources["history"]),
                "completed_training_stages": len(visible_stages), "resources": list(RESOURCES), "symbols": source_index(code)}
        if workflow:
            info["reviewed_findings"] = workflow.findings
            if workflow.carried_categories:
                info["carried_categories"] = workflow.carried_categories
                carried = {key for group in workflow.carried_categories for key in group["members"]}
                fields = ("task", "operation", "cause", "expected", "kind", "error_family", "failure_site", "start", "end")
                info["reviewed_findings"] = {
                    key: ({field: finding[field] for field in fields if field in finding}
                          if key in carried else finding) for key, finding in workflow.findings.items()}
            for stage in visible_stages:
                for ref in stage.get("trial_records", ()):
                    trial_files[ref] = root / "rounds" / ref
                if ref := stage.get("accepted_trial"):
                    trial_files[ref] = root / "rounds" / ref
            if not efficiency and (blockers := [{"phase": stage["phase"], "focus": stage["focus"], **stage["blockers"],
                                                "read_trials": [{"index": "verification", "trial": ref}
                                                                for ref in stage.get("trial_records", ())]}
                                               for stage in earlier if stage["batch"] == batch and stage.get("blockers")]):
                info["earlier_trial_blockers"] = blockers
            if workflow.stage_budget is not None:
                budget_key = "stage_budget"
                info[budget_key] = workflow.stage_budget
            elif workflow.repair_turns_left is not None:
                budget_key = "batch_repair"
                info[budget_key] = {
                    "turns_remaining": workflow.repair_turns_left,
                    "officially_passed": sum(r["success"] for r in current.values()),
                    "earlier_categories": [
                        {k: s[k] for k in ("phase", "focus", "targets", "outcome", "reason", "paired")}
                        for s in earlier if s["batch"] == batch and s["phase"].startswith("repair_")]}
        # The final controller step may verify an already paid-for preview after the last Sol turn.
        for turn in range(1, limits["turns"] + 2):
            origins = {**sources, "draft": draft_rows, "stages": visible_stages, "verifications": verification_files,
                       "trial_files": trial_files}
            if workflow and not efficiency:
                origins["repair_history"] = workflow.repair_history
            if workflow:
                origins["findings"] = workflow.findings
            if workflow and not efficiency and workflow.incoming_feedback:
                origins["incoming"] = workflow.incoming_feedback.get("by_version", {})
            remaining = {"turns_including_this": max(0, limits["turns"] - turn + 1)}
            for name, consumed in (("reads", reads_used), ("probes", probes_used), ("drafts", drafts)):
                if name in limits:
                    remaining[name] = limits[name] - consumed
            payload = {**info, "turn": turn, "focus": focus, "components_used": draft_components, "drafts_used": drafts,
                       "latest_verification": last_feedback, "last_draft": latest_edit,
                       "draft_history": attempts, "evidence_so_far": remembered_evidence(windows, reply_data),
                       "work_this_turn": turn_work(turn, limits["turns"], focus, pending, last_trial_turn),
                       "pending_preview": pending["version"] if pending else None,
                       "working_notes": notes[-4:], "requested_evidence": reply_data, "remaining_budget": remaining}
            if workflow:
                if focus:
                    payload["reviewed_findings"] = [workflow.findings[key] for key in focus["members"]]
                    payload["class_trajectory_excerpts"] = workflow.selected_evidence
                    if workflow.selected_sites:
                        payload["focused_sites"] = workflow.selected_sites
                    payload["current"] = [{k: current[t][k] for k in ("task_id", "instruction", "success")}
                                          for t in focus["targets"]]
                    if last_failed_trial is not None:
                        payload["latest_verification"] = last_failed_trial
                    else:
                        payload["latest_verification"] = workflow.feedback_for_sol(last_feedback, earlier_verification)
                else:
                    if efficiency:
                        payload["batch_costs"] = {"successful": {"tasks": len(sources["current"]),
                                                 "online_tokens": token_sum(sources["current"])}}
                        payload["work_this_turn"] = ("Group saving and consolidation opportunities separately. "
                                                     f"Select one {workflow.required_kind or 'supported'} group now. "
                                                     "You may attach source reads.")
                    else:
                        payload["work_this_turn"] = "Group all reviewed findings and select one category now. You may attach source reads."
                        payload["repair_selection"] = workflow.repair_selection
                        if workflow.incoming_feedback:
                            payload["incoming_patch_feedback"] = {k: v for k, v in workflow.incoming_feedback.items()
                                                                  if k != "by_version"}
                    if budget_key is not None:
                        payload["work_this_turn"] += (" Select the assigned kind before drafting or deferring it."
                                                     if workflow.required_kind else " You may stop if no supported improvement remains.")
                if budget_key is not None:
                    budget = info[budget_key]
                    payload[budget_key] = {**budget, "turns_remaining": max(0, budget["turns_remaining"] - turn + 1),
                                           "category_turns_remaining": max(0, limits["turns"] - turn + 1)}
            budget_ended = False
            try:
                message = budgeted_turn(provider, out, turn, limits, instructions, payload)
            except BudgetSpent as exc:
                reason = str(exc)
                if pending is None:
                    break
                budget_ended = True
                message = {"action": "verify"}
            action = message.get("action")
            reply_data = []
            recorded_trial = None
            recheck = None
            method = None
            if isinstance(message.get("note"), str):
                notes.append(message["note"][:1500])
            try:
                if action == "skip":
                    if workflow and workflow.required_kind and focus is None:
                        raise ValueError(f"The successful reviews contain a {workflow.required_kind} opportunity. "
                                         "Group and select it before deciding whether it can be implemented.")
                    if workflow and focus is None and budget_key is None:
                        raise ValueError("Group and select the reviewed findings before deciding whether to skip")
                    reason = str(message.get("reason", "no change proposed"))
                    break
                if action == "inspect" or message.get("reads"):
                    requests = message["reads"]
                    available = remaining.get("reads") if workflow else min(4, remaining.get("reads", 4))
                    if not isinstance(requests, list) or not requests:
                        raise ValueError("Inspect requires a nonempty list of windows")
                    if available is not None and len(requests) > available:
                        raise ValueError(f"{available} reads remain for this request")
                    if any(not isinstance(window, dict) for window in requests):
                        raise ValueError("Each inspect window needs a source or a success index query")
                    reads_used += len(requests)
                    draft_code = root / "versions" / latest_edit["version"] if latest_edit else code
                    reply_data = inspect_windows(requests, out / f"evidence_{turn:02d}.json", code, draft_code,
                                                 origins, windows)
                if action == "inspect":
                    continue
                if action == "probe":
                    if "probes" in message:
                        if latest_edit is None:
                            raise ValueError("Materialize a draft first for a paired comparison")
                        probes = message["probes"]
                        if (not isinstance(probes, list) or not 1 <= len(probes) <= min(2, remaining.get("probes", 2))
                                or any(not isinstance(item, dict) for item in probes)):
                            raise ValueError("Specify one or two prefix requests within the remaining probe allowance")
                        probes_used += len(probes)
                        preview = saved_preview(root, out / f"probe_{turn:02d}.json", runner, parent,
                                                latest_edit["version"], message, origins)
                        latest_edit.setdefault("probe_reads", []).append(preview["read"])
                        reply_data.append(preview)
                        continue
                    if not remaining.get("probes", 1):
                        raise ValueError("Training-prefix probe allowance exhausted")
                    row = trace_row(message, origins)
                    source = latest_edit["version"] if latest_edit and message.get("code") == "draft" else parent
                    probes_used += 1
                    filename = f"probe_{turn:02d}.json" if "reads" in message else f"evidence_{turn:02d}.json"
                    reply_data.append(saved_feedback(out / filename, lambda: runner.probe(source, row, message)))
                    continue
                if workflow and action in ("select", "diagnose") and focus is None:
                    selection = out / "categories.json"
                    recorded = read(selection) if efficiency and selection.is_file() else None
                    focus = workflow.select(message, recorded=recorded)
                    save(selection, focus)
                    continue
                if not workflow and action == "diagnose" and focus is None:
                    targets, causes = message["targets"], message["causes"]
                    if (not isinstance(causes, list) or not all(isinstance(c, str) and c.strip() for c in causes)
                            or message.get("focus") not in causes or not message.get("evidence")
                            or not message.get("applies_when") or not isinstance(targets, list)
                            or not targets or not set(targets) <= eligible):
                        raise ValueError("Choose one focus with evidence and eligible current targets")
                    focus = {k: message[k] for k in ("causes", "focus", "targets", "evidence", "applies_when")}
                    if isinstance(message.get("reuse"), dict):
                        focus["reuse"] = message["reuse"]
                    continue
                corrections = set(message) & {"receipt_sources", "checks", "cost_endpoints"}
                if action == "verify" and workflow and pending is None and not corrections and "evidence" in message:
                    corrections.add("evidence")
                if action == "verify" and workflow and pending is None and not corrections and attempts:
                    verdicts = last_feedback.get("finding_verdicts", {})
                    suggested = {k: v["recheck"]["evidence"][k] for k, v in verdicts.items() if v.get("recheck")}
                    if suggested:
                        message = {**message, "evidence": suggested}
                        corrections.add("evidence")
                    else:
                        recheck = (latest_edit["version"], "completed_trial", attempts[-1]["verification_file"])
                        prior = {"verification_file": attempts[-1]["verification_file"], "reason": last_feedback["reason"],
                                 "next_actions": {k: verdicts[k].get("next_action") for k in
                                                  last_feedback.get("unresolved_findings", ())},
                                 "lost": last_feedback.get("lost", []), "undetermined": last_feedback.get("undetermined", []),
                                 "next_action": last_feedback.get("next_action", "supply_new_cited_evidence_or_revise_or_defer")}
                        if recheck in attempted_rechecks:
                            reason = "same draft and verification request already tried"
                            save(out / f"repeated_check_{turn:02d}.json", {"error": reason, "previous_result": prior})
                            break
                        attempted_rechecks[recheck] = prior
                        reply_data.append(prior)
                        continue
                if action == "verify" and corrections:
                    if not workflow or focus is None or pending is not None or latest_complete is None or (
                            not draft_rows or "finding_verdicts" not in last_feedback):
                        raise ValueError("Refine a check after trying the current draft")
                    if len(corrections) != 1:
                        raise ValueError("Use one verification correction type per request")
                    method = corrections.pop()
                    edits = message[method]
                    # Rewording unstructured feedback supplies no new executable check or observed line.
                    identity = (json.dumps(edits, sort_keys=True) if isinstance(edits, dict) else
                                "unstructured request for " + attempts[-1]["verification_file"])
                    recheck = (latest_edit["version"], method, identity)
                    if method == "evidence" and recheck not in attempted_rechecks:
                        edits = workflow.recheck_evidence(edits, last_feedback["finding_verdicts"], draft_rows)
                        recheck = (latest_edit["version"], method, json.dumps(edits, sort_keys=True))
                    if recheck in attempted_rechecks:
                        reason = "same draft and verification request already tried"
                        reply_data.append({"error": reason, "previous_result": attempted_rechecks[recheck],
                                           "read": last_failed_trial["evidence_access"]["verification"],
                                           "next_action": "defer_category_or_revise_with_new_evidence"})
                        save(out / f"repeated_check_{turn:02d}.json", reply_data[-1])
                        if recheck in duplicate_notices:
                            break
                        duplicate_notices.add(recheck)
                        continue
                    if method == "receipt_sources":
                        focus = workflow.rebind_check_sources(focus, edits, last_feedback["unresolved_findings"],
                                                              draft_rows)
                    elif method == "checks":
                        focus = workflow.refine_checks(focus, edits, last_feedback["unresolved_findings"])
                    elif method == "cost_endpoints":
                        focus = workflow.refine_cost_endpoints(focus, edits, last_feedback["finding_verdicts"])
                    retained = {key: result for key, result in last_feedback["finding_verdicts"].items()
                                if key not in edits}
                    recorded_trial = (draft_rows, last_feedback["impact"], retained)
                    version = latest_edit["version"]
                    pending = {"version": version, "number": latest_complete[0],
                               "proposal": proposals[version]["proposal"]}
                elif action in ("draft", "preview") and focus is not None:
                    if drafts >= draft_limit:
                        raise ValueError("Draft allowance exhausted; verify the pending preview or skip")
                    probes = message.get("probes", [])
                    available = remaining.get("probes", 2)
                    if not isinstance(probes, list) or len(probes) > min(2, available):
                        raise ValueError(f"Preview accepts up to two prefixes; {available} probes remain for this request")
                    if any(not isinstance(probe, dict) for probe in probes):
                        raise ValueError("Each preview prefix needs a task, decision line and binding")
                    base = message.get("base", "parent")
                    if base not in ("parent", "draft") or (base == "draft" and latest_edit is None):
                        raise ValueError("Use base 'parent', or 'draft' once a draft has been materialized")
                    source = latest_edit["version"] if base == "draft" else parent
                    if "merge" in message and workflow and focus.get("kind") == "consolidation":
                        workflow.check_distinct_merge(message["merge"])
                        focus = {**focus, "merge": message["merge"]}
                    drafts += 1
                    version = f"{batch}_{phase}_{drafts}"
                    roles = materialize(root / "versions" / parent, root / "versions" / version, message["edits"],
                                        message["components"], base=root / "versions" / source)
                    if probes or action == "preview":
                        probes_used += len(probes)
                        preview = saved_preview(root, out / f"draft_{drafts}" / "preview.json",
                                                runner, parent, version, message, origins,
                                                current=sources["current"] if workflow else None)
                        reply_data.append(preview)
                    draft_components = roles
                    pending = {"number": drafts, "version": version, "proposal": message}
                    proposals[version] = {"base": source, "version": version, "proposal": message}
                    latest_edit = {"version": version, "base": source, "turn": turn,
                                   "prediction": str(message.get("prediction", ""))[:1200],
                                   "resources": list(dict.fromkeys(e["resource"] for e in message["edits"]))}
                    if probes:
                        latest_edit["probe_reads"] = [preview["read"]]
                    # Resume older direct drafts according to the preview actually saved for that turn.
                    if action == "preview" or (probes and preview.get("review_before_trial")):
                        continue
                elif action != "verify" or pending is None:
                    raise ValueError("Diagnose before drafting, or verify an existing preview")
            except (KeyError, TypeError, ValueError, SyntaxError) as exc:
                error = {"error": str(exc)}
                if action in ("draft", "preview"):
                    error.update(stage="draft_preparation", verification_performed=False,
                                 next_action="inspect the attempted base and correct the edit before retrying",
                                 base=message.get("base", "parent"),
                                 base_version=latest_edit["version"] if message.get("base") == "draft" and latest_edit else parent,
                                 resources=[e.get("resource") for e in message.get("edits", ()) if isinstance(e, dict)]
                                 if isinstance(message.get("edits"), list) else [])
                    if workflow:
                        from optimizer_batch_verify import failed_trial_feedback

                        failed = out / f"preparation_{turn:02d}.json"
                        ref = failed.relative_to(root / "rounds").as_posix()
                        record = {**error, "submitted_action": message}
                        save(failed, record)
                        preparation_failures.append(ref)
                        trial_files[ref] = failed
                        error = failed_trial_feedback(record, ref, {})
                if recheck is not None:
                    error["next_action"] = "correct_check_using_observed_parent_and_draft_or_defer"
                    error["verification_file"] = attempts[-1]["verification_file"]
                    if method == "evidence":
                        options = {
                            k: v.get("candidate_lines", []) for k, v in last_feedback["finding_verdicts"].items()
                            if k in last_feedback.get("unresolved_findings", ())}
                        error["observed_candidate_lines"] = options
                        for key, lines in options.items():
                            if lines:
                                error["example"] = {"action": "verify", "evidence": {key: {"candidate_lines": [int(lines[0])]}}}
                                break
                    if hasattr(exc, "observations"):
                        error["parent_checks"] = exc.observations
                    attempted_rechecks[recheck] = error
                reply_data.append(error)
                if drafts >= draft_limit and pending is None:
                    reason = "draft allowance exhausted"
                    break
                continue
            draft, proposal, draft_number = pending["version"], pending["proposal"], pending["number"]
            trial_dir = out / f"draft_{draft_number}"
            if recorded_trial is not None:
                trial_dir /= f"recheck_{turn:02d}"
            pending = None
            try:
                if recorded_trial is not None:
                    trial_focus = {**focus, "candidate_lines": edits} if method == "evidence" else focus
                    ok, draft_rows, checked, last_feedback = workflow.verify(
                        draft, trial_focus, references, trial_dir, recorded=recorded_trial)
                    last_feedback["rechecked_" + method] = edits
                elif workflow:
                    ok, draft_rows, checked, last_feedback = workflow.verify(draft, focus, references, trial_dir)
                else:
                    ok, draft_rows, checked, last_feedback = verify(kind, runner, parent, draft, current, references,
                                                                   focus["targets"], trial_dir,
                                                                   min_saving_scenarios=limits.get("min_saving_scenarios"))
            except CandidateError as exc:
                ok, draft_rows, checked = False, {}, {}
                last_feedback = {"reason": "candidate could not run", "error": str(exc)}
            last_trial_turn = turn
            verification_path = trial_dir / "verification.json"
            verification_reference = verification_path.relative_to(out).as_posix()
            attempts.append({**latest_edit, "tested_turn": turn, "reason": last_feedback["reason"],
                             "target_passed": last_feedback.get("target_passed", []),
                             "target_tokens": last_feedback.get("target_tokens"), "lost": last_feedback.get("lost", []),
                             "verification_file": verification_reference,
                             "unresolved_findings": last_feedback.get("unresolved_findings"),
                             "undetermined_successes": last_feedback.get("undetermined", []),
                             "blocker_statuses": {key: {"status": item.get("status", item["verdict"]),
                                                       "next_action": item.get("next_action")}
                                                  for key, item in last_feedback.get("finding_verdicts", {}).items()
                                                  if key in last_feedback.get("unresolved_findings", ())}})
            if recheck is not None:
                attempted_rechecks[recheck] = {"verification_file": verification_reference,
                                               "reason": last_feedback["reason"]}
            if budget_ended:
                last_feedback["verified_after_sol_budget"] = True
            verification_files[draft_number] = verification_path
            trial_ref = verification_path.relative_to(root / "rounds").as_posix()
            trial_files[trial_ref] = verification_path
            if workflow:
                source_rows = {
                    "current": {t: current[t] for t in sorted(set(focus["targets"]) | (draft_rows.keys() & current.keys()))},
                    "draft": dict(draft_rows),
                    "protected": {k: references[k] for k in last_feedback.get("protected_results", {}) if k in references},
                }
                for key, comparison in last_feedback.get("official_protection", {}).items():
                    source_rows["protected"][key] = references[key]
                    for side, origin in (("parent", "current"), ("draft", "draft")):
                        result = comparison["official_trials"].get(side, {})
                        if "folder" in result:
                            source_rows[origin][key] = result
                if last_feedback["reason"] == "candidate could not run":
                    runs = trial_dir / "targets" / "runs"
                    for task in focus["targets"]:
                        folders = (runs / task / "semantic" / task, runs / "semantic" / task)
                        for folder in folders:
                            if (folder / "trace.jsonl").is_file():
                                source_rows["draft"][task] = dict(task_id=task, folder=str(folder),
                                    seed=current[task]["seed"], version=draft)
                                last_feedback.setdefault("available_candidate_traces", []).append(task)
                                break
                sources_at_trial = {side: {t: {k: row[k] for k in ("task_id", "folder", "seed", "version") if k in row}
                                            for t, row in rows.items()} for side, rows in source_rows.items()}
                save(trial_dir / "evidence_sources.json", sources_at_trial)
                if not ok:
                    from optimizer_batch_verify import failed_trial_feedback
                    last_failed_trial = failed_trial_feedback(last_feedback, trial_ref, sources_at_trial, latest_complete)
            save(verification_path, last_feedback)
            earlier_verification = latest_complete
            if "finding_verdicts" in last_feedback:
                latest_complete = (draft_number, last_feedback, trial_ref)
            if ok:
                chosen, confirmed, reason = draft, checked, "verified"
                chain = [proposals[draft]]
                while chain[-1]["base"] != parent:
                    chain.append(proposals[chain[-1]["base"]])
                save(out / "accepted_patch.json", {"parent": parent, "version": draft, "focus": focus,
                                                   "proposal": proposal, "changes": chain[::-1],
                                                   "verification": last_feedback,
                                                   "verification_file": verification_reference})
                break
            reason = last_feedback["reason"]
            if budget_ended or drafts >= draft_limit:
                break
        else:
            reason = "Sol turn allowance exhausted"
    if chosen == parent:
        confirmed = {k: r for k, r in references.items() if k not in protected}
    calls = [read(f) for f in sorted(out.glob("turn_*.json"))]
    measured = [c for c in calls if not c["reserved"] and c.get("input_tokens") is not None
                and c.get("output_tokens") is not None]
    decision = {"version": chosen, "parent": parent, "outcome": "accepted" if chosen != parent else "unchanged",
                "reason": reason, "focus": focus,
                "components": draft_components, "drafts": drafts, "draft_history": attempts, "confirmed": confirmed,
                "failed_preparations": preparation_failures,
                "sol_usage": {"calls": len(calls), "reads": reads_used, "probes": probes_used, "drafts": drafts,
                              "input": sum(c["input_tokens"] for c in measured),
                              "output": sum(c["output_tokens"] for c in measured),
                              "unsettled": len(calls) - len(measured)}}
    save(final, decision)
    return decision


def train(root, plan, runner, provider, through=None):
    if plan.get("protocol") == "batch30":
        from optimizer_batches import train_batches
        return train_batches(root, plan, runner, provider, through)
    version = "start"
    candidates, protected, history = [version], {}, {}
    phases = []
    seed = plan["execution_seed"]
    for i, tasks in enumerate(plan["batches"], 1):
        if through is not None and through < i:
            return candidates
        batch = f"b{i:02d}"
        folder = root / "rounds" / batch
        initial_version = version
        initial = runner.run(initial_version, tasks, seed, folder / "initial")
        protected.update(successes(initial))
        for phase in ("repair", "efficiency"):
            if phase == "efficiency":
                # Always a distinct, fresh run of the same 20, even if the repair phase kept its parent.
                resample_version = version
                current = runner.run(resample_version, tasks, seed + 1, folder / "resample")
                protected.update(successes(current))
            else:
                current = initial
            decision = run_phase(root, batch, phase, version, current, initial, history, protected,
                                 runner, provider, plan["limits"][phase], phases)
            version = decision["version"]
            diagnosis = decision.get("focus") or {}
            phases.append({"batch": batch, "phase": phase, "parent": decision["parent"], "version": version,
                           "focus": diagnosis.get("focus"), "targets": diagnosis.get("targets", []),
                           **{k: diagnosis[k] for k in ("causes", "evidence", "applies_when", "reuse") if k in diagnosis},
                           "components": decision.get("components", []),
                           "outcome": decision["outcome"], "reason": decision["reason"], "sol_usage": decision["sol_usage"]})
            protected.update(decision["confirmed"])
            if version not in candidates:
                candidates.append(version)
            history.update(current)
            history.update({r["task_id"]: r for r in decision["confirmed"].values()})
        save(folder / "completed.json", {"version": version, "protected_task_seeds": len(protected),
                                         "initial_version": initial_version, "initial_seed": seed,
                                         "resample_version": resample_version, "resample_seed": seed + 1,
                                         "initial": score(initial), "resample": score(current),
                                         "phases": phases[-2:]})
    tail = runner.run(version, plan["tail"], seed, root / "train_tail")
    usage = {key: sum(p["sol_usage"].get(key, 0) for p in phases)
             for key in ("calls", "reads", "probes", "drafts", "input", "output", "unsettled")}
    save(root / "trained.json", {"last": version, "candidates": candidates, "train_tail": score(tail),
                                 "sol_usage": usage, "phases": phases})
    return candidates


def score(rows):
    scenes = defaultdict(list)
    for task, row in rows.items():
        scenes[task.rsplit("_", 1)[0]].append(row["success"])
    passed = sum(r["success"] for r in rows.values())
    full = [g for g in scenes.values() if len(g) == 3]
    complete = sum(all(g) for g in full)
    tokens = token_sum(rows)
    result = {"tasks": len(rows), "passed": passed, "tgc": passed / len(rows) if rows else None,
              "scenarios": len(scenes), "fully_evaluated_scenarios": len(full), "complete_scenarios": complete,
              "sgc": complete / len(full) if full else None, "online_tokens": tokens,
              "mean_online_tokens": tokens / len(rows) if rows else None}
    needed = set(TOTAL_FIELDS) | {"seconds", "programs"}
    if rows and all(needed <= r.keys() for r in rows.values()):
        result["execution"] = summarize(list(rows.values()))
    return result


def paired_outcomes(start, candidate):
    check_pairs(start, candidate)
    both = [t for t, r in start.items() if r["success"] and candidate[t]["success"]]
    return {"both_passed": len(both),
            "gained": sum(not r["success"] and candidate[t]["success"] for t, r in start.items()),
            "lost": sum(r["success"] and not candidate[t]["success"] for t, r in start.items()),
            "both_failed": sum(not r["success"] and not candidate[t]["success"] for t, r in start.items()),
            "all_tokens_start_then_candidate": [token_sum(start), token_sum(candidate)],
            "both_passed_tokens_start_then_candidate": [sum(rows[t]["total_tokens"] for t in both)
                                                        for rows in (start, candidate)]}


def evaluate(root, plan, runner, command):
    from optimizer_batches import ServiceTrials

    native = isinstance(runner, (NativeTrials, ServiceTrials))
    if native:
        # Compare every candidate on Dev and Test with the same execution policy.
        runner.adaptive_review = plan.get("adaptive_review_from_batch") is not None
    if command == "dev":
        candidates = read(root / "trained.json")["candidates"]
        scores, paired = {}, {}
        def dev_rows(version):
            return runner.run(version, plan["evaluation"]["validation_normal"], plan["execution_seed"],
                              root / "dev" / version)
        if plan.get("paired_incoming") and len(plan["batches"]) > 1 and not (root / "incoming_comparisons.json").is_file():
            comparisons = {}
            for i, tasks in enumerate(plan["batches"][1:], 2):
                batch = f"b{i:02d}"
                folder = root / "rounds" / batch
                incoming = read(folder / "initial" / "rows.json")
                entry = next(iter(incoming.values()))
                options = {"execution_settings": entry["conditions"][1]} if native else {}
                starting = runner.run("start", tasks, plan["execution_seed"], root / "incoming" / batch, **options)
                comparisons[batch] = {"start": score(starting), "incoming": score(incoming),
                                      "paired": paired_outcomes(starting, incoming),
                                      "incoming_version": entry["version"]}
                save(root / "incoming" / f"{batch}_start.json", starting)
            save(root / "incoming_comparisons.json", comparisons)
        start = dev_rows("start")
        for version in candidates:
            rows = start if version == "start" else dev_rows(version)
            scores[version] = score(rows)
            paired[version] = paired_outcomes(start, rows)
        if plan.get("protocol") == "batch30":
            best = min(candidates, key=lambda v: (-scores[v]["passed"], scores[v]["online_tokens"]))
        else:
            best = min(candidates, key=lambda v: (-scores[v]["passed"], -scores[v]["complete_scenarios"],
                                                  scores[v]["online_tokens"]))
        result = {"selected": best, "scores": scores, "paired_with_start": paired}
        save(root / "selected.json", result)
    else:
        best = read(root / "selected.json")["selected"]
        result = {"selected": best}
        for split in ("test_normal", "test_challenge"):
            if split not in plan["evaluation"]:
                continue
            rows = runner.run(best, plan["evaluation"][split], plan["execution_seed"], root / split / best)
            result[split] = score(rows)
        save(root / "final.json", result)
    return result


def run_experiment(root, plan, runner, provider_factory=ResponsesSol):
    """Resume the training, selection and winner-only test stages of one initialized experiment."""
    if not (root / "trained.json").is_file():
        train(root, plan, runner, provider_factory())
    if not (root / "selected.json").is_file():
        evaluate(root, plan, runner, "dev")
    if not (root / "final.json").is_file():
        evaluate(root, plan, runner, "test")
    return read(root / "final.json")


def main():
    from optimizer_batches import DEFAULT_BATCH_COUNT, STAGE_TURNS, initialize_batches

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--catalog", type=Path, help="program and skill catalog (defaults to the start version's catalog)")
    init.add_argument("--returns", type=Path, help="public return-field catalog")
    init.add_argument("--shuffle-seed", type=int, default=20261128)
    init.add_argument("--budget", type=Path, help="per-phase turn budget and optional read/probe/draft limits as JSON")
    init.add_argument("--out", type=Path, required=True)
    init.add_argument("--start-version", type=Path, help=f"initial harness source (batch30 default: {DEFAULT_VERSION.name})")
    init.add_argument("--history", type=Path, help="official training successes inherited from the starting version")
    init.add_argument("--train-batches", type=int, choices=range(1, DEFAULT_BATCH_COUNT + 1),
                      help="run the first N training batches (default: eight)")
    init.add_argument("--dev-scenarios", type=int, choices=range(1, 18),
                      help="compare batch endpoints on N sampled development scenarios, without running Test")
    init.add_argument("--legacy", action="store_true", help="reproduce the earlier two-stage 20-task protocol")
    init.add_argument("--pooled-repairs", action="store_true",
                      help="reproduce the earlier shared 50-turn repair protocol")
    for name in ("train", "dev", "test", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--archive-root", type=Path, default=ARCHIVE)
        cmd.add_argument("--node", default="node04")
        endpoints = cmd.add_mutually_exclusive_group(required=True)
        endpoints.add_argument("--ports")
        endpoints.add_argument("--services", type=Path, help="directory of live multi-node Jev endpoint records")
        cmd.add_argument("--sol-provider", choices=("auto", "api", "account"), default="auto")
        if name in ("train", "run"):
            cmd.add_argument("--semantic-judge", choices=("jev", "sol"), default="jev",
                             help="judge ambiguous repair and old-task evidence with an independent model call")
        if name == "train":
            cmd.add_argument("--through-batch", type=int)
    args = p.parse_args()
    root = args.out.resolve()
    if args.command == "init":
        if args.legacy:
            if args.pooled_repairs:
                p.error("--pooled-repairs requires the 30-task protocol")
            if args.catalog is None or args.returns is None:
                p.error("--legacy requires --catalog and --returns")
            initialize(root, args.catalog, args.returns, args.shuffle_seed, args.budget, args.start_version or HERE)
        else:
            if args.budget:
                p.error(f"The batch30 protocol uses {STAGE_TURNS} charged interactions per stage; --budget configures --legacy")
            source = args.start_version or DEFAULT_VERSION
            catalog = args.catalog or (source / "catalog.json")
            returns = args.returns or DEFAULT_RETURNS
            history = args.history
            if history is None and source.resolve() == DEFAULT_VERSION and args.catalog is None and args.returns is None:
                history = DEFAULT_HISTORY
            initialize_batches(root, catalog, returns, args.shuffle_seed, source=source,
                               history=history, pooled_repairs=args.pooled_repairs, batch_count=args.train_batches,
                               dev_scenarios=args.dev_scenarios)
        return
    with single_controller(root):
        plan = read(root / "plan.json")
        if (split := root / "split.json").is_file():
            os.environ[TRAINING_SPLIT_ENV] = str(split)
        archive = args.archive_root.resolve()
        sys.path.insert(0, str(archive / "deployment/src"))
        if args.services:
            from optimizer_batches import ServiceTrials
            runner = ServiceTrials(root, archive, args.services)
        else:
            runner = NativeTrials(root, archive, args.node, args.ports)
        from optimizer_review import AccountSol
        def provider():
            if args.sol_provider == "account" or (args.sol_provider == "auto" and not os.getenv("OPENAI_API_KEY")):
                return AccountSol(root)
            return ResponsesSol()
        if getattr(args, "semantic_judge", "jev") == "sol":
            from optimizer_sol_judge import SolJudge

            runner.semantic_judge = SolJudge(provider())
        if args.command == "train":
            result = train(root, plan, runner, provider(), args.through_batch)
        elif args.command == "run":
            result = run_experiment(root, plan, runner, provider)
        else:
            result = evaluate(root, plan, runner, args.command)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
