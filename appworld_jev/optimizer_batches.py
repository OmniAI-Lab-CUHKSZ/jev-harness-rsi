"""Thirty-task batches with class-level repairs followed by one efficiency phase."""

import json
import random
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from active_version import DEFAULT_VERSION
from optimizer_sol import EFFORT, MODEL, save
from optimizer_tools import SPLIT, read


PROTOCOL_NAME = "batch30"
STAGES = ("repair_1", "repair_2", "efficiency")
STAGE_TURNS = 25
REPAIR_CATEGORIES_PER_STAGE = 3
EFFICIENCY_CATEGORIES_PER_STAGE = 3


def category_phases(stage, count):
    return [stage, *(f"{stage}_category_{number}" for number in range(2, count + 1))]


def initialize_batches(root, catalog, returns, seed, *, source=None, history=None, pooled_repairs=False):
    from optimizer_batch_verify import EFFICIENCY_CONSOLIDATION, INSTRUCTIONS
    from optimizer_campaign import ids_for, initialize
    from optimizer_review import EFFICIENCY_REVIEW, REVIEW

    split = read(SPLIT)
    extra = split["batch30_expansion"]["scenarios"]
    roles = split["scenarios"]
    if not set(extra) <= set(roles["development_only"]):
        raise ValueError("The training expansion must come from the former development-only scenarios")
    roles["train"] = sorted(roles["train"] + extra)
    roles["development_only"] = sorted(set(roles["development_only"]) - set(extra))
    tasks = ids_for(split, "train")
    if len(set(tasks)) != 180 or len(tasks) != 180:
        raise ValueError("The six training batches require 180 different tasks")
    random.Random(seed).shuffle(tasks)
    source = source or DEFAULT_VERSION
    initialize(root, catalog, returns, seed, source=source)
    (root / "sol_instructions.md").write_text(
        "\n\n".join((REVIEW, EFFICIENCY_REVIEW, INSTRUCTIONS + EFFICIENCY_CONSOLIDATION)) + "\n", encoding="utf8")
    save(root / "split.json", split)
    if history:
        old = read(history)
        past = old.get("confirmed", old)
        for row in past.values():
            if row["task_id"] not in tasks or not row["success"]:
                raise ValueError("Prior references must be official successes in the project training pool")
        save(root / "prior_successes.json", past)
    plan = {"protocol": PROTOCOL_NAME, "model": MODEL, "effort": EFFORT,
         "shuffle_seed": seed, "execution_seed": 20261119, "batch_size": 30,
         "start_source": str(source.resolve()), "limits": {s: {"turns": STAGE_TURNS} for s in STAGES},
         "batches": [tasks[i:i+30] for i in range(0, 180, 30)], "tail": [],
         "evaluation": {k: ids_for(split, k) for k in ("validation_normal", "test_normal", "test_challenge")}}
    if pooled_repairs:
        plan["repair_turns"] = 2 * STAGE_TURNS
    else:
        plan["repair_categories_per_stage"] = REPAIR_CATEGORIES_PER_STAGE
        plan["efficiency_categories_per_stage"] = EFFICIENCY_CATEGORIES_PER_STAGE
    save(root / "plan.json", plan)


class ServiceTrials:
    """Dispatch independent simulated worlds to available official Jev endpoints."""

    def __init__(self, root, archive, services, *, semantic_judge=None):
        self.root, self.archive, self.services = root, archive, Path(services)
        self.semantic_judge = semantic_judge

    def endpoints(self):
        from optimizer_campaign import NativeTrials

        items = sorted(self.services.glob("*.json")) if self.services.is_dir() else [self.services]
        endpoints = {}
        for path in items:
            try:
                entry = read(path)
            except json.JSONDecodeError:
                continue  # An owner may still be writing the newly started endpoint.
            key = (entry["node"], int(entry["port"]))
            endpoints[key] = (NativeTrials(self.root, self.archive, key[0], str(key[1]),
                                           semantic_judge=self.semantic_judge), entry["max_num_seqs"])
        return endpoints

    def dispatch(self, tasks, call):
        pending = list(reversed(sorted(tasks)))
        results, active, busy = {}, {}, Counter()
        with ThreadPoolExecutor(max_workers=max(1, len(pending))) as pool:
            while pending or active:
                endpoints = self.endpoints()
                if not endpoints and not active:
                    raise RuntimeError(f"No official Jev endpoint registered in {self.services}")
                for key, (runner, width) in endpoints.items():
                    while pending and busy[key] < width:
                        task = pending.pop()
                        active[pool.submit(call, runner, task)] = (key, task)
                        busy[key] += 1
                completed, _ = wait(active, timeout=8, return_when=FIRST_COMPLETED)
                for job in completed:
                    key, task = active.pop(job)
                    busy[key] -= 1
                    results[task] = job.result()
        return {t: results[t] for t in sorted(results)}

    def run(self, version, tasks, seed, out, references=None):
        return self.dispatch(tasks, lambda lane, t: lane.run(version, [t], seed, out / t, references)[t])

    def retain(self, parent, version, rows, out):
        results = self.dispatch(rows, lambda lane, t: lane.replay_retention(parent, version, {t: rows[t]}, out / t)[t])
        if self.semantic_judge is None:
            return results
        from optimizer_sol_judge import finish_retention_judgments

        return finish_retention_judgments(results, self.semantic_judge, {t: out / t / t for t in results})

    def probe(self, version, row, request):
        from optimizer_campaign import probe_prefix

        return probe_prefix(self.root, self.archive, version, row, request)


def refresh(root, runner, before, decision, stage_dir):
    from optimizer_batch_verify import sampled_rows

    out = stage_dir / "after_patch"
    if (out / "manifest.json").is_file():
        return read(out / "rows.json"), read(out / "manifest.json")
    version = decision["version"]
    if version == decision["parent"]:
        rows = dict(before)
        sources = {t:"same_version" for t in before}
    else:
        accepted = read(stage_dir / "accepted_patch.json")
        tested = stage_dir / ("draft_" + version.rsplit("_", 1)[1]) / "targets"
        rows = read(tested / "rows.json")
        trial_impact = accepted["verification"]["impact"]
        sources = {}
        for t in rows:
            info = trial_impact[t]
            if info.get("reference") == "previous_draft":
                sources[t] = "reused_draft_trial"
            else:
                sources[t] = "same_trace" if info["reuse"] else "verified_candidate_run"
        remaining = sorted(set(before) - set(rows))
        if remaining:
            additional, impact = sampled_rows(root, runner, version, before, remaining, out / "remaining")
            rows.update(additional)
            sources.update({t:("same_trace" if info["reuse"] else "fresh_run") for t,info in impact.items()})
    manifest = {"version": version, "counts": dict(Counter(sources.values())), "source": sources}
    save(out / "rows.json", rows)
    save(out / "manifest.json", manifest)
    return rows, manifest


def train_batches(root, plan, runner, provider, through=None):
    from optimizer_batch_verify import BatchWorkflow
    from optimizer_campaign import paired_outcomes, run_phase, score, successes
    from optimizer_review import review_all

    version = "start"
    protected = read(root / "prior_successes.json") if (root / "prior_successes.json").is_file() else {}
    history = {r["task_id"]: r for r in protected.values()}
    phases, end_versions = [], []
    for i, tasks in enumerate(plan["batches"], 1):
        if through is not None and i > through:
            break
        batch = f"b{i:02}"
        folder = root / "rounds" / batch
        initial_path = folder / "initial/rows.json"
        if initial_path.is_file():
            initial = read(initial_path)
        else:
            initial = runner.run(version, tasks, plan["execution_seed"], folder / "initial")
            save(initial_path, initial)
        if set(initial) != set(tasks) or any(r["version"] != version for r in initial.values()):
            raise ValueError(f"Initial sampling for {batch} belongs to a different version or task list")
        current, starting_version = initial, version
        protected.update(successes(current))
        first_phase = len(phases)
        previous_repair = None

        def run_stage(phase, limits, repair_left=None, *, stage_budget=None, components=()):
            nonlocal current, version, previous_repair
            stage_dir = folder / phase
            review_file = stage_dir / "reviewed.json"
            if review_file.is_file():
                reviews = read(review_file)
            else:
                reviews = review_all(root, batch, phase, version, current, provider, previous_stage=previous_repair)
                save(review_file, reviews)
            workflow = BatchWorkflow(root, phase, version, current, reviews, runner, repair_turns_left=repair_left,
                                     stage_budget=stage_budget, components_used=components)
            decision = run_phase(root, batch, phase, version, current, initial, history, protected, runner,
                                 provider, limits, phases, workflow=workflow)
            version = decision["version"]
            before = current
            current, reuse = refresh(root, runner, before, decision, stage_dir)
            protected.update(decision["confirmed"])
            protected.update(successes(current))
            history.update(before)
            history.update(current)
            focus = decision.get("focus") or {}
            summary = {"batch": batch, "phase": phase, "parent": decision["parent"], "version": version,
                       "outcome": decision["outcome"], "reason": decision["reason"], "focus": focus.get("focus"),
                       "targets": focus.get("targets", []), "reviewed": len(reviews),
                       "reviews_reused": sum("reused_from_stage" in r for r in reviews.values()),
                       "findings": len(workflow.findings), "categories": len(focus.get("categories", [])),
                       "review_usage": {k:sum(r[k] for r in reviews.values()) for k in
                                        ("calls_outside_budget", "input_tokens", "output_tokens")},
                       "sol_usage": decision["sol_usage"], "trajectory_sources": reuse["counts"],
                       "paired": paired_outcomes(before, current), "passed_after": score(current)["passed"]}
            if "kind" in focus:
                summary["focus_kind"] = focus["kind"]
            if focus and decision["outcome"] != "accepted":
                trials = [trial for trial in decision.get("draft_history", ()) if trial.get("unresolved_findings") is not None]
                blockers = {"members": focus["members"], "reason": decision["reason"]}
                if trials:
                    closest = min(reversed(trials), key=lambda trial: (
                        len(trial["unresolved_findings"]),
                        len(trial["lost"]) + len(trial["undetermined_successes"])))
                    blockers.update({k: closest[k] for k in (
                        "version", "reason", "unresolved_findings", "blocker_statuses", "verification_file",
                        "lost", "undetermined_successes")})
                summary["blockers"] = blockers
            if phase.startswith("repair_"):
                previous_repair = phase
            stage_kind = "efficiency" if workflow.efficiency else "repair"
            available = repair_left
            if stage_budget is not None:
                summary[f"{stage_kind}_stage"] = stage_budget["stage"]
                summary["category_number"] = stage_budget["category_number"]
                available = stage_budget["turns_remaining"]
            if available is not None:
                summary[f"{stage_kind}_turns_remaining"] = available - decision["sol_usage"]["calls"]
                save(stage_dir / "summary.json", summary)
            phases.append(summary)
            return decision

        def run_shared_stage(stage, max_categories):
            limits = plan["limits"][stage]
            remaining = limits["turns"]
            efficiency = stage == "efficiency"
            previous_categories = []
            components = ()
            later_stages = STAGES[STAGES.index(stage) + 1:]
            advanced = (folder / "completed.json").is_file() or any(
                (folder / later).is_dir() for later in later_stages
            )
            for number, phase in enumerate(category_phases(stage, max_categories), 1):
                # A later stage is already using the recorded parent version.
                if advanced and not (folder / phase / "decision.json").is_file():
                    break
                context = {"stage": stage, "category_number": number, "max_categories": max_categories,
                           "turns_remaining": remaining, "previous_categories": list(previous_categories)}
                decision = run_stage(phase, {**limits, "turns": remaining},
                                     stage_budget=context, components=components)
                remaining -= decision["sol_usage"]["calls"]
                focus = decision["focus"]
                # Another category needs a selection and a draft turn.
                if number == max_categories or not focus or remaining < 2:
                    break
                if not any(row["success"] == efficiency for row in current.values()):
                    break
                accepted = decision["outcome"] == "accepted"
                if not accepted and len(focus["categories"]) <= 1:
                    break
                previous_categories.append({
                    **{k: focus[k] for k in ("focus", "evidence", "reuse", "members", "kind") if k in focus},
                    "outcome": "accepted" if accepted else "deferred",
                })
                components = decision["components"]

        if (repair_categories := plan.get("repair_categories_per_stage")) is not None:
            for stage in STAGES[:2]:
                run_shared_stage(stage, repair_categories)
        elif (remaining := plan.get("repair_turns")) is None:
            for phase in STAGES[:2]:
                run_stage(phase, plan["limits"][phase])
        else:
            category = 1
            while remaining > 0 and any(not row["success"] for row in current.values()):
                phase = f"repair_{category}"
                limits = plan["limits"].get(phase, plan["limits"]["repair_1"])
                decision = run_stage(phase, {**limits, "turns": min(limits["turns"], remaining)}, remaining)
                remaining -= decision["sol_usage"]["calls"]
                if not decision["focus"] or not decision["sol_usage"]["calls"]:
                    break
                category += 1
        if (efficiency_categories := plan.get("efficiency_categories_per_stage")) is not None:
            run_shared_stage("efficiency", efficiency_categories)
        else:
            run_stage("efficiency", plan["limits"]["efficiency"])
        end_versions.append(version)
        save(folder / "completed.json", {"batch": batch, "initial_version": starting_version, "version": version,
             "initial": score(initial), "final": score(current), "paired": paired_outcomes(initial,current),
             "protected_task_seeds": len(protected), "phases": phases[first_phase:]})
        progress = {"last": version, "batch_versions": end_versions, "candidates": list(dict.fromkeys(end_versions)),
                    "batches_completed": i, "phases": phases}
        save(root / "progress.json", progress)
    if len(end_versions) == len(plan["batches"]):
        save(root / "trained.json", progress)
    return list(dict.fromkeys(end_versions))
