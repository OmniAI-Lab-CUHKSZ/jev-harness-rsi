"""Thirty-task batches with class-level repairs followed by one efficiency phase."""

import json
import random
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path

from active_version import DEFAULT_VERSION
from optimizer_sol import EFFORT, MODEL, save
from optimizer_tools import SPLIT, read


PROTOCOL_NAME = "batch30"
BATCH_SIZE = 30
ORIGINAL_BATCH_COUNT = 6
DEFAULT_BATCH_COUNT = 8
REPAIR_STAGES = ("repair_1", "repair_2", "repair_3")
STAGES = (*REPAIR_STAGES, "efficiency")
STAGE_TURNS = 30
CATEGORY_TURNS = 10
REPAIR_CATEGORIES_PER_STAGE = 3
EFFICIENCY_CATEGORIES_PER_STAGE = 3
EFFICIENCY_SLOTS = ("consolidation", "consolidation", "saving")


def category_phases(stage, count):
    return [stage, *(f"{stage}_category_{number}" for number in range(2, count + 1))]


def extend_training(plan, split, batch_count=DEFAULT_BATCH_COUNT):
    """Append batches of whole scenarios from the project's development pool."""
    extra = batch_count - len(plan["batches"])
    if extra <= 0:
        return
    roles = split["scenarios"]
    instances = split["instances_per_scenario"]
    scenes_per_batch = plan["batch_size"] // len(instances)
    rng = random.Random(plan["shuffle_seed"])
    scenes = rng.sample(sorted(roles["development_only"]), extra * scenes_per_batch)
    for i in range(0, len(scenes), scenes_per_batch):
        tasks = [f"{scene}_{instance}" for scene in scenes[i:i + scenes_per_batch] for instance in instances]
        rng.shuffle(tasks)
        plan["batches"].append(tasks)
    roles["train"] = sorted(roles["train"] + scenes)
    roles["development_only"] = sorted(set(roles["development_only"]) - set(scenes))


def initialize_batches(root, catalog, returns, seed, *, source=None, history=None, pooled_repairs=False,
                       batch_count=None, dev_scenarios=None):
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
    base_count = BATCH_SIZE * ORIGINAL_BATCH_COUNT
    if len(set(tasks)) != base_count or len(tasks) != base_count:
        raise ValueError("The six training batches require 180 different tasks")
    random.Random(seed).shuffle(tasks)
    source = source or DEFAULT_VERSION
    stages = (*REPAIR_STAGES[:2], "efficiency") if pooled_repairs else STAGES
    turns = 25 if pooled_repairs else STAGE_TURNS
    plan = {"protocol": PROTOCOL_NAME, "model": MODEL, "effort": EFFORT,
         "shuffle_seed": seed, "execution_seed": 20261119, "batch_size": BATCH_SIZE,
         "start_source": str(source.resolve()), "limits": {stage: {"turns": turns} for stage in stages},
         "batches": [tasks[i:i + BATCH_SIZE] for i in range(0, base_count, BATCH_SIZE)], "tail": [],
         "evaluation": {k: ids_for(split, k) for k in ("validation_normal", "test_normal", "test_challenge")}}
    if batch_count is None:
        batch_count = ORIGINAL_BATCH_COUNT if pooled_repairs else DEFAULT_BATCH_COUNT
    extend_training(plan, split, batch_count)
    plan["batches"] = plan["batches"][:batch_count]
    if dev_scenarios is not None:
        dev = ids_for(split, "validation_normal")
        scenes = sorted({task.rsplit("_", 1)[0] for task in dev})
        sample = set(random.Random(seed).sample(scenes, dev_scenarios))
        plan["evaluation"] = {"validation_normal": [t for t in dev if t.rsplit("_", 1)[0] in sample]}
        plan["paired_incoming"] = True
    if pooled_repairs:
        plan["repair_turns"] = 50
    else:
        plan["adaptive_review_from_batch"] = 1
        plan["category_turns"] = CATEGORY_TURNS
        plan["merge_min_scenarios"] = 2
        plan["repair_categories_per_stage"] = REPAIR_CATEGORIES_PER_STAGE
        plan["efficiency_categories_per_stage"] = EFFICIENCY_CATEGORIES_PER_STAGE
        plan["efficiency_slots"] = list(EFFICIENCY_SLOTS)
        plan["merge_retry_first_batch"] = 1
    initialize(root, catalog, returns, seed, source=source)
    (root / "sol_instructions.md").write_text(
        "\n\n".join((REVIEW, EFFICIENCY_REVIEW, INSTRUCTIONS + EFFICIENCY_CONSOLIDATION)) + "\n", encoding="utf8")
    save(root / "split.json", split)
    if history:
        old = read(history)
        past = old.get("confirmed", old)
        training = set(ids_for(split, "train"))
        for row in past.values():
            if row["task_id"] not in training or not row["success"]:
                raise ValueError("Prior references must be official successes in the project training pool")
        save(root / "prior_successes.json", past)
    save(root / "plan.json", plan)


class ServiceTrials:
    """Dispatch independent simulated worlds to available official Jev endpoints."""

    def __init__(self, root, archive, services, *, semantic_judge=None):
        self.root, self.archive, self.services = root, archive, Path(services)
        self.semantic_judge = semantic_judge
        self.adaptive_review = False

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
                                           semantic_judge=self.semantic_judge,
                                           adaptive_review=self.adaptive_review), entry["max_num_seqs"])
        return endpoints

    def dispatch(self, tasks, call, *, on_result=None):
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
                    if on_result is not None:
                        on_result(task, results[task])
        return {t: results[t] for t in sorted(results)}

    def run(self, version, tasks, seed, out, references=None, *, prefix_references=None, on_result=None,
            execution_settings=None):
        def run_one(lane, task):
            options = {"prefix_references": {task: prefix_references[task]}} if prefix_references and task in prefix_references else {}
            if execution_settings is not None:
                options["execution_settings"] = execution_settings
            return lane.run(version, [task], seed, out / task, references, **options)[task]

        return self.dispatch(tasks, run_one, on_result=on_result)

    def retain(self, parent, version, rows, out):
        def replay(lane, task):
            return lane.replay_retention(parent, version, {task: rows[task]}, out / task)[task]

        if self.semantic_judge is None:
            return self.dispatch(rows, replay)
        from optimizer_sol_judge import JUDGMENT_WORKERS, finish_retention_judgment

        def judge(task, record):
            folder = out / task / task
            result = finish_retention_judgment(record, self.semantic_judge, folder)
            save(folder / "local.json", result)
            return result

        with ThreadPoolExecutor(JUDGMENT_WORKERS) as pool:
            pending = {}

            def enqueue(task, record):
                if record.get("pending_judgment"):
                    pending[task] = pool.submit(judge, task, record)

            results = self.dispatch(rows, replay, on_result=enqueue)
            return {task: pending[task].result() if task in pending else record for task, record in results.items()}

    def probe(self, version, row, request):
        from optimizer_campaign import probe_prefix

        if request.get("choose") is True:
            task = row["task_id"]
            return self.dispatch([task], lambda lane, _: lane.probe(version, row, request))[task]
        return probe_prefix(self.root, self.archive, version, row, request)


def refresh(root, runner, before, decision, stage_dir, *, on_result=None):
    from optimizer_batch_verify import sampled_rows
    from optimizer_campaign import pair_key
    from optimizer_impact import preview_proofs

    def announce(rows):
        if on_result is not None:
            for task, row in rows.items():
                on_result(task, row)

    out = stage_dir / "after_patch"
    if (out / "manifest.json").is_file():
        rows = read(out / "rows.json")
        announce(rows)
        return rows, read(out / "manifest.json")
    version = decision["version"]
    if version == decision["parent"]:
        rows = dict(before)
        sources = {t:"same_version" for t in before}
        announce(rows)
    else:
        accepted = read(stage_dir / "accepted_patch.json")
        draft = stage_dir / ("draft_" + version.rsplit("_", 1)[1])
        rows = read(draft / "targets" / "rows.json")
        verification = accepted["verification"]
        trial_impact = verification["impact"]
        sources = {}
        for t in rows:
            info = trial_impact[t]
            if info.get("reference") == "previous_draft":
                sources[t] = "reused_draft_trial"
            else:
                sources[t] = "same_trace" if info["reuse"] else "verified_candidate_run"
        official = verification.get("official_protection", {})
        if official:
            for task in sorted(before.keys() - rows.keys()):
                key = pair_key(before[task])
                if official.get(key, {}).get("status") == "official_success":
                    rows[task] = decision["confirmed"][key]
                    sources[task] = "verified_candidate_run"
        announce(rows)
        remaining = sorted(set(before) - set(rows))
        if remaining:
            reruns = out / "remaining"
            verification = stage_dir / accepted.get("verification_file", f"draft_{version.rsplit('_', 1)[1]}/verification.json")
            proof = verification.parent / "protected_impact" / "impact.json"
            if proof.is_file() and not (reruns / "impact.json").is_file():
                earlier = read(proof)
                save(reruns / "impact.json", {t: earlier[t] for t in remaining if t in earlier})
            options = {}
            if parent_impacts := preview_proofs(draft):
                options["parent_impacts"] = parent_impacts
            if on_result is not None:
                options["on_result"] = lambda task, row, _: on_result(task, row)
            additional, impact = sampled_rows(root, runner, version, before, remaining, reruns, **options)
            rows.update(additional)
            sources.update({t:("same_trace" if info["reuse"] else "fresh_run") for t,info in impact.items()})
    manifest = {"version": version, "counts": dict(Counter(sources.values())), "source": sources}
    save(out / "rows.json", rows)
    save(out / "manifest.json", manifest)
    return rows, manifest


def train_batches(root, plan, runner, provider, through=None):
    from optimizer_batch_verify import BatchWorkflow
    from optimizer_campaign import NativeTrials, paired_outcomes, run_phase, score, successes
    from optimizer_incoming import incoming_feedback
    from optimizer_repair_history import carry_categories, previous_repairs, record_review, repair_outcomes, repair_selection
    from optimizer_review import REVIEW_WORKERS, review_all, review_queue

    repair_stages = tuple(stage for stage in REPAIR_STAGES if stage in plan["limits"])
    stages = (*repair_stages, "efficiency")
    merge_retry_first_batch = plan.get("merge_retry_first_batch")
    review_from = plan.get("adaptive_review_from_batch")
    version = "start"
    protected = read(root / "prior_successes.json") if (root / "prior_successes.json").is_file() else {}
    history = {r["task_id"]: r for r in protected.values()}
    phases, end_versions = [], []
    past_reviews = {}
    for i, tasks in enumerate(plan["batches"], 1):
        if through is not None and i > through:
            break
        if isinstance(runner, (NativeTrials, ServiceTrials)):
            runner.adaptive_review = review_from is not None and i >= review_from
        batch = f"b{i:02}"
        folder = root / "rounds" / batch
        initial_path = folder / "initial/rows.json"
        first_review = folder / "repair_1/reviewed.json"
        workers = plan.get("review_workers", REVIEW_WORKERS)
        pipeline = (review_queue(root, batch, "repair_1", version, provider, workers, prior_reviews=past_reviews)
                    if isinstance(runner, ServiceTrials) and not first_review.is_file() else nullcontext((None, None)))
        with pipeline as (enqueue, collect):
            if initial_path.is_file():
                initial = read(initial_path)
            else:
                options = {"on_result": enqueue} if enqueue else {}
                initial = runner.run(version, tasks, plan["execution_seed"], folder / "initial", **options)
                save(initial_path, initial)
            if set(initial) != set(tasks) or any(r["version"] != version for r in initial.values()):
                raise ValueError(f"Initial sampling for {batch} belongs to a different version or task list")
            if enqueue:
                for task, row in sorted(initial.items(), key=lambda item: -item[1].get("total_tokens", 0)):
                    enqueue(task, row)
            incoming = {}
            if i > 1 and not (folder / "completed.json").is_file():
                previous_batch = f"b{i-1:02}"
                incoming = incoming_feedback(root, runner.archive, initial, [p for p in phases if p["batch"] == previous_batch],
                                             folder / "initial")
            if collect:
                save(first_review, collect(initial))
        current, starting_version = initial, version
        protected.update(successes(current))
        first_phase = len(phases)
        previous_repair = None
        previous_efficiency = None

        def run_stage(phase, limits, repair_left=None, *, stage_budget=None, next_review=None):
            nonlocal current, version, previous_repair, previous_efficiency
            stage_dir = folder / phase
            review_file = stage_dir / "reviewed.json"
            is_repair = phase.startswith("repair")
            previous_review = previous_repair if is_repair else previous_efficiency
            repairs = previous_repairs(phases, batch) if is_repair else {}
            if review_file.is_file():
                reviews = read(review_file)
            else:
                reviews = review_all(root, batch, phase, version, current, provider, workers, previous_stage=previous_review,
                                     prior_repairs=repairs, prior_reviews=past_reviews)
                save(review_file, reviews)
            workflow = BatchWorkflow(root, phase, version, current, reviews, runner, repair_turns_left=repair_left,
                                     stage_budget=stage_budget)
            if previous_review is not None:
                previous = folder / previous_review
                selection = previous / "categories.json"
                if selection.is_file():
                    workflow.carried_categories = carry_categories(read(previous / "reviewed.json"),
                                                                   read(selection)["categories"], reviews)
            if not workflow.efficiency:
                workflow.incoming_feedback = incoming
                workflow.repair_history = past_reviews
                prior_components = [c for stage in phases if stage["outcome"] == "accepted"
                                    for c in stage.get("components", ())]
                catalogue = read(root / "versions" / version / "catalog.json") if reviews else {}
                workflow.repair_selection = repair_selection(reviews, current, repairs, past_reviews, catalogue, prior_components)
            decision = run_phase(root, batch, phase, version, current, initial, history, protected, runner,
                                 provider, limits, phases, workflow=workflow)
            version = decision["version"]
            before = current
            focus = decision.get("focus") or {}
            patch_file = stage_dir / "accepted_patch.json"
            accepted = read(patch_file) if decision["outcome"] == "accepted" and patch_file.is_file() else {}
            trial = f"{batch}/{phase}/{accepted['verification_file']}" if accepted.get("verification_file") else None
            records = {task: record_review(batch, phase, task, before[task], review)
                       for task, review in reviews.items()} if is_repair else {}
            outcomes = None
            upcoming = next_review(decision) if next_review and accepted and isinstance(runner, ServiceTrials) else None
            upcoming_file = folder / upcoming / "reviewed.json" if upcoming else None
            if upcoming_file and not upcoming_file.is_file() and not (stage_dir / "after_patch/manifest.json").is_file():
                upcoming_repair = upcoming.startswith("repair")
                prior_stage = phase if is_repair == upcoming_repair else previous_efficiency
                next_repairs = {}
                if upcoming_repair:
                    draft = stage_dir / ("draft_" + version.rsplit("_", 1)[1])
                    scored = read(draft / "targets" / "rows.json")
                    outcomes = repair_outcomes(decision, accepted["verification"], scored, workflow.findings, trial=trial)
                    next_repairs = previous_repairs([*phases, {
                        "batch": batch, "phase": phase, "targets": focus["targets"], "focus": focus["focus"],
                        "outcome": decision["outcome"], "version": version, "repair_outcomes": outcomes}], batch)
                with review_queue(root, batch, upcoming, version, provider, workers, previous_stage=prior_stage,
                                  prior_repairs=next_repairs, prior_reviews={**past_reviews, **records}) as (enqueue, collect):
                    current, reuse = refresh(root, runner, before, decision, stage_dir, on_result=enqueue)
                    if reviewed := collect(current):
                        save(upcoming_file, reviewed)
            else:
                current, reuse = refresh(root, runner, before, decision, stage_dir)
            protected.update(decision["confirmed"])
            protected.update(successes(current))
            history.update(before)
            history.update(current)
            summary = {"batch": batch, "phase": phase, "parent": decision["parent"], "version": version,
                       "outcome": decision["outcome"], "reason": decision["reason"], "focus": focus.get("focus"),
                       "targets": focus.get("targets", []), "reviewed": len(reviews),
                       "reviews_reused": sum("reused_from_stage" in r for r in reviews.values()),
                       "recording_evidence_reused": sum("reused_recording_evidence" in r for r in reviews.values()),
                       "opportunities_reused": sum(r.get("reused_opportunities", 0) for r in reviews.values()),
                       "findings": len(workflow.findings), "categories": len(focus.get("categories", [])),
                       "review_usage": {k:sum(r[k] for r in reviews.values()) for k in
                                        ("calls_outside_budget", "input_tokens", "output_tokens")},
                       "sol_usage": decision["sol_usage"], "trajectory_sources": reuse["counts"],
                       "paired": paired_outcomes(before, current), "passed_after": score(current)["passed"]}
            summary["trial_records"] = list(dict.fromkeys(f"{batch}/{phase}/{trial['verification_file']}"
                for trial in decision.get("draft_history", ()) if trial.get("verification_file") and trial.get("reason") != "verified"))
            summary["trial_records"].extend(decision.get("failed_preparations", ()))
            if accepted:
                if trial:
                    summary["accepted_trial"] = trial
                summary["components"] = sorted({component for change in accepted.get("changes", [])
                                                for component in change["proposal"]["components"]})
            if not workflow.efficiency:
                summary["repair_outcomes"] = (outcomes if outcomes is not None else repair_outcomes(
                    decision, accepted.get("verification", {}), current, workflow.findings, trial=trial))
                for task, record in records.items():
                    selected = task in summary["targets"]
                    record.update(selection=summary["outcome"] if selected else
                                  workflow.repair_selection["current_failures"][task]["selection"],
                                  official_after=current[task]["success"])
                    record["after_version"] = current[task]["version"]
                    failed_trials = list(past_reviews.get(task, {}).get("failed_trials", ()))
                    if selected:
                        failed_trials.extend(summary["trial_records"])
                    if failed_trials:
                        record["failed_trials"] = list(dict.fromkeys(failed_trials))
                    local_repairs = [p for p in repairs.get(task, ()) if p["outcome"] == "accepted"]
                    if task in summary["repair_outcomes"]:
                        local_repairs.append({"phase": phase, "category": summary["focus"], "version": version,
                                              "outcome": "accepted", **summary["repair_outcomes"][task]})
                    if local_repairs:
                        record["local_repairs"] = local_repairs
                    past_reviews[task] = record
            if "kind" in focus:
                summary["focus_kind"] = focus["kind"]
            if stage_budget and stage_budget.get("required_kind") and focus:
                summary["untried_slot_opportunities"] = workflow.has_untried_opportunity(focus.get("member_sites", ()))
            if workflow.efficiency and focus.get("targets") and decision["outcome"] == "accepted":
                selected = set(focus["targets"])
                summary["whole_task_online_tokens"] = {
                    name: [sum(rows[t]["total_tokens"] for t in tasks) for rows in (before, current)]
                    for name, tasks in (("selected", selected), ("other_successful_tasks",
                                        {t for t in before.keys() - selected if before[t]["success"]}))}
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
            else:
                previous_efficiency = phase
            stage_kind = "efficiency" if workflow.efficiency else "repair"
            available = repair_left
            if stage_budget is not None:
                summary[f"{stage_kind}_stage"] = stage_budget["stage"]
                summary["category_number"] = stage_budget["category_number"]
                if stage_budget.get("required_kind"):
                    summary["assigned_kind"] = stage_budget["required_kind"]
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
            slots = plan.get("efficiency_slots") if efficiency else None
            if efficiency and slots is None and max_categories == len(EFFICIENCY_SLOTS):
                # An earlier controller may already have selected a saving as the first category.
                # Preserve those selections and their remaining budget on resume.
                marker = folder / stage / "assigned_slots.json"
                if marker.is_file():
                    slots = read(marker)
                elif not (folder / stage).exists():
                    slots = EFFICIENCY_SLOTS
                    save(marker, slots)
            previous_categories = []
            later_stages = stages[stages.index(stage) + 1:]
            advanced = (folder / "completed.json").is_file() or any(
                (folder / later).is_dir() for later in later_stages
            )
            slot_queue = list(slots or ())
            can_retry_slots = bool(slots and plan.get("category_turns"))
            retry_merges_first = can_retry_slots and merge_retry_first_batch is not None and i >= merge_retry_first_batch
            can_replace_repairs = not efficiency and "category_turns" in plan
            accepted_repairs = 0
            phase_count = max_categories
            if can_retry_slots:
                phase_count += limits["turns"] // 2
            elif can_replace_repairs:
                # A new selection and its draft need at least two shared turns.
                phase_count = max(max_categories, limits["turns"] // 2)
            names = category_phases(stage, phase_count)
            for number, phase in enumerate(names, 1):
                if slots and not slot_queue:
                    break
                # A later stage is already using the recorded parent version.
                if advanced and not (folder / phase / "decision.json").is_file():
                    break
                context = {"stage": stage, "category_number": number, "max_categories": max_categories,
                           "turns_remaining": remaining, "previous_categories": list(previous_categories)}
                if can_replace_repairs:
                    context["accepted_categories"] = accepted_repairs
                context["merge_min_scenarios"] = plan.get("merge_min_scenarios")
                available = min(remaining, plan.get("category_turns", remaining))
                if slots:
                    context["required_kind"] = slot_queue.pop(0)
                    # Leave a selection and a draft for each pending slot.
                    pending_slots = len(slot_queue) if retry_merges_first else max(0, len(slots) - number)
                    reserved = 2 * pending_slots
                    available = min(available, max(0, remaining - reserved))
                context["category_turns"] = available

                def after_patch(decision):
                    another_category = number < phase_count and remaining - decision["sol_usage"]["calls"] >= 2
                    if slots:
                        another_category = another_category and bool(slot_queue)
                    elif can_replace_repairs:
                        another_category = another_category and accepted_repairs + 1 < max_categories
                    if another_category and (not advanced or (folder / names[number] / "decision.json").is_file()):
                        return names[number]
                    return later_stages[0] if later_stages else None

                decision = run_stage(phase, {**limits, "turns": available},
                                     stage_budget=context, next_review=after_patch)
                remaining -= decision["sol_usage"]["calls"]
                focus = decision["focus"]
                # Another category needs a selection and a draft turn.
                if number == phase_count or remaining < 2:
                    break
                if not any(row["success"] == efficiency for row in current.values()):
                    break
                if slots and not focus:
                    previous_categories.append({"kind": context["required_kind"], "outcome": "unfilled",
                                                "reason": decision["reason"]})
                    continue
                if not focus:
                    break
                accepted = decision["outcome"] == "accepted"
                if can_replace_repairs and accepted:
                    accepted_repairs += 1
                    if accepted_repairs >= max_categories:
                        break
                if can_retry_slots and not accepted and phases[-1].get("untried_slot_opportunities"):
                    kind = context["required_kind"]
                    if not retry_merges_first or kind != "consolidation":
                        slot_queue.append(kind)
                    elif remaining >= 2 * (len(slot_queue) + 1):
                        slot_queue.insert(0, kind)
                if not slots and not accepted:
                    groups = focus["categories"]
                    if len(groups) <= 1:
                        break
                    if can_replace_repairs:
                        deferred = {frozenset(item["members"]) for item in previous_categories
                                    if item["outcome"] == "deferred"}
                        deferred.add(frozenset(focus["members"]))
                        if all(frozenset(group["members"]) in deferred for group in groups):
                            break
                previous_categories.append({
                    **{k: focus[k] for k in ("focus", "evidence", "reuse", "members", "kind", "merge", "member_sites") if k in focus},
                    "outcome": "accepted" if accepted else "deferred",
                })
                if "whole_task_online_tokens" in phases[-1]:
                    previous_categories[-1]["whole_task_online_tokens"] = phases[-1]["whole_task_online_tokens"]

        if (repair_categories := plan.get("repair_categories_per_stage")) is not None:
            for stage in repair_stages:
                run_shared_stage(stage, repair_categories)
        elif (remaining := plan.get("repair_turns")) is None:
            for phase in repair_stages:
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
