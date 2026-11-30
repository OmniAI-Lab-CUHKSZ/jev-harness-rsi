"""Verify each selected local defect or measured saving, then compare older successful traces."""

import json
import re
from copy import deepcopy

from optimizer_campaign import check_pairs, pair_key, retain_successes, successes, token_sum
from optimizer_evidence import CONTROL_EVENTS, ExecutionEvidence
from optimizer_impact import impacts
from optimizer_local_checks import CHECK_INSTRUCTIONS, evaluate_checks, normalize_checks, observed_failure
from optimizer_review import anchors, declared_defaults, measured_span, trace_events, trajectory
from optimizer_retention import equal
from optimizer_sol import phase_kind, save
from optimizer_tools import official_check_summary, read, target_execution_feedback


MAX_CATEGORIES = 6


INSTRUCTIONS = """You optimize the five editable components of a real AppWorld Jev harness. All per-task
reviews of the current failed (repair) or successful (efficiency) traces were completed before this budget.
Follow the interaction budget in limits.turns starting with grouping and selection. Return one JSON object each turn.
First group ALL reviewed finding IDs and select ONE category. In repair, use 1–6 causal categories.
A task can have multiple findings.
Use {"action":"select","categories":[{"name":"mechanism","members":["TASK/1","TASK2/2"]}],
"selected":"mechanism","reason":"why this category","reuse":"shared operation, runtime bindings, boundary"}.
Each finding ID belongs to one group. Multiple findings from one task may belong to different groups. Group by
mechanism across apps when supported. Prefer broad coverage when the mechanism is coherent and testable. Every
member of your chosen group must be addressed; the trial automatically uses all its tasks. Do not partition by
individual ID to improve admission. The controller supplies your selected training excerpts after selection.
In repair, the intended positive behavior at the cited site must occur for every member. Independent failures
before or after the site belong to their own categories, even when the task still fails. Investigate upstream
only when it prevents reaching or evaluating an unresolved selected step. A resolved finding does not need
more edits just because a separate official check failed. For a mechanical check proposed in a review, use it
as given or refine it in your select action with "checks":{"TASK/1":[...]}. An empty list uses the local model judge.
If a tested draft has the expected receipt under a different source name, use
{"action":"verify","receipt_sources":{"TASK/1":{"old source":"actual app__api or program:NAME"}}}.
This corrects only the source in an existing coverage check and uses the same draft's recorded trial.
Only name sources supported by the cited receipts. The original failed check and old-task comparison still apply.
In efficiency, inspect the existing programs, choice builder, state, skills, executor and handoffs. Prefer binding,
abstracting or composing existing components; explain what is missing when adding new logic. Savings are measured
between the same public effects on both runs, and each targeted successful task must still pass officially.
After checking the selected findings, check other successes at the first divergent step. The controller supplies detailed verification
per finding, plus source lines, actual writes, token costs, confirmed regressions, and unresolved judgments.
Use the outstanding findings and their cited evidence to revise. Attach supporting reads to your select, draft
or preview when possible. Keep a tested generic mechanism small; bind fields, objects and tools from public
schemas/receipts. Never use task IDs, evaluator internals, expected answers, historical paths or gold data in edits.
inspect: {"action":"inspect","reads":[{"resource":"choices.py","symbol":"bindings"},
{"origin":"current","task":"TASK","start":12,"lines":5}]}. Batch related windows in one request and keep
their ranges focused. Reads can be attached to any action. Origins are current, initial, history, protected
(TASK@SEED) or draft. Use code:"draft" for its source.
Earlier excerpts already present in evidence_so_far need no request. Retrieve a paged-out excerpt by its ID,
e.g. {"id":"E12"}, including alongside your next action. Avoid opening other failure categories while revising.
Resources are the six listed Python files plus catalog.programs and catalog.skills. History indices include
{"index":"successes","query":"..."} and {"index":"stages"}. Named functions or numbered source lines are available.
probe: {"action":"probe","origin":"current","task":"TASK","before":20,"binding":{"tool":"APP__API"}} tests
API bindings. Use a program binding with "name" to test a pure operation; omit binding to inspect receipt shapes.
draft: {"action":"draft","components":["candidates"],"edits":[{"resource":"choices.py","old":"unique original
text","new":"replacement"}],"prediction":"observable effect"}. The controller immediately verifies this runnable
proposal. Use {"base":"draft"} to revise the latest materialized draft, otherwise edits refer to the phase parent.
Use preview with the same fields for a local test followed by {"action":"verify"}. Both draft and preview may
include up to two "probes" on opened training prefixes. At most three of state, programs, candidates, skills and
executor in one phase. Use short, scoped skill rules. Read the code with the first selection and test early.
Use {"action":"skip","reason":"..."} only when there is no supported improvement worth testing. Never claim
that verification passed based on a prediction. An untested pending preview is verified at budget expiration.

""" + CHECK_INSTRUCTIONS

EFFICIENCY_CONSOLIDATION = """
In the same select action, group saving findings by shared inference cost and consolidation findings by the
shared operation that can absorb their specialized branches. Use 1–6 categories per kind when there are
findings of that kind. Give each category a unique name and "kind":"saving" or "kind":"consolidation".
Assign each finding ID once to a category of its own kind and select one category across both kinds.
For consolidation, look across tasks for components with the same underlying behavior. In reuse, name the
existing implementation that will absorb them, the fixed fields, objects or task conditions to turn into
runtime bindings, and the conditions that still need to hold. Read the relevant implementations, name the
retired branches or rules in the draft prediction, and use public inputs to keep their behavior. Skip the
opportunity if the shared implementation cannot reasonably express it. The cited effects and official passes
must be preserved. Report measured cost and prefer equal or lower cost. A saving requires a strict cost reduction.
For consolidation trials, all current successes are replayed and affected paths are scored before checking
earlier successes at the first differing step. Both kinds use the same draft, preview, verify and revise actions.
"""

POOLED_REPAIR = """
This is one category within a shared batch repair budget. Use limits.turns for this category and
batch_repair.turns_remaining for the entire remaining repair budget. Each entry in reviewed_findings
belongs to the latest failed trajectory of its task. Previously verified partial successes are already
reflected in the new trajectories and prior phase summaries. Select a coherent mechanism using the
number of distinct tasks and scenarios and how many tasks might pass officially after this repair.
Explain in reason which tasks could plausibly pass and which still have independent blockers.
A long trace or several failures on one task do not increase its task or scenario count.
Prefer a bounded fix of one demonstrated cause over editing unrelated causes to win the local check.
If a category was rejected, use the recorded feedback to select a different cause, unless new evidence
supports a better test for the same cause. A successful patch moves to a new selection with the remaining
budget. If no supported next repair is worth pursuing, return {"action":"skip","reason":"why"} before selection
to stop repair for the batch. After selecting, skip only ends work on that category.
"""


SHARED_STAGE = """
The stage can address at most two categories within one shared turn budget. Work on one category in this
attempt. Use limits.turns and stage_budget.turns_remaining for the available turns. If the first patch is
accepted early, the controller can start a second attempt on the refreshed traces and the accepted code.
When stage_budget.category_number is 2, choose a different remaining cause or opportunity from the
category shown in stage_budget.accepted_category. In efficiency, either a saving or a consolidation may
be selected in either attempt. The three-component allowance is cumulative across the two attempts.
Components already used in this stage are listed in components_used. If no supported improvement is
worth attempting within the remaining turns, return {"action":"skip","reason":"why"}.
"""


def sampled_rows(root, runner, version, current, tasks, out, *, previous=None):
    subset = {t: current[t] for t in tasks}
    impact = impacts(root, runner.archive, version, subset, out, previous=previous)
    changed = [t for t in subset if not impact[t]["reuse"]]
    rows = {t: previous[t] if impact[t].get("reference") == "previous_draft" else r
            for t, r in subset.items() if impact[t]["reuse"]}
    if changed:
        seed = subset[changed[0]]["seed"]
        if any(subset[t]["seed"] != seed for t in changed):
            raise ValueError("Current batch rows must use one execution seed")
        rows.update(runner.run(version, changed, seed, out / "runs"))
    check_pairs(subset, rows)
    save(out / "rows.json", rows)
    return rows, impact


def previous_trials(draft_dir):
    """The most recent completed trial per task, including one from a rejected draft."""
    number = int(draft_dir.name.removeprefix("draft_")) if re.fullmatch(r"draft_\d+", draft_dir.name) else 0
    earlier = {}
    for folder in sorted(draft_dir.parent.glob("draft_*")):
        if re.fullmatch(r"draft_\d+", folder.name) and int(folder.name[6:]) < number:
            file = folder / "targets/rows.json"
            if file.is_file():
                earlier[int(folder.name[6:])] = file
    rows = {}
    for i in sorted(earlier):
        rows.update(read(earlier[i]))
    return rows


def snippet(timeline, start, end, limit=2400):
    segment = [r for r in timeline if start <= r[0] <= end]
    text = json.dumps(segment, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= limit:
        return text
    return text[:limit//2] + " [middle omitted] " + text[-limit//2:]


def evidence_at(index, timeline, lines, words, budget):
    facts, seen = {}, set()
    for line in lines:
        site = index.site(line)
        if site in seen:
            continue
        seen.add(site)
        fact = (index.describe(line, words) if line in index.events else
                snippet(timeline, line - 2, line + 1, 800))
        size = len(json.dumps(fact, ensure_ascii=False))
        if size <= budget:
            facts[site] = fact
            budget -= size
    return dict(sorted(facts.items()))


def local_defect(finding, row, old_timeline, new_timeline, runner, out, *, parent_row=None,
                 mechanism=None, events=(), checks=(), parent_evidence=None, candidate_evidence=None,
                 semantic_judge=None, replay=None):
    file = out / ("sol_judgment.json" if semantic_judge is not None else "judgment.json")
    if file.is_file():
        return read(file)
    before = snippet(old_timeline, max(1, finding["start"] - 2), finding["end"] + 2)
    words = set(re.findall(r"[a-z0-9_]{3,}", (finding["cause"] + " " + finding["expected"] + " " + before).lower()))
    old = parent_evidence if parent_evidence is not None else ExecutionEvidence(())
    new = candidate_evidence if candidate_evidence is not None else ExecutionEvidence(events)
    old_sites = [n for n in old.events if finding["start"] <= n <= finding["end"]]
    receipt_events = {"api", "native_effect", "native_observation", "program_run"}
    control_site = (not any(old.events[n]["event"] in receipt_events for n in old_sites)
                    and any(old.events[n]["event"] in CONTROL_EVENTS or
                            old.events[n]["event"] == "model" and old.events[n].get("operation") == "decide"
                            for n in old_sites))
    signatures = {signature for n in old_sites if (signature := old.signature(n))}
    witness_events = receipt_events | CONTROL_EVENTS if control_site else receipt_events
    outcomes = [r for r in new_timeline if r[1] in witness_events | {"work_state", "execution_error", "summary"}]
    def relevance(r):
        terms = set(re.findall(r"[a-z0-9_]{3,}", json.dumps(r[2], ensure_ascii=False).lower()))
        return len(words & terms), r[1] in {"native_effect", "native_observation", "program_run"}
    checked_sites = {new.site(ref["line"]) for check in checks for side in ("inputs", "outputs")
                     for ref in check.get(side, [])}
    checked_sites.update(new.site(check["operation_line"]) for check in checks if "operation_line" in check)
    ranked = sorted(outcomes, key=lambda r: (new.site(r[0]) in checked_sites,
                                            new.signature(r[0]) in signatures, relevance(r)), reverse=True)
    ranked_sites = list(dict.fromkeys(new.site(r[0]) for r in ranked))
    facts = evidence_at(new, new_timeline, [*ranked_sites[:6], *(r[0] for r in outcomes[-2:])], words, 13500)
    old_facts = evidence_at(old, old_timeline, sorted(old_sites, key=lambda n: old.signature(n) is not None,
                                                     reverse=True)[:8], words, 4500)
    options = ["The selected defect is still present or the alternative has the same problem.",
               "No sufficient positive evidence, including when the required point was never reached."]
    options += [f"Corrected: the observed operation and receipts at candidate line {line} demonstrate the specified result."
                for line in facts]
    evidence = {"instruction": row["instruction"], "old_defect": finding["cause"],
                "positive_evidence_required": finding["expected"], "old_lines": before,
                "candidate_official_pass": row["success"], "parent_operations": old_facts,
                "candidate_windows": facts}
    if mechanism:
        evidence["selected_mechanism"] = mechanism
    if checks:
        evidence["mechanical_checks"] = checks
    replay_step = None
    if replay:
        at_fault = finding["start"] <= replay["parent_line"] <= finding["end"]
        evidence["same_prefix_replay"] = {**replay, "at_cited_site": at_fault}
        evidence["replay_note"] = ("Candidate steps were executed locally on the recorded prefix. "
                                   "The next checkpoint has no new model or tool response.")
    if parent_row is not None:
        evidence.update(parent_official_checks=official_check_summary(parent_row),
                        candidate_official_checks=official_check_summary(row))
    request = {"question": "Which verdict is supported for this one previously localized defect?",
               "options": options, "thinking": "off", "skill": "Check the original subgoal, objects, parameters, "
               "scope and actual result. A missing error message, an offered action, or a different later failure "
               "alone cannot demonstrate correction. Judge only the selected defect, even when independent writes "
               "or later steps failed. Follow input references, recorded uses and actual effects. A scope label or a "
               "program name describes intent. Prefer the measured properties and values of the actual output. "
               "A contradicted required property means the defect remains. Omitted data are insufficient evidence. "
               "Use receipts jointly when needed and select a contributing observed operation. "
               "If a bad first attempt caused the defect, a successful retry alone does not correct that attempt.",
               "state": json.dumps(evidence, ensure_ascii=False)}
    result_evidence = json.loads(request["state"])
    if semantic_judge is not None:
        from optimizer_sol_judge import TRACE_READS, trace_reader

        options = options[:2] + ["Corrected. Identify an observed candidate operation or receipt proving the local result."]
        decision = semantic_judge.judge({**request, "options": options}, out, unknown=1,
                                        lookup=trace_reader(old, new), read_help=TRACE_READS)
        index, witness = decision["index"], decision.get("witness_line")
        replay_step = decision.get("witness_replay_step")
        if index == 2:
            if replay_step is not None:
                steps = replay["candidate_steps"] if replay and at_fault and control_site else ()
                valid = (type(replay_step) is int and 1 <= replay_step <= len(steps)
                         and steps[replay_step - 1]["event"] in CONTROL_EVENTS)
            else:
                event = new.events.get(witness, {}) if type(witness) is int else {}
                valid = event.get("node") != "session" and event.get("event") in witness_events
            if not valid:
                decision = {**decision, "invalid_witness": replay_step if replay_step is not None else witness, "index": 1}
                index = 1
        if index == 2 and replay_step is None and witness not in facts:
            result_evidence["candidate_windows"][str(witness)] = new.describe(witness, words)
    else:
        decision = runner.judge(request, out)
        index = decision["index"]
        if type(index) is not int or not 0 <= index < len(options):
            raise ValueError("Invalid Jev defect verdict")
        witness = list(facts)[index-2] if index >= 2 else None
    result = {"finding": finding["id"], "verdict": ("still_present", "unresolved")[index] if index < 2 else "resolved",
              "witness_line": witness if index >= 2 and replay_step is None else None,
              "options": options, "evidence": result_evidence, "judge": decision}
    if index == 2 and replay_step is not None:
        result["witness_replay_step"] = replay_step
    save(file, result)
    return result


class BatchWorkflow:
    instructions = INSTRUCTIONS

    def __init__(self, root, phase, parent, current, reviews, runner, *, repair_turns_left=None,
                 stage_budget=None, components_used=()):
        self.root, self.phase, self.parent = root, phase, parent
        self.current, self.runner = current, runner
        self.findings = {f["id"]: {**f, "task": task} for task,r in reviews.items() for f in r["findings"]}
        self.selected_evidence = {}
        self.trace_verdicts = {}
        self.repair_turns_left = repair_turns_left
        self.stage_budget = stage_budget
        self.components_used = tuple(components_used)
        self.efficiency = phase_kind(phase) == "efficiency"
        if self.efficiency:
            self.instructions += EFFICIENCY_CONSOLIDATION
            for finding in self.findings.values():
                finding.setdefault("kind", "saving")
        if stage_budget is not None:
            self.instructions += SHARED_STAGE
        elif repair_turns_left is not None:
            self.instructions += POOLED_REPAIR

    def defaults(self):
        return declared_defaults(read(self.runner.archive / "offline/public_functions.json"))

    def prepare_check(self, finding, specs, evidence, defaults, program_names=()):
        specs = normalize_checks(specs, program_names=program_names)
        row = self.current[finding["task"]]
        before = evaluate_checks(specs, None, defaults, official_check_summary(row),
                                 finding=finding, evidence=evidence)
        if not observed_failure(finding, before):
            raise ValueError("The checks did not demonstrate the cited fault on the parent trace.")
        return {"checks": specs, "parent": before}

    def select(self, message, *, recorded=None):
        groups = message["categories"]
        efficiency = self.efficiency
        limit = MAX_CATEGORIES * (2 if efficiency else 1)
        if not isinstance(groups, list) or not 1 <= len(groups) <= limit:
            raise ValueError(f"Provide 1 to {MAX_CATEGORIES} categories" + (" per kind" if efficiency else ""))
        all_ids = []
        by_name = {}
        for group in groups:
            name, members = group["name"], group["members"]
            if not isinstance(name, str) or not name.strip() or name in by_name or not isinstance(members, list) or not members:
                raise ValueError("Use unique named categories with explicit finding IDs")
            by_name[name] = members
            all_ids.extend(members)
        if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(self.findings):
            raise ValueError(f"Assign every finding once. Missing {sorted(set(self.findings)-set(all_ids))}; "
                             f"unknown {sorted(set(all_ids)-set(self.findings))}; total assignments {len(all_ids)}")
        name = message["selected"]
        members = by_name[name]
        chosen_kind = None
        # A saved selection may already have drafts recorded under the older grouping instructions.
        continuing = (recorded and "kind" not in recorded and recorded["focus"] == name
                      and equal(recorded["categories"], groups) and recorded["evidence"] == message["reason"]
                      and equal(recorded["reuse"], message["reuse"]))
        if efficiency and not continuing:
            typed = []
            for group in groups:
                kinds = {self.findings[key]["kind"] for key in group["members"]}
                if len(kinds) != 1:
                    raise ValueError(f"Group savings and consolidations separately in {group['name']}")
                kind = kinds.pop()
                if group.get("kind", kind) != kind:
                    raise ValueError(f"Category {group['name']} has {kind} findings")
                typed.append({**group, "kind": kind})
                if group["name"] == name:
                    chosen_kind = kind
            if any(sum(group["kind"] == kind for group in typed) > MAX_CATEGORIES
                   for kind in ("saving", "consolidation")):
                raise ValueError(f"Provide at most {MAX_CATEGORIES} categories per kind")
            groups = typed
        targets = sorted({self.findings[key]["task"] for key in members})
        proposed = message.get("checks", {})
        if not isinstance(proposed, dict) or set(proposed) - set(members):
            raise ValueError("Specify checks only for findings in the selected category")
        ready, fallback, unbound = {}, {}, {}
        defaults = self.defaults() if not efficiency and (
            proposed or any(self.findings[key].get("checks") for key in members)) else {}
        catalogue = self.root / "versions" / self.parent / "catalog.json"
        programs = set(read(catalogue).get("programs", ())) if not efficiency and catalogue.is_file() else set()
        for task in targets:
            row = self.current[task]
            events = trace_events(row)
            timeline = trajectory(events)
            indexed = ExecutionEvidence(events) if not efficiency else None
            program_names = programs
            if indexed is not None:
                program_names = programs | {event["source"].removeprefix("program:") for _, event in indexed.receipts
                                            if event["source"].startswith("program:")}
            for key in members:
                finding = self.findings[key]
                if finding["task"] != task:
                    continue
                self.selected_evidence[key] = snippet(timeline, max(1, finding["start"] - 1), finding["end"]+1, 1350)
                specs = proposed.get(key, finding.get("checks"))
                if efficiency or specs in (None, []):
                    continue
                try:
                    ready[key] = self.prepare_check(finding, specs, indexed, defaults, program_names)
                except ValueError as error:
                    fallback[key] = str(error)
                    unbound[key] = specs
        focus = {"categories": groups, "focus": name, "targets": targets, "members": members,
                 "evidence": message["reason"], "reuse": message["reuse"], "public_checks": ready,
                 "check_fallback": fallback}
        if unbound:
            focus["unbound_checks"] = unbound
        if chosen_kind is not None:
            focus["kind"] = chosen_kind
        if not efficiency and (self.repair_turns_left is not None or self.stage_budget is not None):
            selected = set(members)
            focus["scenarios"] = sorted({t.rsplit("_", 1)[0] for t in targets})
            focus["other_findings"] = {t: [key for key, f in self.findings.items()
                                           if f["task"] == t and key not in selected] for t in targets}
        return focus

    def rebind_check_sources(self, focus, edits, unresolved):
        if self.efficiency or not isinstance(edits, dict) or not edits or set(edits) - set(unresolved):
            raise ValueError("Correct receipt sources only for unresolved findings in the current repair trial")
        ready = dict(focus["public_checks"])
        fallback = dict(focus["check_fallback"])
        unbound = dict(focus.get("unbound_checks", {}))
        defaults = self.defaults()
        evidence = {}
        for key, replacements in edits.items():
            if not isinstance(replacements, dict) or not replacements or not all(
                    isinstance(old, str) and isinstance(new, str) and new and old != new
                    for old, new in replacements.items()):
                raise ValueError("Map an existing source name to a different receipt source")
            specs = deepcopy(ready.get(key, {}).get("checks", unbound.get(key)))
            changed = set()
            for spec in specs if isinstance(specs, list) else ():
                coverage = spec.get("coverage") if isinstance(spec, dict) else None
                if not isinstance(coverage, dict):
                    continue
                for side in ("expected", "actual", "intersect"):
                    selectors = coverage.get(side)
                    for selector in selectors if isinstance(selectors, list) else ():
                        source = selector.get("source") if isinstance(selector, dict) else None
                        if isinstance(source, str) and source in replacements:
                            selector["source"] = replacements[source]
                            changed.add(source)
            if changed != replacements.keys():
                raise ValueError(f"Use sources already named by the coverage check for {key}")
            finding = self.findings[key]
            task = finding["task"]
            if task not in evidence:
                evidence[task] = ExecutionEvidence(trace_events(self.current[task]))
            ready[key] = self.prepare_check(finding, specs, evidence[task], defaults)
            fallback.pop(key, None)
            unbound.pop(key, None)
        return {**focus, "public_checks": ready, "check_fallback": fallback, "unbound_checks": unbound}

    def feedback_for_sol(self, evidence, previous=None):
        result = dict(evidence)
        before = previous[1] if previous else {}
        if previous:
            reference = {"index": "verification", "draft": previous[0]}
            result["earlier_verification"] = reference
            result["evidence_note"] = ("Statuses describe the latest trial. Attach an unchanged_evidence "
                                       "reference in reads to reopen its details.")
        if previous and "finding_verdicts" in result:
            summary_fields = ("verdict", "witness_line", "witness_replay_step", "verification", "judgment_reused",
                              "parent", "candidate", "same_prefix_replay")
            check_fields = {"kind", "tool", "operation_line", "call_line", "receipt_line", "passed",
                            "expected_keys", "observed_keys", "missing_keys", "extra_keys"}

            def proof(verdict):
                return {k: v for k, v in verdict.items() if k != "judgment_reused"}

            verdicts = dict(evidence["finding_verdicts"])
            for key, verdict in evidence["finding_verdicts"].items():
                if (verdict["verdict"] in {"resolved", "saved", "preserved"} and not verdict.keys() <= set(summary_fields)
                        and equal(proof(verdict), proof(before.get("finding_verdicts", {}).get(key, {})))):
                    brief = {k: verdict[k] for k in summary_fields if k in verdict}
                    for name in ("parent_checks", "observed_checks"):
                        if name in verdict:
                            brief[name] = [{k: v for k, v in check.items() if k in check_fields}
                                           for check in verdict[name]]
                    brief["unchanged_evidence"] = {**reference, "section": "finding_verdicts", "entry": key}
                    verdicts[key] = brief
            result["finding_verdicts"] = verdicts
        if "impact" in result:
            def summarize_impact(entry):
                return {k: summarize_impact(v) if k == "first_parent_difference" else v
                        for k, v in entry.items() if k != "replay"}
            result["impact"] = {task: summarize_impact(entry) for task, entry in result["impact"].items()}
        if "target_results" in result:
            efficiency = self.efficiency
            # Keep unrelated episode errors out of repair feedback; the full record stays readable.
            def episode_fields(value):
                return value if efficiency else {k: value[k] for k in ("success", "official_checks") if k in value}

            targets = {}
            for key, case in result.pop("target_results").items():
                old = before.get("target_results", {}).get(key, {})
                episode = {}
                for side in ("parent", "draft"):
                    value = episode_fields(case[side])
                    if efficiency and value["success"] and side in old and equal(value, episode_fields(old[side])):
                        value = {k: value[k] for k in ("success", "total_tokens", "official_checks") if k in value}
                        value["unchanged_evidence"] = {**reference, "section": "target_results", "entry": key, "field": side}
                    episode[side] = value
                if efficiency and "first_changed_operation" in case:
                    action = case["first_changed_operation"]
                    episode["first_changed_operation"] = (
                        {"unchanged_evidence": {**reference, "section": "target_results", "entry": key,
                                                "field": "first_changed_operation"}}
                        if case["draft"]["success"] and "first_changed_operation" in old
                        and equal(action, old["first_changed_operation"]) else action)
                targets[key] = episode
            result["target_results" if efficiency else "official_episode_outcomes"] = targets
        return result

    def verify(self, version, focus, protected, out, *, recorded=None):
        targets = {t: self.current[t] for t in focus["targets"]}
        findings = [self.findings[key] for key in focus["members"]]
        consolidate = self.efficiency and any(f.get("kind") == "consolidation" for f in findings)
        current = {t: row for t, row in self.current.items() if row["success"]} if consolidate else targets
        if recorded is None:
            rows, impact = sampled_rows(self.root, self.runner, version, current, current, out / "targets",
                                        previous=previous_trials(out))
            retained = {}
        else:
            rows, impact, retained = recorded
        checks_for = focus.get("public_checks", {})
        defaults = self.defaults() if self.efficiency or checks_for else {}

        by_task = {}
        for finding in findings:
            if finding["id"] not in retained:
                by_task.setdefault(finding["task"], []).append(finding)

        def check(lane, finding, original, revised):
            task = finding["task"]
            if self.efficiency:
                points = anchors(original, defaults)
                sides = [measured_span(events, points[finding["after"]], points[finding["through"]], defaults)
                         for events in (original, revised)]
                preserves_effects = rows[task]["success"] and all(side["matched"] for side in sides)
                if finding.get("kind") == "consolidation":
                    verdict = "preserved" if preserves_effects else "consolidation_unverified"
                else:
                    saved = preserves_effects and sides[1]["tokens"] < sides[0]["tokens"]
                    verdict = "saved" if saved else "no_verified_saving"
                return {"verdict": verdict, "parent": sides[0], "candidate": sides[1]}
            if impact[task]["reuse"] and impact[task].get("reference") != "previous_draft":
                return {"verdict": "still_present", "reason": "complete trajectory unchanged",
                        "parent_excerpt": snippet(trajectory(original), finding["start"], finding["end"], 1000)}
            return self.verify_defect(finding, focus, lane, current[task], rows[task],
                                      original, revised, defaults, out, impact[task])

        def examine(lane, task):
            original, revised = trace_events(current[task]), trace_events(rows[task])
            return {finding["id"]: check(lane, finding, original, revised) for finding in by_task[task]}

        if not self.efficiency and getattr(self.runner, "semantic_judge", None) is not None:
            from optimizer_sol_judge import parallel_judgments

            traces = {task: (trace_events(current[task]), trace_events(rows[task])) for task in by_task}

            def examine_finding(finding):
                return finding["id"], check(self.runner, finding, *traces[finding["task"]])

            verdicts = dict(parallel_judgments(examine_finding,
                                              [finding for task in sorted(by_task) for finding in by_task[task]]))
        else:
            checks = (self.runner.dispatch(by_task, examine) if hasattr(self.runner, "dispatch")
                      else {task: examine(self.runner, task) for task in sorted(by_task)})
            verdicts = {key: value for outcomes in checks.values() for key, value in outcomes.items()}
        verdicts = {**retained, **verdicts}
        rejected = [key for key, value in verdicts.items() if value["verdict"] not in {"resolved", "saved", "preserved"}]
        regressed = {t: r for t, r in current.items() if consolidate and not rows[t]["success"]}
        feedback = {"target_passed": [t for t in targets if rows[t]["success"]], "finding_verdicts": verdicts,
                    "target_tokens": [token_sum(targets), sum(rows[t]["total_tokens"] for t in targets)],
                    "unresolved_findings": rejected,
                    "target_results": target_execution_feedback({**targets, **regressed}, rows), "impact": impact}
        if regressed:
            feedback["lost"] = [pair_key(r) for r in regressed.values()]
            return False, rows, {}, {**feedback, "reason": "consolidation broke a current official success"}
        if rejected:
            return False, rows, {}, {**feedback, "reason": "selected findings not all verified"}
        protected.update(successes(self.current))
        return retain_successes(self.runner, self.parent, version, protected, successes(rows), out, feedback, rows,
                                require_determined=True)

    def verify_defect(self, finding, focus, lane, parent_row, row, original, revised, defaults, out, impact):
        key = finding["id"]
        declared = focus.get("public_checks", {}).get(key, {})
        specs = declared.get("checks")
        replay = impact.get("first_parent_difference", impact).get("replay")
        official = official_check_summary(row) if specs else {}
        scope = json.dumps([specs, {s["tool"]: defaults.get(s["tool"], {}) for s in specs or [] if "tool" in s},
                            official, replay],
                           sort_keys=True)
        cache_key = (key, parent_row["folder"], row["folder"], row["seed"])
        cached = self.trace_verdicts.get(cache_key)
        if (impact["reuse"] and impact.get("reference") == "previous_draft"
                and cached is not None and cached[0] == scope):
            return {**cached[1], "judgment_reused": True}
        observed = []
        indexed = ExecutionEvidence(revised)
        if specs:
            observed = evaluate_checks(specs, None, defaults, official, evidence=indexed, replay=replay)
            if any(check["passed"] is False for check in observed):
                status = "still_present"
            elif all(check["passed"] for check in observed):
                status = "resolved"
            else:
                status = None
            if status:
                result = {"verdict": status, "verification": "program", "observed_checks": observed,
                          "parent_checks": declared.get("parent", [])}
                if replay and any("transition" in spec for spec in specs):
                    result["same_prefix_replay"] = replay
                self.trace_verdicts[cache_key] = (scope, result)
                return result
        verdict = local_defect(finding, row, trajectory(original), trajectory(revised), lane,
                               out / "findings" / key.replace("/", "_"), parent_row=parent_row,
                               mechanism=focus.get("focus"), checks=observed, parent_evidence=ExecutionEvidence(original),
                               candidate_evidence=indexed, semantic_judge=getattr(lane, "semantic_judge", None),
                               replay=replay)
        compact = {k: verdict[k] for k in ("verdict", "witness_line", "judge")}
        if "same_prefix_replay" in verdict["evidence"]:
            compact["same_prefix_replay"] = verdict["evidence"]["same_prefix_replay"]
        if "witness_replay_step" in verdict:
            compact["witness_replay_step"] = verdict["witness_replay_step"]
        if observed:
            compact["observed_checks"] = observed
            compact["parent_checks"] = declared.get("parent", [])
        windows = verdict["evidence"]["candidate_windows"]
        line = verdict["witness_line"]
        if line is not None:
            compact["observed"] = windows.get(str(line), windows.get(line))
        elif "witness_replay_step" not in compact:
            compact["candidate_receipts"] = windows
            compact["candidate_lines"] = list(windows)
            if observed:
                compact["unobserved_checks"] = observed
                for n, event in reversed(revised):
                    if event["event"] in ("execution_error", "native_feedback"):
                        compact["last_blocker"] = {"line": n, "detail": event.get("error", event.get("reason"))}
                        break
        self.trace_verdicts[cache_key] = (scope, compact)
        return compact
