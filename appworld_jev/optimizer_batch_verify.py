"""Verify each selected local defect or measured saving, then compare older successful traces."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from optimizer_campaign import VARIANT_PROBES, check_pairs, pair_key, retain_successes, successes, token_sum
from optimizer_efficiency import consolidation_evidence, measure_finding
from optimizer_evidence import CONTROL_EVENTS, ExecutionEvidence, base_ref, no_official_call, program_refs
from optimizer_impact import impacts, preview_proofs
from optimizer_local_checks import CHECK_INSTRUCTIONS, evaluate_checks, normalize_checks, observed_failure
from optimizer_receipt_checks import same_projection_from_another_program
from optimizer_review import anchors, decision_site, declared_defaults, site_evidence, trace_events, trajectory
from optimizer_retention import equal
from optimizer_sol import phase_kind, save
from optimizer_tools import evidence_page, official_check_summary, read, target_execution_feedback


MAX_CATEGORIES = 6


class PublicCheckError(ValueError):
    def __init__(self, message, observations):
        super().__init__(message)
        self.observations = observations


def failed_trial_feedback(evidence, trial, sources, previous=None):
    """Inline the public trial when it fits; each larger value has a lossless, versioned read."""
    request = {"index": "verification", "trial": trial}
    access = {"verification": request, "traces": {
        side: {task: {"origin": side, "trial": trial, "task": task, "start": 1}
               for task in rows} for side, rows in sources.items()}}
    access["old_task_protection"] = ("checked" if "protected" in evidence else
                                     "not reached before this rejection")
    for key in evidence.get("unresolved_findings", ()):
        verdict = evidence.get("finding_verdicts", {}).get(key, {})
        address = {**request, "section": "finding_verdicts", "entry": key}
        item = {k: verdict[k] for k in ("status", "next_action", "reason", "recheck", "last_blocker") if k in verdict}
        if verdict.get("judge", {}).get("reason"):
            item["judge_reason"] = verdict["judge"]["reason"]
        judge_input = verdict.get("judge_evidence", {})
        if criterion := judge_input.get("selected_acceptance_criteria", judge_input.get("positive_evidence_required")):
            item["criterion"] = criterion
        task = key.split("/", 1)[0]
        actual = verdict.get("matching_executed_call", {})
        lines = [actual.get("line"), actual.get("receipt_line"), verdict.get("witness_line"),
                 verdict.get("judge", {}).get("invalid_candidate_line"),
                 *verdict.get("candidate_lines", ())]
        if task in sources.get("draft", {}):
            item["candidate_records"] = [{**access["traces"]["draft"][task], "start": n, "lines": 1}
                                         for n in dict.fromkeys(lines) if type(n) is int]
        item["read"] = address
        for name in ("observed_checks", "parent_checks", "candidate_trace", "judge_evidence"):
            if verdict.get(name):
                item[name] = {**address, "field": name}
        access.setdefault("unresolved", {})[key] = item
    for key in [*evidence.get("lost", ()), *evidence.get("undetermined", ())]:
        if key in evidence.get("protected_results", {}):
            value = evidence["protected_results"][key]
            access.setdefault("protected_findings", {})[key] = {
                "status": value.get("status"), "first_change": value.get("first_change"),
                **{k: value[k] for k in ("reason", "next_action") if k in value},
                "read": {**request, "section": "protected_results", "entry": key}}
    result = dict(evidence)
    if len(json.dumps(result, ensure_ascii=False)) > 80000:
        # Keep the status of every item in the first response even for large batch receipts.
        sections = ("finding_verdicts", "target_results", "impact", "protected_results", "local_feedback",
                    "official_protection")
        entries = sum(len(result.get(k, ())) for k in sections)
        width = min(10000, max(400, 62000 // max(1, entries)))

        def present(value, address):
            rendered = json.dumps(value, ensure_ascii=False, indent=2)
            if len(rendered) <= width:
                return value
            brief = {k: value[k] for k in ("verdict", "status", "next_action", "witness_line", "success")
                     if isinstance(value, dict) and k in value}
            return {**brief, "page": evidence_page(address, rendered, size=width)}

        for k, value in evidence.items():
            address = {**request, "section": k}
            if k in sections and isinstance(value, dict):
                result[k] = {member: present(v, {**address, "entry": member}) for member, v in value.items()}
            elif k in sections and isinstance(value, list):
                result[k] = [present(v, {**address, "entry": i}) for i, v in enumerate(value)]
            else:
                result[k] = present(value, address)
    if previous and "finding_verdicts" in evidence:
        number, previous_evidence, reference = previous
        result["finding_verdicts"] = dict(result.get("finding_verdicts", {}))
        for key, old in previous_evidence.get("finding_verdicts", {}).items():
            verdict = evidence.get("finding_verdicts", {}).get(key, {})
            if verdict.get("verdict") in {"resolved", "preserved", "saved"} and equal(
                    {k: v for k, v in verdict.items() if k != "judgment_reused"},
                    {k: v for k, v in old.items() if k != "judgment_reused"}):
                unchanged = {"index": "verification", "trial": reference, "draft": number,
                             "section": "finding_verdicts", "entry": key}
                result["finding_verdicts"][key] = {**result["finding_verdicts"][key], "unchanged_evidence": unchanged}
    result["evidence_access"] = access
    return result


INSTRUCTIONS = """You optimize the five editable components of a real AppWorld Jev harness. All per-task
reviews of the current failed (repair) or successful (efficiency) traces were completed before this budget.
Follow the interaction budget in limits.turns starting with grouping and selection. Return one JSON object each turn.
First propose categories and select ONE. In repair, propose 1–6 candidates for a coherent repair.
Keep other findings in the review for later selection. A task can have multiple findings.
Use {"action":"select","categories":[{"name":"mechanism","members":["TASK/1","TASK2/2"]}],
"selected":"mechanism","reason":"why this category","reuse":"shared operation, runtime bindings, boundary"}.
A finding ID can appear in at most one proposed group. Group by a shared change across apps when supported.
Use a short group note to connect the common fault, possible components and shared local success condition.
Apply the efficiency grouping instructions when reviewing successful paths. Every member of your chosen
group must be addressed; the trial automatically uses all its tasks. Prefer broad coverage when the same
change and check apply. The controller supplies your selected training excerpts after selection.
When carried_categories is present, the listed memberships are from identical reviewed evidence. Read any
full finding with {"index":"findings","finding":"TASK/1"}. To retain those memberships, set
"reuse_categories":true and supply only new assignments or reassignments in categories. A supplied
assignment takes precedence over an earlier membership. You can still provide a complete new grouping.
Use the reviewed batch to find the decision that would still make sense with different object names or fields.
Explain what the live receipt establishes, what Jev must choose, and which later action consumes that choice.
In repair, compare the earliest faulty step with its actual inputs and downstream effect. Choose the
component whose change can correct the demonstrated cause. The review's failure_site is a starting point.
- If an established fact, outstanding effect, or rejection is missing from the next actual Jev input,
  repair state or writeback. A fact that was never obtained calls for an evidence-gathering step.
- If the needed operation lacks an implementation over the observed inputs, repair or compose programs.
  If it is already executable, check how it reaches Jev and binds its inputs.
- If the appropriate action is missing, buried, mislabeled or lacks a feasible binding, repair question
  or candidate construction. Check actual visibility, field types, sources and displayed effects.
- If the needed facts and a feasible option are visible, distinguish an unclear question or option from
  a judgment error on a clear ballot. A question or menu change can clarify the decision. A scoped skill
  can supply a transferable judgment rule, triggered by the observed decision stage and context.
- If a correctly selected action is translated, dispatched, or handled incorrectly, repair execution
  or handoff. Check the actual arguments and response to locate the change.
Use reuse to connect the proposed component to the observed fault. Use prediction to state the public
behavior that should change and why each additional component is needed for the same repair. The
component limit is an allowance. Compare plausible repairs by scope, reuse and executable evidence.
For a scoped catalogue skill, use the actual stage and a nonempty list of supported signals matched by skill_for.
Confirm it reaches the cited Jev input and test the actual choice. For a shared skill, use the preview
to check for changes to earlier or unrelated decisions.
For a state intervention, check the needed fact in the recorded next Jev input and its intended use.
For edits reading stored trace events, check their original fields. The public API view combines
app and api as tool and takes result from the nested response. The stored event keeps app, api and response.
The generate result from _model carries the generated text in its text field.
Bind tools, fields and objects at runtime and explain any scope supported only for a particular endpoint.
Use a preview before trialing edits that can change decision inputs, bindings or execution beyond the selected
tasks. batch_impact shows recorded paths affected and the first divergence. For a binding-specific fix,
consider keeping the earlier tool choice unchanged and offering the alternatives when binding its arguments.
Use this offline comparison as scope evidence. Official trials and protection still establish the outcome.
One task can establish a useful local repair. Use current and earlier training evidence to describe its reach.
Use repair_selection to compare unselected tasks, deferred attempts and remaining requirements on locally
repaired tasks. Consider an unselected recurring delivery and the next blocker on a partially repaired path.
earlier_unfinished lists requirements from previous training reviews at their named versions. Retrieve
their exact evidence when the same operation or delivery appears in a current task. Earlier unfinished
tasks may inform the design; only the current batch supplies repair targets.
Check shared_operations and earlier training reviews for the same relation with different objects and for
opposite conditions. Use {"index":"repair_history","query":"words"} then {"origin":"reviewed","case":"CASE",
"task":"TASK","start":1,"lines":5} for an earlier observed trace. Earlier examples guide grouping and design;
only current reviewed findings are members. Operation labels suggest comparisons; inspect actual evidence.
related_wording retrieves independently phrased relations. Check their direction, input bindings, and consumer.
Two tasks can reuse a computation while their earliest failures belong in different categories.
Explain in reuse which decision is shared, what varies and which downstream action uses the result.
Where the reviews support it, include comparison_findings (current finding IDs outside the selected group)
or comparison_cases (case addresses from earlier training). Name a case with a different binding and a case
that should keep its existing behavior. Their evidence stays available while drafting. These are comparisons;
only members of the selected cause are required to pass the local correction.
For related operations with different wording or fields, consider offering one compact relation choice
from the available typed inputs. Jev can choose the operation, direction and roles, then the program
can compute the result. Keep a valid alternative for the opposite intent. If an exact word, endpoint or
field name is still needed to offer the option, identify the public constraint supporting that restriction.
You may edit the order of questions. If constructing the next menu requires understanding the instruction,
use the online harness's self.ballot(...) for a short Jev decision about which question or binding to build.
Apply this principle across the task: Jev chooses the next action, intended scope, relation, recipients and
semantically ambiguous parameter values. Construct feasible choices from actual receipts and public tool
schemas. Keywords may retrieve or order proposals and parsers may extract literals. A phrase should not
be the only route to an executable interpretation or commit a write, answer or finish on the user's behalf.
Expose specialized plans as options when helpful. Keep alternatives for opposite intent, another binding,
missing evidence and the local-generation handoff. Preserve deterministic computation and dispatch checks.
When bindings bundle independent choices, show which arguments will be set and keep omission available for
optional fields. If the action menu is crowded, Jev can select the operation first, then its source or role.
Compare the resulting object identities or the actual requested effect; equal row counts can hide opposite selections.
Use the selected value to construct the relevant next question or to bind the program directly. Keep pure enumeration and computation
replayable. Reuse an existing decision when it already resolves the distinction. If the repair claims Jev
now resolves an ambiguous intent, choose local evidence that shows its actual selection and the operation
that consumed it. Prefix enumeration alone cannot prove that claim. Include this paid decision in cost comparisons.
For these drafts, try real Jev with choose:true on equivalent and contrary instructions using the same inputs.
In repair, the intended positive behavior at the cited site must occur for every member. Independent failures
before or after the site belong to their own categories, even when the task still fails. Investigate upstream
only when it prevents reaching or evaluating an unresolved selected step. A resolved finding does not need
more edits just because a separate official check failed. For a mechanical check proposed in a review, use it
as given or refine it in your select action with "checks":{"TASK/1":[...]}. An empty list uses the local model judge.
In select, add "criteria":{"TASK/1":"the condition, checkpoint, and allowed equivalent evidence"}.
Keep the reviewed requirement for every selected member. The controller returns parent check evidence before drafting.
If a tested draft has the expected receipt under a different source name, use
{"action":"verify","receipt_sources":{"TASK/1":{"old source":"actual app__api or program:NAME"}}}.
This corrects only a draft output selector. Parent evidence and the key relation stay fixed.
If an unresolved finding has no bound check, use {"action":"verify","checks":{"TASK/1":[...]}} to
run a corrected test on the existing draft's trace. If the recorded behavior contradicts a bound check,
revise the online code. If a semantic verdict needs additional observed evidence, use
{"action":"verify","evidence":{"TASK/1":{"candidate_lines":[24,25,28]}}}. The judge reads those actual
draft records and their linked receipts. You may also cite a witness_line or witness_ref. The controller
reuses the trial and other findings. Use the next_action and evidence in the automatic feedback. If the same
verification was already tried, either supply new evidence, change the draft or skip this category.
In efficiency, inspect the existing programs, choice builder, state, skills, executor and handoffs. Prefer binding,
abstracting or composing existing components; explain what is missing when adding new logic. Savings are measured
between the same public effects on both runs, and each targeted successful task must still pass officially.
After checking the selected findings, check other successes at the first divergent step. The controller supplies detailed verification
per finding, plus source lines, actual writes, token costs, confirmed regressions, and unresolved judgments.
If both versions stop unfinished before a difference, the controller tries that old task with official scoring.
Use the recorded outcome to revise or defer. Rechecking a local finding does not repeat completed old-task trials.
Use the outstanding findings and their cited evidence to revise. Attach supporting reads to your select, draft
or preview when possible. Keep a tested generic mechanism small; bind fields, objects and tools from public
schemas/receipts. Never use task IDs, evaluator internals, expected answers, historical paths or gold data in edits.
inspect: {"action":"inspect","reads":[{"resource":"choices.py","symbol":"bindings"},
{"origin":"current","task":"TASK","start":12,"lines":5}]}. Batch related windows in one request and keep
their ranges focused. Reads can be attached to any action. Origins are current, initial, history, protected
(TASK@SEED) or draft. Use code:"draft" for its source.
Earlier excerpts already present in evidence_so_far need no request. Retrieve a paged-out excerpt by its ID,
e.g. {"id":"E12"}, including alongside your next action. Avoid opening other failure categories while revising.
After a failed trial, latest_verification includes all recorded public verdicts, target outcomes, replay and
old-task comparisons. evidence_access lists the exact parent and draft traces and one address per unresolved
finding. Follow page.next_read for an oversized value or next_window for later trace lines. You can attach
several reads together. The trial address continues to identify that exact draft or recheck after a later trial.
Use {"index":"verification_sources","trial":"..."} for the trace addresses of an earlier rejected trial.
Separate a wrong action from a wrong citation, a missing fact and a later independent obstacle. Use an actual
API response or program output to resolve a bad citation on the same draft. State what evidence would change
the verdict if the records cannot settle it.
Resources are the six listed Python files plus catalog.programs and catalog.skills. History indices include
{"index":"successes","query":"..."} and {"index":"stages"}. Named functions or numbered source lines are available.
probe: {"action":"probe","origin":"current","task":"TASK","before":20,"binding":{"tool":"APP__API"}} tests
API bindings. Use a program binding with "name" to test a pure operation; omit binding to inspect receipt shapes.
draft: {"action":"draft","components":["candidates"],"edits":[{"resource":"choices.py","old":"unique original
text","new":"replacement"}],"prediction":"observable effect"}.
Use {"base":"draft"} to revise the latest materialized draft, otherwise edits refer to the phase parent.
Use preview with the same fields for a local test followed by {"action":"verify"}. Both draft and preview may
include up to two "probes" on opened training prefixes. Each resulting draft can change at most three of
state, programs, candidates, skills and executor relative to the category parent. Describe the resulting
patch's components. Previous categories and discarded draft edits carry no component allowance forward.
Use short, scoped skill rules. Read the code with the first selection and test early.
Use {"action":"skip","reason":"..."} only when there is no supported improvement worth testing. Never claim
that verification passed based on a prediction. An untested pending preview is verified at budget expiration.

""" + VARIANT_PROBES + CHECK_INSTRUCTIONS

EFFICIENCY_CONSOLIDATION = """
In the same select action, group saving findings by shared inference cost and consolidation findings by the
shared operation that can absorb their specialized branches. Use 1–6 categories per kind when there are
findings of that kind. Give each category a unique name and "kind":"saving" or "kind":"consolidation".
Assign each finding ID once to a category of its own kind. Use only officially successful recorded paths to find
opportunities. When stage_budget.required_kind is present, select that kind. Compare alternatives within that
kind by the observed paid calls or repeated implementations, receiver and runtime bindings. A shared operation
can be worth choosing at equal cost. The controller leaves slots empty when the reviewed paths have no new
finding of the assigned kind. After selection you can defer an unsupported edit with a concrete reason.
For consolidation, look across tasks for components with the same underlying behavior. In reuse, name the
existing implementation that will absorb them, the fixed fields, objects or task conditions to turn into
runtime bindings, and the conditions that still need to hold. Read the relevant implementations, name the
retired branches or rules in the draft prediction, and use public inputs to keep their behavior.
For any consolidation, name the observable shared function or skill, including state, question and candidate builders. Specify "merge":{"resource":"programs.py","retired":"OLD","shared":"COMMON"}
at selection or on the draft. Add "shared_resource" when the receiver lives in another editable Python file.
The old entry can disappear or delegate to the common implementation.
Use resource "catalog.skills" with rule names for a skill. The controller checks the edit and observes
which shared function or rule the recorded execution actually used.
Skip the opportunity if the shared implementation cannot reasonably express it. The official successes must be preserved. A consolidation with stage_budget.merge_min_scenarios requires actual shared use in at least two scenarios. Record cost. Only a saving requires a strict cost reduction.
If effects are preserved but cost anchors changed, use {"action":"verify","cost_endpoints":{
"TASK/1":{"after":0,"through":120}}} to widen the interval on the same trial. Use parent anchor lines
and keep the original paid work inside the interval. The controller recomputes both sides.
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
The stage shares one turn budget. When stage_budget.accepted_categories is present, max_categories limits
accepted repairs, and category_number counts attempts. A deferred attempt spends its turns, and the remaining
turns can be used on a different category. Other stages use their assigned categories and slots. Work on
one concrete mechanism in this attempt. Fixed error_family and failure_site are diagnostic evidence;
group by a shared executable change and observable acceptance, even across apps. Keep unrelated causes
separate. Use limits.turns for this category and stage_budget.turns_remaining for the stage.
For a consolidation use at least two distinct task scenario IDs when merge_min_scenarios is set.
You can consolidate state, question or candidate construction, programs, skills, execution or handoff.
If a category is blocked, report the obstacle and skip it to spend the remainder on a different category.
Use stage_budget.previous_categories to choose a different mechanism for each follow-up.
Earlier trial blockers list the closest draft and evidence already checked. Revisit with a substantive new approach.
For repair, rank coherent mechanisms by distinct tasks/scenarios, whether fixing this step would allow a
whole task to pass, and remaining independent blockers. Include your reasoning. Use the evidence at the
fault to compare state, question/choices, applied skill, bindings and actual downstream use. If present,
incoming_patch_feedback describes how prior patches behaved on this batch's original incoming trajectories.
Cite relevant task/lines to explain what should change this time. Compare the required delivery with the
successful writes and actual submission in incoming_delivery. Its later events belong to the incoming run.
whole_task_from_recording is unknown on a side whose full run did not replay. Read any version or task with
{"index":"incoming","version":"VERSION","task":"TASK"} and inspect the cited lines with origin "initial".
An unchanged path or ambiguous replay
does not establish generalization or failure. Local adoption still tests only the selected defect.
In efficiency use the prescribed slot kind when given. components_used describes the latest materialized
draft relative to the category parent. If no supported improvement is
worth attempting within the remaining turns, return {"action":"skip","reason":"why"}.
"""


def sampled_rows(root, runner, version, current, tasks, out, *, previous=None, on_result=None, parent_impacts=None):
    from optimizer_batches import ServiceTrials

    subset = {t: current[t] for t in tasks}
    options = {"parent_impacts": parent_impacts} if parent_impacts else {}
    impact = impacts(root, runner.archive, version, subset, out, previous=previous, **options)
    changed = [t for t in subset if not impact[t]["reuse"]]
    rows = {t: previous[t] if impact[t].get("reference") == "previous_draft" else r
            for t, r in subset.items() if impact[t]["reuse"]}
    if on_result is not None:
        for t, row in rows.items():
            on_result(t, row, impact[t])
    if changed:
        seed = subset[changed[0]]["seed"]
        if any(subset[t]["seed"] != seed for t in changed):
            raise ValueError("Current batch rows must use one execution seed")
        prefixes = {}
        for task in changed:
            entry = impact[task]
            if entry.get("prefix_reference") == "previous_draft":
                prefixes[task] = previous[task]
            elif entry.get("matched_model_calls", 0):
                prefixes[task] = subset[task]
        options = {"prefix_references": prefixes} if prefixes else {}

        def record(task, row):
            check_pairs({task: subset[task]}, {task: row})
            on_result(task, row, impact[task])

        streaming = on_result is not None and isinstance(runner, ServiceTrials)
        if streaming:
            options["on_result"] = record
        fresh = runner.run(version, changed, seed, out / "runs", **options)
        if on_result is not None and not streaming:
            for task, row in fresh.items():
                record(task, row)
        rows.update(fresh)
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


def check_evidence_lines(checks):
    lines = []
    for check in checks:
        lines.extend(check[k] for k in ("operation_line", "call_line", "receipt_line") if k in check)
        lines.extend(ref["line"] for k in ("inputs", "outputs", "problems") for ref in check.get(k, ()))
        if boundary := check.get("before_tool"):
            lines.append(boundary["line"])
    return list(dict.fromkeys(line for line in lines if type(line) is int))


def check_excerpts(index, checks):
    return evidence_at(index, (), check_evidence_lines(checks), set(), 4300)


def matching_projection(specs, observed, evidence, defaults, official, replay):
    """Try an alternate producer only with the same key test and recorded input lineage."""
    if len(specs) != 1 or not observed[0].get("output_missing") or "coverage" not in specs[0]:
        return None
    coverage = specs[0]["coverage"]
    if len(coverage["actual"]) != 1:
        return None
    selector = coverage["actual"][0]
    source = selector.get("source", "")
    if not source.startswith("program:"):
        return None
    refs = {r["ref"] for r in observed[0]["inputs"]}
    if not refs or len(observed[0]["inputs"]) >= 8:
        return None
    supported, ordinals = {}, {}
    for _, program in evidence.programs:
        ref = program.get("output")
        output = evidence.by_ref.get(ref)
        if output and output[1].get("complete") and output[1]["source"].startswith("program:"):
            inputs = {base_ref(value) for value in program_refs(program["arguments"])}
            inputs.update(output[1].get("sources", {}))
            if refs <= inputs:
                supported[ref] = output[1]["source"]
    for _, receipt in evidence.receipts:
        name = receipt["source"]
        ordinals[name] = ordinals.get(name, 0) + 1
        if receipt["ref"] in supported:
            supported[receipt["ref"]] = (name, ordinals[name])
    if selector.get("occurrence") == "all" or "used_by" in selector:
        return None
    matches = []
    for candidate, occurrence in sorted(set(supported.values())):
        if candidate == source and occurrence >= selector.get("occurrence", 1):
            continue
        replacement = [{"coverage": {**coverage, "actual": [
            {**selector, "source": candidate, "occurrence": occurrence}]}}]
        result = evaluate_checks(replacement, None, defaults, official, evidence=evidence, replay=replay)
        outputs = result[0]["outputs"]
        if result[0]["passed"] is True and 0 < len(outputs) < 8 and all(
                r["ref"] in supported for r in outputs):
            matches.append((candidate, occurrence, result))
    return matches[0] if len(matches) == 1 else None


def local_defect(finding, row, old_timeline, new_timeline, runner, out, *, parent_row=None,
                 mechanism=None, events=(), checks=(), parent_evidence=None, candidate_evidence=None,
                 semantic_judge=None, replay=None, criteria=None, candidate_lines=(), check_context=None):
    file = out / ("sol_judgment.json" if semantic_judge is not None else "judgment.json")
    if file.is_file():
        return read(file)
    before = snippet(old_timeline, max(1, finding["start"] - 2), finding["end"] + 2)
    words = set(re.findall(r"[a-z0-9_]{3,}", " ".join((finding["cause"], finding["expected"],
                                                      criteria or "", before)).lower()))
    old = parent_evidence if parent_evidence is not None else ExecutionEvidence(())
    new = candidate_evidence if candidate_evidence is not None else ExecutionEvidence(events)
    old_sites = [n for n in old.events if finding["start"] <= n <= finding["end"]]
    receipt_events = {"api", "native_effect", "native_observation", "program_run"}
    control_site = (not any(old.events[n]["event"] in receipt_events for n in old_sites)
                    and any(old.events[n]["event"] in CONTROL_EVENTS or
                            old.events[n]["event"] == "model" and old.events[n].get("operation") == "decide"
                            for n in old_sites))
    failure_site = finding.get("failure_site")
    state_finding = failure_site in {"work_state", "writeback"}
    candidate_finding = failure_site in {"candidate_generation", "candidate_presentation"}
    signatures = {signature for n in old_sites if (signature := old.signature(n))}
    witness_events = receipt_events | (CONTROL_EVENTS if control_site else set())
    if failure_site == "jev_choice":
        # A review window can include the later consequences of a wrong vote.
        witness_events.add("jev_choice")
    outcomes = [r for r in new_timeline if r[1] in witness_events | {"work_state", "execution_error", "summary"}]
    def relevance(r):
        terms = set(re.findall(r"[a-z0-9_]{3,}", json.dumps(r[2], ensure_ascii=False).lower()))
        return len(words & terms), r[1] in {"native_effect", "native_observation", "program_run"}
    checked_lines = check_evidence_lines(checks)
    checked_sites = {new.site(line) for line in checked_lines}
    ranked = sorted(outcomes, key=lambda r: (new.site(r[0]) in checked_sites,
                                            new.signature(r[0]) in signatures, relevance(r)), reverse=True)
    ranked_sites = list(dict.fromkeys(new.site(r[0]) for r in ranked))
    actual_call = new.matching_call(replay.get("next_checkpoint", {})) if replay else None
    priority = [actual_call] if actual_call is not None else []
    priority.extend(candidate_lines)
    priority.extend(checked_lines)
    facts = evidence_at(new, new_timeline, [*priority, *ranked_sites[:6], *(r[0] for r in outcomes[-2:])], words, 13500)
    parent_check_lines = check_evidence_lines((check_context or {}).get("parent_checks", ()))
    parent_lines = sorted(old_sites, key=lambda n: old.signature(n) is not None, reverse=True)[:8]
    old_facts = evidence_at(old, old_timeline, [*parent_lines, *parent_check_lines], words, 4500)
    options = ["The selected defect is still present or the alternative has the same problem.",
               "No sufficient positive evidence, including when the required point was never reached."]
    options += [f"Corrected: the observed evidence at candidate line {line} demonstrates the specified result."
                for line in facts]
    evidence = {"instruction": row["instruction"], "old_defect": finding["cause"],
                "positive_evidence_required": finding["expected"], "old_lines": before,
                "candidate_official_pass": row["success"], "parent_operations": old_facts,
                "candidate_windows": facts}
    if criteria:
        evidence["selected_acceptance_criteria"] = criteria
    if candidate_lines:
        evidence["requested_candidate_lines"] = list(candidate_lines)
    if mechanism:
        evidence["selected_mechanism"] = mechanism
    if checks:
        evidence["mechanical_checks"] = checks
    if check_context:
        evidence["mechanical_check_context"] = check_context
    replay_step = None
    if replay:
        at_fault = finding["start"] <= replay["parent_line"] <= finding["end"]
        evidence["same_prefix_replay"] = {**replay, "at_cited_site": at_fault}
        evidence["replay_note"] = ("Candidate steps were executed locally on the recorded prefix. "
                                   "The next checkpoint has no new model or tool response.")
    if actual_call is not None:
        operation = new.site(actual_call)
        evidence["matching_executed_call"] = {"line": actual_call, "operation_line": operation,
                                              "receipt_line": new.receipt_witness(operation)}
    if parent_row is not None:
        evidence.update(parent_official_checks=official_check_summary(parent_row),
                        candidate_official_checks=official_check_summary(row))
    request = {"question": "Which verdict is supported for this one previously localized defect?",
               "options": options, "thinking": "off", "skill": "Check the original subgoal, objects, parameters, "
               "scope and actual result. A missing error message, an offered action, or a different later failure "
               "alone cannot demonstrate correction. Judge only the selected defect, even when independent writes "
               "or later steps failed. Follow input references, recorded uses and actual effects. A scope label or a "
               "program name describes intent. Use measured facts about the actual output as given. "
               "A contradicted required property means the defect remains. Omitted data are insufficient evidence. "
               "Use receipts jointly when needed and select a contributing observed operation. "
               "Apply the original positive evidence requirement and the selected acceptance criteria. For a "
               "recovery requirement, trace the trigger and its first response. When the selected criteria allow "
               "equivalent prevention, use the executed replacement at the cited checkpoint and its linked receipts. "
               "If a bad first attempt caused the defect, a successful retry alone does not correct that attempt.",
               "state": json.dumps(evidence, ensure_ascii=False)}
    if state_finding:
        request["skill"] += (" For facts the harness needed to pass to Jev, cite the recorded candidate decision "
                             "request containing those facts. Use executed calls and receipts for claimed effects.")
    if candidate_finding:
        request["skill"] += (" For candidate presentation, cite the recorded ballot. For a required binding, "
                             "cite the recorded operation with the bound arguments and a linked actual call. "
                             "A binding can be correct even when an independent API error prevents the full write. "
                             "Use completed receipts or effects for any required execution outcome.")
    if failure_site == "jev_choice":
        request["skill"] += (" If the requirement is the decision itself, cite the recorded Jev choice at that "
                             "checkpoint. A choice does not establish a resulting API effect.")
    if check_context and check_context.get("parent_check_error"):
        request["skill"] += (" These checks did not establish the cited parent defect. Use their candidate "
                             "observations to locate proof and judge the original criterion directly.")
    elif any(check.get("passed") is False for check in checks):
        request["skill"] += (" Review the program's negative result against the recorded operation, scope and "
                             "criterion. Uphold a verified contradiction for the required behavior. If an allowed "
                             "equivalent route or an incorrectly addressed check explains the disagreement, "
                             "cite the observed proof of the selected correction and explain the difference.")
    result_evidence = json.loads(request["state"])
    if semantic_judge is not None:
        from optimizer_sol_judge import TRACE_READS, trace_reader

        def validate_witness(decision):
            if decision["index"] != 2:
                return decision
            replay_step = decision.get("witness_replay_step")
            if replay_step is not None:
                steps = replay["candidate_steps"] if replay and at_fault and control_site else ()
                if type(replay_step) is int and 1 <= replay_step <= len(steps) and steps[replay_step - 1]["event"] in CONTROL_EVENTS:
                    return decision
                return {**decision, "invalid_witness": replay_step, "index": 1,
                        "witness_problem": "This is not an observed replayed control step at the reviewed site."}
            ref = decision.get("witness_ref")
            witness = new.by_ref.get(ref, (None, None))[0] if isinstance(ref, str) else decision.get("witness_line")
            if type(witness) is int and (receipt_line := new.receipt_witness(witness)) is not None:
                decision = {**decision, "witness_operation_line": witness}
                witness = receipt_line
            event = new.events.get(witness, {}) if type(witness) is int else {}
            kind = event.get("event")
            ballot = (kind == "model" and event.get("operation") == "decide"
                      and type(event.get("response", {}).get("index")) is int)
            supplied = event.get("request", {})
            input_witness = ballot and ((state_finding and supplied.get("state"))
                                        or (candidate_finding and supplied.get("options")))
            binding_witness = (candidate_finding and kind == "native_operation"
                               and any(not no_official_call(call)
                                       for _, call in new.api_sites.get(witness, {}).get("calls", ())))
            unexecuted_call = bool(event) and new.cites_unexecuted_call(witness)
            if (event.get("node") != "session" and not unexecuted_call
                    and (kind in witness_events or input_witness or binding_witness)):
                return {**decision, "witness_line": witness}
            if not event:
                problem = "The reference does not identify a recorded event in the candidate trace."
            elif unexecuted_call:
                problem = "This candidate line does not record an actual API call or effect."
            else:
                problem = f"The recorded candidate event {kind} does not support this kind of finding."
            return {**decision, "invalid_witness": ref or witness, "index": 1,
                    "invalid_candidate_line": witness if event else None, "witness_problem": problem}

        options = options[:2] + ["Corrected. Cite the observed candidate evidence proving the local result."]
        decision = semantic_judge.judge({**request, "options": options}, out, unknown=1, validate=validate_witness,
                                        lookup=trace_reader(old, new), read_help=TRACE_READS)
        decision = validate_witness(decision)
        index, witness = decision["index"], decision.get("witness_line")
        replay_step = decision.get("witness_replay_step")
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
                 stage_budget=None):
        self.root, self.phase, self.parent = root, phase, parent
        self.current, self.runner = current, runner
        self.efficiency = phase_kind(phase) == "efficiency"
        self.findings = {f["id"]: {**f, "task": task} for task,r in reviews.items()
                         if not self.efficiency or current[task]["success"] for f in r["findings"]}
        self.selected_evidence = {}
        self.selected_sites = {}
        self.incoming_feedback = None
        self.repair_history = {}
        self.repair_selection = {}
        self.carried_categories = []
        self.trace_verdicts = {}
        self.repair_turns_left = repair_turns_left
        self.stage_budget = stage_budget
        self.required_kind = (stage_budget or {}).get("required_kind")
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

    def check_distinct_merge(self, merge):
        if self.required_kind != "consolidation" or not isinstance(merge, dict) or not merge.get("retired"):
            return
        for previous in self.stage_budget["previous_categories"]:
            old = previous.get("merge") or {}
            if (old.get("resource"), old.get("retired")) == (merge.get("resource"), merge["retired"]):
                raise ValueError("This specialized branch was already selected. Choose a distinct consolidation.")

    def opportunity_site(self, finding):
        row = self.current[finding["task"]]
        return [finding["task"], row["version"], row["seed"], finding["start"], finding["end"],
                finding["kind"], finding["cause"]]

    def has_untried_opportunity(self, selected=()):
        prior = [site for p in self.stage_budget["previous_categories"] for site in p.get("member_sites", [])]
        prior.extend(selected)
        return any(f["kind"] == self.required_kind and self.opportunity_site(f) not in prior
                   for f in self.findings.values())

    def prepare_check(self, finding, specs, evidence, defaults, program_names=()):
        specs = normalize_checks(specs, program_names=program_names)
        row = self.current[finding["task"]]
        before = evaluate_checks(specs, None, defaults, official_check_summary(row),
                                 finding=finding, evidence=evidence)
        if not observed_failure(finding, before):
            raise PublicCheckError("The checks did not demonstrate the cited fault on the parent trace.", before)
        return {"checks": specs, "parent": before}

    def select(self, message, *, recorded=None):
        groups = message["categories"]
        if message.get("reuse_categories") is True:
            if not self.carried_categories or not isinstance(groups, list):
                raise ValueError("Use reuse_categories only with supplied carried categories and a list of changes")
            explicit = {group["name"]: dict(group, members=list(group["members"])) for group in groups}
            if len(explicit) != len(groups):
                raise ValueError("Use unique category names")
            assigned = {key for group in explicit.values() for key in group["members"]}
            for old in self.carried_categories:
                if members := [key for key in old["members"] if key not in assigned]:
                    group = explicit.setdefault(old["name"], {**old, "members": []})
                    group["members"].extend(members)
            groups = list(explicit.values())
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
        assigned = set(all_ids)
        ungrouped = sorted(set(self.findings) - assigned)
        if len(assigned) != len(all_ids) or assigned - self.findings.keys():
            raise ValueError(f"Use each known finding at most once. Unknown {sorted(assigned-self.findings.keys())}; "
                             f"total assignments {len(all_ids)}")
        if efficiency and ungrouped:
            raise ValueError(f"Assign every efficiency finding once. Missing {ungrouped}")
        name = message["selected"]
        members = by_name[name]
        previous = (self.stage_budget or {}).get("previous_categories", ())
        if not self.required_kind and any(item["outcome"] == "deferred" and set(members) == set(
                item.get("members", ())) for item in previous):
            raise ValueError("Select a different category from those deferred in this stage")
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
        if self.required_kind and chosen_kind != self.required_kind:
            raise ValueError(f"This slot requires {self.required_kind}. Select a reviewed category of that kind.")
        member_sites = []
        if self.required_kind:
            member_sites = [self.opportunity_site(self.findings[key]) for key in members]
            prior_sites = [site for p in previous for site in p.get("member_sites", [])]
            if all(site in prior_sites for site in member_sites):
                raise ValueError("These same recorded opportunities were already selected in this stage.")
            self.check_distinct_merge(message.get("merge"))
        targets = sorted({self.findings[key]["task"] for key in members})
        proposed = message.get("checks", {})
        if not isinstance(proposed, dict) or set(proposed) - set(members):
            raise ValueError("Specify checks only for findings in the selected category")
        ready, fallback, unbound, check_setup = {}, {}, {}, {}
        defaults = self.defaults() if not efficiency and (
            proposed or any(self.findings[key].get("checks") for key in members)) else {}
        catalogue = self.root / "versions" / self.parent / "catalog.json"
        programs = set(read(catalogue).get("programs", ())) if not efficiency and catalogue.is_file() else set()
        self.selected_sites.clear()
        self.selected_evidence.clear()
        for task in targets:
            row = self.current[task]
            events = trace_events(row)
            timeline = trajectory(events, show_choices=True)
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
                if not efficiency:
                    line = decision_site(events, finding["start"], finding["end"], finding.get("decision_line"))
                    site = finding["start"] if line is None else line
                    ref = f"{task}:{site}"
                    if ref not in self.selected_sites:
                        self.selected_sites[ref] = site_evidence(events, site, ballot=line is not None)
                    self.selected_evidence[key] = {"excerpt": self.selected_evidence[key], "site": ref}
                specs = proposed.get(key, finding.get("checks"))
                if efficiency or specs in (None, []):
                    continue
                try:
                    ready[key] = self.prepare_check(finding, specs, indexed, defaults, program_names)
                except ValueError as error:
                    fallback[key] = str(error)
                    unbound[key] = specs
                    if isinstance(error, PublicCheckError):
                        check_setup[key] = {"parent_checks": error.observations,
                                            "parent_trace": check_excerpts(indexed, error.observations)}
                    reviewed = finding.get("checks")
                    if key in proposed and reviewed and not equal(specs, reviewed):
                        try:
                            ready[key] = self.prepare_check(finding, reviewed, indexed, defaults, program_names)
                        except ValueError:
                            continue
                        check_setup[key] = {**check_setup.get(key, {}), "using_reviewed_check": True}
                        unbound.pop(key)
                    continue
                if key in proposed and (reviewed := finding.get("checks")) and not equal(specs, reviewed):
                    try:
                        alternative = self.prepare_check(finding, reviewed, indexed, defaults, program_names)
                    except ValueError:
                        continue
                    if same_projection_from_another_program(ready[key]["checks"], alternative["checks"]):
                        ready[key]["alternative"] = alternative
        focus = {"categories": groups, "focus": name, "targets": targets, "members": members,
                 "evidence": message["reason"], "reuse": message["reuse"], "public_checks": ready,
                 "check_fallback": fallback}
        if not efficiency:
            if ungrouped:
                focus["ungrouped_findings"] = ungrouped
            comparisons = []
            comparison_ids = list(message.get("comparison_findings", ()))
            named_cases = set(message.get("comparison_cases", ()))
            for relation in self.repair_selection.get("shared_operations", {}).values():
                if set(members).intersection(relation["current_findings"]):
                    comparison_ids.extend(k for k in relation["current_findings"] if k not in members)
                    named_cases.update(relation["earlier_cases"][:2])
            for key in members:
                operation = self.findings[key].get("operation")
                if isinstance(operation, str):
                    relation = " ".join(operation.casefold().split())
                    for peer in self.repair_selection.get("related_wording", {}).get(relation, ()):
                        comparison_ids.extend(peer["current_findings"][:2])
                        named_cases.update(peer["earlier_cases"][:2])
            for key in dict.fromkeys(comparison_ids):
                if key in self.findings and key not in members:
                    f = self.findings[key]
                    comparisons.append({"instruction": self.current[f["task"]]["instruction"], "finding": f,
                        "read": {"origin": "current", "task": f["task"], "start": f["start"],
                                 "lines": f["end"] - f["start"] + 1}})
            for case in self.repair_history.values():
                if case["case"] in named_cases:
                    comparisons.append({"instruction": case["instruction"], "case": case["case"],
                        "read": {"index": "repair_history", "case": case["case"]}})
            if comparisons:
                focus["design_comparisons"] = comparisons
        if unbound:
            focus["unbound_checks"] = unbound
        if check_setup:
            focus["check_setup"] = check_setup
        if criteria := message.get("criteria"):
            if (not isinstance(criteria, dict) or set(criteria) - set(members)
                    or not all(isinstance(v, str) and v.strip() for v in criteria.values())):
                raise ValueError("Describe acceptance evidence for selected findings")
            focus["criteria"] = criteria
        if chosen_kind is not None:
            focus["kind"] = chosen_kind
        if member_sites:
            focus["member_sites"] = member_sites
        if chosen_kind == "consolidation" and (recorded is None or recorded.get("requires_merge")):
            focus["requires_merge"] = True
            if "merge" in message:
                focus["merge"] = message["merge"]
        if not efficiency and (self.repair_turns_left is not None or self.stage_budget is not None):
            selected = set(members)
            focus["scenarios"] = sorted({t.rsplit("_", 1)[0] for t in targets})
            focus["other_findings"] = {t: [key for key, f in self.findings.items()
                                           if f["task"] == t and key not in selected] for t in targets}
        return focus

    def refine_checks(self, focus, checks, unresolved):
        if (self.efficiency or not isinstance(checks, dict) or not checks
                or set(checks) - (set(unresolved) - set(focus["public_checks"]))):
            raise ValueError("Supply a check for an unresolved finding that has no bound test")
        ready, fallback = dict(focus["public_checks"]), dict(focus["check_fallback"])
        unbound = dict(focus.get("unbound_checks", {}))
        defaults = self.defaults()
        programmes = self.root / "versions" / self.parent / "catalog.json"
        names = set(read(programmes).get("programs", ())) if programmes.is_file() else set()
        for key, specs in checks.items():
            finding = self.findings[key]
            index = ExecutionEvidence(trace_events(self.current[finding["task"]]))
            ready[key] = self.prepare_check(finding, specs, index, defaults, names)
            fallback.pop(key, None)
            unbound.pop(key, None)
        return {**focus, "public_checks": ready, "check_fallback": fallback, "unbound_checks": unbound}

    def recheck_evidence(self, evidence, verdicts, rows):
        if self.efficiency or not isinstance(evidence, dict) or not evidence:
            raise ValueError('Use evidence keyed by unresolved repair finding with "candidate_lines"')
        lines_by_finding = {}
        for key, item in evidence.items():
            if verdicts.get(key, {}).get("verdict") != "unresolved" or not isinstance(item, dict):
                raise ValueError(f"Cite observed draft lines for an unresolved finding: {key}")
            index = ExecutionEvidence(trace_events(rows[self.findings[key]["task"]]))
            lines = item.get("candidate_lines", [])
            if not isinstance(lines, list):
                raise ValueError(f"Supply candidate_lines as a list of observed line numbers for {key}")
            lines = list(lines)
            if "witness_line" in item:
                lines.append(item["witness_line"])
            if "witness_ref" in item:
                ref = item["witness_ref"]
                if not isinstance(ref, str) or ref not in index.by_ref:
                    raise ValueError(f"Use an observed draft receipt reference for {key}")
                lines.append(index.by_ref[ref][0])
            if not lines or any(type(line) is not int or line not in index.events for line in lines):
                raise ValueError(f"Use an observed candidate line from this trial for {key}")
            lines_by_finding[key] = sorted(set(lines))
        return lines_by_finding

    def refine_cost_endpoints(self, focus, changes, verdicts):
        if not self.efficiency or not isinstance(changes, dict) or not changes or set(changes) - set(focus["members"]):
            raise ValueError("Supply cost endpoints for an unresolved selected efficiency finding")
        overrides = dict(focus.get("cost_endpoints", {}))
        defaults = self.defaults()
        for key, bounds in changes.items():
            if verdicts[key].get("status") != "endpoints_unmatched":
                raise ValueError(f"{key} needs a behavior or code change before realignment")
            finding = self.findings[key]
            available = anchors(trace_events(self.current[finding["task"]]), defaults)
            if (not isinstance(bounds, dict) or set(bounds) != {"after", "through"}
                    or not all(type(line) is int and line in available for line in bounds.values())
                    or not bounds["after"] <= finding["after"] < finding["through"] <= bounds["through"]):
                raise ValueError(f"Use enclosing observed parent intervals for {key}; anchors: {list(available)}")
            overrides[key] = bounds
        return {**focus, "cost_endpoints": overrides}

    def rebind_check_sources(self, focus, edits, unresolved, rows=None):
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
                selectors = coverage.get("actual")
                for selector in selectors if isinstance(selectors, list) else ():
                    source = selector.get("source") if isinstance(selector, dict) else None
                    if isinstance(source, str) and source in replacements:
                        selector["source"] = replacements[source]
                        changed.add(source)
            if changed != replacements.keys():
                raise ValueError(f"Use sources already named by the coverage check for {key}")
            finding = self.findings[key]
            task = finding["task"]
            if rows is not None:
                candidate = ExecutionEvidence(trace_events(rows[task]))
                sources = {event["source"] for _, event in candidate.receipts}
                missing = set(replacements.values()) - sources
                if missing:
                    raise ValueError(f"No draft receipt from {sorted(missing)}; observed sources: {sorted(sources)}")
            if key in ready:
                parent = ready[key]["parent"]
                ready[key] = {"checks": normalize_checks(specs), "parent": parent}
                continue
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
                            "expected_keys", "observed_keys", "missing_keys", "extra_keys", "duplicate_keys"}

            def proof(verdict):
                return {k: v for k, v in verdict.items() if k != "judgment_reused"}

            verdicts = dict(evidence["finding_verdicts"])
            blockers = []
            for key, verdict in evidence["finding_verdicts"].items():
                unchanged = equal(proof(verdict), proof(before.get("finding_verdicts", {}).get(key, {})))
                if unchanged and verdict["verdict"] not in {"resolved", "saved", "preserved"}:
                    blockers.append({"finding": key, "status": verdict.get("status", verdict["verdict"]),
                                     "next_action": verdict.get("next_action")})
                if (unchanged and verdict["verdict"] in {"resolved", "saved", "preserved"}
                        and not verdict.keys() <= set(summary_fields)):
                    brief = {k: verdict[k] for k in summary_fields if k in verdict}
                    for name in ("parent_checks", "observed_checks"):
                        if name in verdict:
                            brief[name] = [{k: v for k, v in check.items() if k in check_fields}
                                           for check in verdict[name]]
                    brief["unchanged_evidence"] = {**reference, "section": "finding_verdicts", "entry": key}
                    verdicts[key] = brief
            result["finding_verdicts"] = verdicts
            if blockers:
                result["unchanged_blockers"] = blockers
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
        endpoints = focus.get("cost_endpoints", {})
        findings = [{**self.findings[key], **endpoints.get(key, {})} for key in focus["members"]]
        consolidate = self.efficiency and any(f.get("kind") == "consolidation" for f in findings)
        merge_min_scenarios = (self.stage_budget or {}).get("merge_min_scenarios")
        current = {t: row for t, row in self.current.items() if row["success"]} if consolidate else targets
        retained = {} if recorded is None else recorded[2]
        checks_for = focus.get("public_checks", {})
        defaults = self.defaults() if self.efficiency or checks_for or focus.get("unbound_checks") else {}

        by_task = {}
        for finding in findings:
            if finding["id"] not in retained:
                by_task.setdefault(finding["task"], []).append(finding)

        def check(lane, finding, original, revised, row, entry, target_result=None):
            task = finding["task"]
            if consolidate and merge_min_scenarios:
                return {"verdict": "preserved" if row["success"] else "consolidation_unverified",
                        "status": "official_success" if row["success"] else "official_outcome_failed"}
            if self.efficiency:
                return measure_finding(finding, original, revised, defaults, row["success"], target_result)
            if entry["reuse"] and entry.get("reference") != "previous_draft":
                return {"verdict": "still_present", "reason": "complete trajectory unchanged",
                        "status": "unchanged_path", "next_action": "revise_harness_at_cited_parent_site",
                        "parent_excerpt": snippet(trajectory(original), finding["start"], finding["end"], 1000)}
            return self.verify_defect(finding, focus, lane, current[task], row,
                                      original, revised, defaults, out, entry)

        def traces_for(task, row):
            original = trace_events(current[task])
            revised = original if current[task] is row else trace_events(row)
            return original, revised

        from optimizer_sol_judge import JUDGMENT_WORKERS

        parallel = not self.efficiency and getattr(self.runner, "semantic_judge", None) is not None
        draft_dir = out if recorded is None else out.parent
        parent_impacts = preview_proofs(draft_dir)
        with ThreadPoolExecutor(max_workers=JUDGMENT_WORKERS) as pool:
            jobs = {}

            def examine_finding(finding, traces, row, entry):
                return check(self.runner, finding, *traces.result(), row, entry)

            def enqueue(task, row, entry):
                if task in by_task:
                    traces = pool.submit(traces_for, task, row)
                    for finding in by_task[task]:
                        jobs[finding["id"]] = pool.submit(examine_finding, finding, traces, row, entry)

            if recorded is None:
                options = {"on_result": enqueue} if parallel else {}
                if parent_impacts:
                    options["parent_impacts"] = parent_impacts
                try:
                    rows, impact = sampled_rows(self.root, self.runner, version, current, current, out / "targets",
                                                previous=previous_trials(out), **options)
                except BaseException:
                    for job in jobs.values():
                        job.cancel()
                    raise
            else:
                rows, impact, _ = recorded

            if parallel:
                # The official row and full trace must be available before any local verdict.
                for task in sorted(by_task):
                    if by_task[task][0]["id"] not in jobs:
                        enqueue(task, rows[task], impact[task])
                verdicts = {f["id"]: jobs[f["id"]].result() for task in sorted(by_task) for f in by_task[task]}

        regressed = {t: r for t, r in current.items() if consolidate and not rows[t]["success"]}
        results = target_execution_feedback({**targets, **regressed}, rows)

        def examine(lane, task):
            row = rows[task]
            original, revised = traces_for(task, row)
            return {f["id"]: check(lane, f, original, revised, row, impact[task], results.get(pair_key(row)))
                    for f in by_task[task]}

        if not parallel:
            checks = (self.runner.dispatch(by_task, examine) if hasattr(self.runner, "dispatch")
                      else {task: examine(self.runner, task) for task in sorted(by_task)})
            verdicts = {key: value for outcomes in checks.values() for key, value in outcomes.items()}
        verdicts = {**retained, **verdicts}
        rejected = [key for key, value in verdicts.items() if value["verdict"] not in {"resolved", "saved", "preserved"}]
        feedback = {"target_passed": [t for t in targets if rows[t]["success"]], "finding_verdicts": verdicts,
                    "target_tokens": [token_sum(targets), sum(rows[t]["total_tokens"] for t in targets)],
                    "unresolved_findings": rejected,
                    "target_results": results, "impact": impact}
        if regressed:
            feedback["lost"] = [pair_key(r) for r in regressed.values()]
            return False, rows, {}, {**feedback, "reason": "consolidation broke a current official success"}
        if rejected:
            return False, rows, {}, {**feedback, "reason": "selected findings not all verified"}
        if consolidate and (focus.get("requires_merge") or "merge" in focus):
            proof = consolidation_evidence(self.root, self.runner.archive, self.parent, version,
                                           targets, rows, focus.get("merge"), min_scenarios=merge_min_scenarios)
            feedback["consolidation"] = proof
            if proof["status"] != "verified":
                return False, rows, {}, {**feedback, "reason": "shared implementation not verified"}
        protected.update(successes(self.current))
        checked = successes(rows)
        candidates = {t: row for t, row in self.current.items() if row["success"] and t not in impact
                      and pair_key(row) not in checked and (Path(row["folder"]) / "trace.jsonl").is_file()}
        replayed_successes = {}
        if candidates:
            options = {"parent_impacts": parent_impacts} if parent_impacts else {}
            proofs = impacts(self.root, self.runner.archive, version, candidates, out / "protected_impact", **options)
            replayed_successes = {pair_key(candidates[t]): proof for t, proof in proofs.items() if proof["reuse"]}
        return retain_successes(self.runner, self.parent, version, protected, checked, draft_dir, feedback, rows,
                                require_determined=True, replayed_successes=replayed_successes)

    def verify_defect(self, finding, focus, lane, parent_row, row, original, revised, defaults, out, impact):
        key = finding["id"]
        declared = focus.get("public_checks", {}).get(key, {})
        specs = declared.get("checks")
        alternative = declared.get("alternative")
        semantic_judge = getattr(lane, "semantic_judge", None)
        unbound = focus.get("unbound_checks", {}).get(key)
        setup = focus.get("check_setup", {}).get(key, {})
        replay = impact.get("first_parent_difference", impact).get("replay")
        criteria = focus.get("criteria", {}).get(key)
        lines = focus.get("candidate_lines", {}).get(key, ())
        official = official_check_summary(row) if specs or unbound else {}
        scope = json.dumps([specs, alternative, {s["tool"]: defaults.get(s["tool"], {}) for s in specs or [] if "tool" in s},
                            unbound, setup, official, replay, criteria, lines],
                           sort_keys=True)
        cache_key = (key, parent_row["folder"], row["folder"], row["seed"])
        cached = self.trace_verdicts.get(cache_key)
        if (impact["reuse"] and impact.get("reference") == "previous_draft"
                and cached is not None and cached[0] == scope):
            return {**cached[1], "judgment_reused": True}
        observed = []
        evidence_checks, check_context = (), None
        program_rejected = False
        indexed = ExecutionEvidence(revised)
        parent_index = ExecutionEvidence(original)
        if specs:
            observed = evaluate_checks(specs, None, defaults, official, evidence=indexed, replay=replay)
            # The reviewed producer can supply the same proof when the tentative producer is absent.
            if alternative and observed[0].get("output_missing"):
                reviewed = evaluate_checks(alternative["checks"], None, defaults, official, evidence=indexed)
                if reviewed[0].get("outputs"):
                    declared, observed = alternative, reviewed
            if match := matching_projection(specs, observed, indexed, defaults, official, replay):
                source, occurrence, observed = match
                observed[0]["equivalent_producer"] = {"source": source, "occurrence": occurrence}
            program_rejected = any(check["passed"] is False for check in observed)
            if all(check["passed"] for check in observed) or (program_rejected and semantic_judge is None):
                status = "still_present" if program_rejected else "resolved"
                result = {"verdict": status, "verification": "program", "observed_checks": observed,
                          "parent_checks": declared.get("parent", [])}
                if status == "still_present":
                    result.update(status="observed_mismatch", next_action="revise_harness",
                                  parent_trace=check_excerpts(parent_index, result["parent_checks"]),
                                  candidate_trace=check_excerpts(indexed, observed))
                if replay and any("transition" in spec for spec in specs):
                    result["same_prefix_replay"] = replay
                self.trace_verdicts[cache_key] = (scope, result)
                return result
            evidence_checks = observed
            check_context = {"checks": declared["checks"], "parent_checks": declared.get("parent", [])}
        elif semantic_judge is not None and unbound and "parent_checks" in setup:
            # A check that could not prove the parent fault can still locate useful candidate receipts.
            programs = {e["program"] for index in (parent_index, indexed) for _, e in index.programs}
            try:
                candidate_specs = normalize_checks(unbound, program_names=programs)
            except ValueError:
                candidate_specs = ()
            if candidate_specs:
                evidence_checks = evaluate_checks(candidate_specs, None, defaults, official, evidence=indexed, replay=replay)
                check_context = {"checks": candidate_specs, "parent_checks": setup["parent_checks"],
                                 "parent_check_error": focus.get("check_fallback", {}).get(key) or
                                 "The check did not establish the parent fault."}
        verdict = local_defect(finding, row, trajectory(original), trajectory(revised), lane,
                               out / "findings" / key.replace("/", "_"), parent_row=parent_row,
                               mechanism=focus.get("focus"), checks=evidence_checks, parent_evidence=parent_index,
                               candidate_evidence=indexed, semantic_judge=semantic_judge,
                               replay=replay, criteria=criteria, candidate_lines=lines, check_context=check_context)
        compact = {k: verdict[k] for k in ("verdict", "witness_line", "judge")}
        if program_rejected:
            compact.update(verification="sol", program_verdict="still_present")
        compact["judge_evidence"] = verdict["evidence"]
        if "same_prefix_replay" in verdict["evidence"]:
            compact["same_prefix_replay"] = verdict["evidence"]["same_prefix_replay"]
        if match := verdict["evidence"].get("matching_executed_call"):
            compact["matching_executed_call"] = match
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
            compact["candidate_lines"] = [int(n) for n in windows]
            if observed:
                compact["unobserved_checks"] = observed
                for n, event in reversed(revised):
                    if event["event"] in ("execution_error", "native_feedback"):
                        compact["last_blocker"] = {"line": n, "detail": event.get("error", event.get("reason"))}
                        break
        if compact["verdict"] != "resolved":
            compact["parent_trace"] = verdict["evidence"]["parent_operations"]
            if verdict["verdict"] == "still_present":
                compact.update(status="observed_mismatch", next_action="revise_harness")
            elif "invalid_witness" in compact["judge"]:
                compact.update(status="unsupported_reference", next_action="inspect_citation_on_same_draft",
                               reason=compact["judge"].get("witness_problem", "The cited evidence was unsupported."))
            elif any(check.get("checkpoint_missing") or check.get("input_missing") for check in observed):
                compact.update(status="checkpoint_not_reached", next_action="inspect_last_observed_prerequisite")
            elif key in focus.get("unbound_checks", {}):
                compact.update(status="unbound_check", next_action="refine_check_on_same_draft",
                               check_setup=focus.get("check_setup", {}).get(key, {}),
                               check_setup_error=focus["check_fallback"].get(key))
            else:
                compact.update(status="insufficient_evidence", next_action="inspect_decisive_evidence_or_defer")
            if compact["verdict"] == "unresolved" and match:
                lines = [line for line in (match["line"], match["receipt_line"]) if line is not None]
                compact["recheck"] = {"action": "verify", "evidence": {key: {"candidate_lines": lines}}}
        self.trace_verdicts[cache_key] = (scope, compact)
        return compact
