"""Per-trajectory Sol review and local cost measurement from observed AppWorld events."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

from optimizer_local_checks import CHECK_INSTRUCTIONS
from optimizer_retention import equal
from optimizer_sol import ResponsesSol, budgeted_turn, phase_kind, save
from optimizer_tools import compact_value, execution_highlights, official_check_summary, public_event, read, training_trace


REVIEW_WORKERS = 8


def review_reply(answer):
    """Use a complete review object when stray trailing text adds no other JSON payload."""
    answer = answer.strip()
    try:
        value, end = json.JSONDecoder().raw_decode(answer)
    except json.JSONDecodeError:
        return answer
    if isinstance(value, dict) and value.get("action") in ("inspect", "review"):
        if not any(character in "{}[]" for character in answer[end:]):
            return answer[:end]
    return answer


class AccountSol:
    parameters = ResponsesSol.parameters

    def __init__(self, root, *, continuing_review=False, continuing_phase=False):
        self.root = root
        self.continuing_review = continuing_review
        self.continuing_phase = continuing_phase
        self.session = self.thread = self.configuration = None
        self.evidence_ids, self.site_lines = set(), set()
        self.phase_data = {}
        os.environ.setdefault("JEV_SOL_PROVIDER", "openai_http")

    @contextmanager
    def conversation(self, *, review=False):
        actor = AccountSol(self.root, continuing_review=review, continuing_phase=not review)
        try:
            yield actor
        finally:
            if actor.session is not None:
                actor.session.close()

    def review_input(self, data, *, first):
        if first:
            windows = [*data["opened_windows"], *data["evidence_so_far"]["excerpts"]]
            self.evidence_ids.update(item["id"] for item in windows if "id" in item)
            self.site_lines.update(data.get("focused_sites", {}))
            return data

        reopen = set(data.get("reopen_evidence", ()))
        windows = []
        for item in data["opened_windows"]:
            evidence_id = item.get("id")
            if evidence_id in self.evidence_ids and evidence_id not in reopen:
                windows.append({"id": evidence_id, "already_open": True})
            else:
                windows.append(item)
            if evidence_id is not None:
                self.evidence_ids.add(evidence_id)
        sites = {line: value for line, value in data.get("focused_sites", {}).items() if line not in self.site_lines}
        self.site_lines.update(sites)
        return {"turn": data["turn"], "opened_windows": windows, "focused_sites": sites,
                "feedback": data["feedback"],
                **({"previous_findings": data["previous_findings"]} if "previous_findings" in data else {})}

    def phase_input(self, data, *, first):
        previous, self.phase_data = self.phase_data, data
        if first:
            return data
        updates = {key: value for key, value in data.items()
                   if key == "requested_evidence" or key not in previous or not equal(previous[key], value)}
        if removed := sorted(previous.keys() - data.keys()):
            updates["removed_fields"] = removed
        return updates

    def generate(self, request):
        from jev_harness.sol_account import SolAccount

        data = json.loads(request["input"])
        folder = self.root / "account" / data["batch"] / data["phase"]
        if data.get("review_task"):
            folder = folder / "reviews" / data["review_task"]
        folder = folder / f"turn_{data['turn']:02d}"
        first = self.session is None
        continuing = self.continuing_review or self.continuing_phase
        session = SolAccount(folder, folder) if first else self.session
        if continuing:
            self.session = session
        try:
            if first:
                instructions = request["instructions"]
                if self.continuing_review:
                    instructions += (" This is a continuing review of the same trajectory. Subsequent messages "
                                     "contain new evidence and feedback. Use earlier records for what you have "
                                     "already established. already_open identifies the same window above. Request its "
                                     "evidence ID to see its full contents again if needed. Cite the original trace lines.")
                elif self.continuing_phase:
                    instructions += (" This thread covers one optimization category. The first message contains the complete "
                                     "task context. Later messages supply changed fields and requested evidence. Keep the "
                                     "most recent value of each field. A field listed in removed_fields is no longer current. "
                                     "Use the original evidence IDs to request material again.")
                thread = session.start(folder, instructions)
                if continuing:
                    self.thread = thread
                    self.configuration = read(folder / "model.json")
            else:
                thread = self.thread
                save(folder / "model.json", self.configuration)
            prompt = request["input"]
            if self.continuing_review:
                prompt = json.dumps(self.review_input(data, first=first), ensure_ascii=False, separators=(",", ":"))
            elif self.continuing_phase:
                prompt = json.dumps(self.phase_input(data, first=first), ensure_ascii=False, separators=(",", ":"))
            answer = session.turn(thread, prompt, folder)
            if self.continuing_review:
                answer = review_reply(answer)
            usage = read(folder / "usage.json")
            return answer, usage.get("inputTokens"), usage.get("outputTokens")
        finally:
            if not continuing:
                session.close()


def trace_events(row):
    return list(training_trace(Path(row["folder"]).parent, row["task_id"]))


def tokens(event):
    if event["event"] != "model":
        return 0
    result = event["response"]
    return result.get("input_tokens", 0) + result.get("output_tokens", 0) + (
        result.get("readout_tokens", 0) if event["operation"] == "decide" else 0)


def trajectory(events, *, show_choices=False):
    """One line-numbered public operational record per meaningful event, including every inference."""
    rows = []
    for line, e in events:
        tag = e["event"]
        if tag == "api" and e.get("node") == "session":
            continue
        if tag == "model":
            req, res = e["request"], e["response"]
            item = {"op": e["operation"], "purpose": req.get("purpose"), "tokens": tokens(e)}
            if e["operation"] == "generate":
                item["output"] = compact_value(res.get("text", ""), 500)
            else:
                item["question"] = req.get("question")
                options = req.get("options")
                if show_choices and isinstance(options, list) and options:
                    selected = res.get("index")
                    visible = list(range(min(3, len(options))))
                    if type(selected) is int and 0 <= selected < len(options):
                        item["selected_index"] = selected
                        if selected not in visible:
                            visible.append(selected)
                    item["option_count"] = len(options)
                    item["option_examples"] = {i: compact_value(options[i], 100) for i in visible}
        elif tag == "api":
            value = e.get("response", {})
            item = {"tool": e["app"] + "__" + e["api"], "args": compact_value(e["arguments"], 270),
                    "result": compact_value(value.get("value", value.get("output")), 320)}
        elif tag == "jev_choice":
            item = {k: e[k] for k in ("stage", "goal", "selected", "label") if k in e}
        elif tag == "native_operation":
            item = {"tool": e["tool"], "calls": e["count"], "args": compact_value(e["arguments"], 420),
                    "refs": list(e.get("sources", {}))}
        elif tag == "native_observation":
            item = {"tool": e["source"], "ref": e["ref"], "complete": e["complete"],
                    "count": e.get("count"), "values": compact_value(e["value"], 540)}
        elif tag == "native_effect":
            item = {"tool": e["tool"], "effect": compact_value(e.get("effect"), 300),
                    "response": compact_value(e.get("response"), 270)}
        elif tag == "summary":
            item = {k: e[k] for k in ("success", "error", "api_calls") if k in e}
        else:
            item = public_event(e)
            if item is None:
                continue
            item = {k: v for k, v in item.items() if k != "event"}
        rows.append([line, tag, compact_value(item, 1100)])
    return rows


def decision_site(events, start, end, decision_line=None):
    """Locate an observed decision, without blaming a prior ballot for a generated or deterministic step."""
    if decision_line is not None:
        if type(decision_line) is not int or not any(n == decision_line and e["event"] == "model" and e["operation"] == "decide"
                   for n, e in events if n <= end):
            raise ValueError("decision_line must name an actual Jev ballot at or before the reported defect")
        return decision_line
    candidates = [n for n, e in events if start <= n <= end and e["event"] == "model" and e["operation"] == "decide"]
    if candidates:
        return candidates[0] if len(candidates) == 1 else None
    # The choice record immediately after a ballot belongs to that ballot. An unrelated
    # earlier decision is not a substitute for the observed failing operation.
    for i, (n, e) in enumerate(events):
        if start <= n <= end and e["event"] == "jev_choice" and i:
            line, previous = events[i - 1]
            if previous["event"] == "model" and previous["operation"] == "decide":
                return line
    return None


def observed_step(line, event):
    item = public_event(event)
    if item is None:
        return None
    tag = event["event"]
    if tag == "api":
        detail = {"tool": item["tool"], "arguments": compact_value(item["arguments"], 370),
                  "result": compact_value(item["result"], 420),
                  **{k: event["response"][k] for k in ("api_calls", "api_budget_hit", "done") if k in event["response"]}}
    elif tag == "native_observation":
        detail = {k: event[k] for k in ("ref", "source", "count", "complete") if k in event}
        detail["value"] = compact_value(event.get("value"), 420)
    else:
        detail = compact_value(item, 650)
    return {"line": line, "event": tag, "detail": detail}


def site_evidence(events, site, *, ballot=False):
    """Exact menu and active skill, separately from logged goals and subsequent public outcomes."""
    packet = {"line": site}
    work = next(((n, e) for n, e in reversed(events) if n <= site and e["event"] == "work_state"), None)
    if work:
        packet["logged_work_state"] = {"line": work[0], "snapshot": compact_value(work[1], 1500)}
    if ballot:
        menu = next((e for n, e in events if n == site - 1 and e["event"] == "semantic_menu"), None)
        if menu:
            packet["menu_construction"] = {"line": site - 1, "record": compact_value(menu, 1200)}
    else:
        # Bindings and their immediate rejection can follow a generate call without a ballot.
        for n, e in reversed(events):
            if n > site:
                continue
            if e["event"] == "model" and e.get("operation") == "generate":
                packet["generated_step"] = {"line": n, "purpose": e["request"].get("purpose"),
                                            "output": compact_value(e["response"].get("text"), 500)}
            if e["event"] not in {"native_feedback", "native_generated_binding"}:
                break
    relevant = {"api", "native_operation", "native_observation", "native_effect", "native_feedback",
                "execution_error", "handoff", "jev_choice", "native_generated_binding", "program_run", "summary"}
    facts = {}
    for n, e in events:
        if n < site:
            continue
        tag = e["event"]
        if n == site and ballot:
            req, res = e["request"], e["response"]
            packet["jev_input"] = {k: req.get(k) for k in ("question", "options", "skill")}
            packet["jev_input"]["state"] = compact_value(req.get("state"), 1600)
            packet["selected_index"] = res.get("index")
            options, index = req.get("options"), res.get("index")
            if isinstance(options, list) and type(index) is int and 0 <= index < len(options):
                packet["selected_option"] = options[index]
            continue
        if n != site and tag == "model":
            packet["next_model_line"] = n
            outcomes = {"api", "native_observation", "native_effect", "native_feedback",
                        "execution_error", "program_run", "summary"}
            if not outcomes.intersection(facts):
                intervening = []
                for line, following in events:
                    if line < n:
                        continue
                    if following["event"] == "model":
                        intervening.append(line)
                    elif following["event"] in outcomes and (step := observed_step(line, following)):
                        packet["next_observed_outcome"] = {"intervening_model_lines": intervening, **step}
                        break
            break
        if n != site and tag == "native_operation" and "native_operation" in facts:
            break
        if tag == "jev_choice" and ballot:
            packet["choice_record"] = {"line": n, **{k: e[k] for k in ("selected", "label", "stage", "skill_rule",
                                                                       "page_start", "index", "option_count")
                                                      if k in e}}
        elif (tag in relevant or n == site) and (row := observed_step(n, e)) is not None:
            seen = facts.setdefault(tag, [])
            if len(seen) == 2:
                seen.pop()
            seen.append(row)
    packet["observed_steps"] = sorted((item for rows in facts.values() for item in rows), key=lambda r: r["line"])
    return packet


def review_sites(events):
    """Give the reviewer decision evidence for the first observed trouble and the last decision up front."""
    last, first_trouble = None, None
    for n, event in events:
        if event["event"] == "model":
            last = n if event["operation"] == "decide" else None
        if first_trouble is None and event["event"] in ("native_feedback", "execution_error"):
            first_trouble = last or n
    sites = {}
    indexed = dict(events)
    for n in (first_trouble, last):
        if n is not None:
            sites[n] = site_evidence(events, n, ballot=indexed[n]["event"] == "model")
    return sites


def declared_defaults(functions):
    result = {}
    for description in functions:
        function = description["function"]
        properties = function.get("parameters", {}).get("properties", {})
        defaults = {k: p["default"] for k, p in properties.items() if "default" in p}
        if defaults:
            result[function["name"]] = defaults
    return result


def anchors(events, defaults=None):
    """Use public action outcomes to align a cost interval when lines move between versions."""
    result = {0: ["start"]}
    seen = {}
    for line, e in events:
        tag = e["event"]
        if tag == "summary":
            result[line] = ["end"]
        elif tag == "native_effect" or (tag == "native_observation" and "__" in e["source"]):
            name = e["tool"] if tag == "native_effect" else e["source"]
            # Align on the same public objects, including repeated identical writes/reads.
            identity = e.get("effect") if tag == "native_effect" else e.get("value")
            if tag == "native_effect" and defaults and name in defaults and isinstance(identity, dict):
                # Apply only values declared by this official API. Explicit nondefaults and all
                # observed read results still participate in the complete endpoint comparison.
                identity = {**defaults[name], **identity}
            key = json.dumps([tag, name, identity], sort_keys=True, ensure_ascii=False)
            seen[key] = seen.get(key, 0) + 1
            result[line] = [tag, name, identity, seen[key]]
    return result


def measured_span(events, left, right, defaults=None):
    points = anchors(events, defaults)
    start = next((i for i, value in points.items() if value == left), None)
    end = next((i for i, value in points.items() if value == right), None)
    if start is None or end is None or start >= end:
        return {"matched": False, "start": start, "end": end}
    return {"matched": True, "start": start, "end": end,
            "tokens": sum(tokens(e) for i, e in events if start < i <= end),
            "model_calls": sum(e["event"] == "model" for i, e in events if start < i <= end)}


REVIEW = """Inspect this one real training trajectory. Its ordered public timeline includes the API and inference
steps, their original line numbers, choices, effects, errors and costs. Values and repeated prompts have been
shortened. For more detail request {"action":"inspect","reads":[{"start":12,"lines":6,"offset":0}]}.
Return JSON {"action":"review","findings":[{"start":12,"end":17,"cause":"specific mechanism at these lines",
"expected":"positive observable evidence of the intended result"}]}. These individual reviews are outside the
phase's optimization budget. Diagnose independent demonstrated errors; distinguish causes from downstream symptoms.
Use the task and receipts. Do not guess missing facts. For failed tasks include at least one finding and mark
uncertain causal explanations as such. For successful tasks review every costly opportunity worth changing.
Each efficiency finding must additionally give "after" and "through", line numbers from cost_anchors enclosing
its inference cost, and "reuse" naming existing components, missing bindings or a portable substitution. Cite at
least one actual paid model call in start..end within that cost interval. Pick the
smallest interval whose endpoint effects should also exist on a correct alternative route. Zero denotes task start.
When no saving is justified, return an empty findings list with none_reason. A review action proposes no edits.
For each repair finding give the smallest observable correction supported by the cited step. Independent
errors earlier or later belong to their own findings, even when they keep the whole task incorrect.
Locate the earliest demonstrated fault: missing work-state requirement, missing option, wrong choice of an
available option, incorrect execution binding, or failure to consume an available result. Another cause or
uncertainty is allowed. Include layer and, for a Jev choice, decision_line. If a valid option existed, cite its
index, the selected index and the actual question/skill. For deterministic or generated actions cite their own
lines. focused_sites shows complete options and the actual skill, the state supplied to Jev, the separately logged
work state, and the observed next steps before the next inference. Page any shortened field by its trace line.
Use those facts to identify what remains for Jev to decide and the next actual consumer. If a newly identified
ballot is expanded after your review, confirm or revise the findings on that evidence."""

ERROR_FAMILIES = ("evidence_scope", "objects_relations_calculation", "tools_bindings_execution",
                  "recovery_progress", "delivery_completion", "answer_submission")
FAILURE_SITES = ("work_state", "capability", "candidate_generation", "candidate_presentation",
                 "jev_choice", "execution", "writeback")


REPAIR_CONTEXT = """
For each finding supply error_family, the main observed failure type, and failure_site, the earliest
demonstrated location. Use these exact error_family values:
evidence_scope, objects_relations_calculation, tools_bindings_execution, recovery_progress,
delivery_completion, answer_submission.
Use these failure_site values: work_state, capability, candidate_generation, candidate_presentation,
jev_choice, execution, writeback, or unknown. Use unknown for missing evidence and add related_families
only when useful. Separate independent later errors. A missing candidate, a candidate off the visible
page, and choosing a different visible candidate require different fixes.
For each repair finding include operation (a short relation or decision independent of the app),
bindings (which observed inputs and their roles can vary), and consumer (the next step that needs the result).
Reuse a previous_operations term when its meaning matches; otherwise describe the new operation plainly.
Distinguish opposite operations, e.g. a difference from an intersection, using the instruction and receipts.
At the earliest decision where the user's intent matters, check whether Jev was offered the relevant
interpretations or a lexical rule already selected the operation, direction, recipient, arguments or finish.
Distinguish that case from literal extraction, schema validation and execution with already chosen bindings.
Also return delivery with required, observed, remaining, and lines citing this run. Include extra writes
and incomplete coverage when visible. Mark unknown quantities as unknown. Earlier local fixes are history;
use this refreshed run to decide what remains. If the proved result is still present, trace the first
consumer that failed to use it, and identify the still-unfulfilled user requirement. If an earlier fix
really regressed, cite the changed public action. Catalogue entries describe available capabilities, not use."""

EFFICIENCY_REVIEW = """Inspect this successful AppWorld trajectory, including the public steps, costs and
online components. Request details with {"action":"inspect","reads":[{"start":12,"lines":6,"offset":0}]}.
Return {"action":"review","findings":[{"kind":"saving","start":12,"end":17,"after":10,"through":18,
"cause":"observed opportunity","expected":"observable behavior to preserve","reuse":"existing component and binding"}]}.
Mark paid inference that can be eliminated as "saving". Mark specialized programs, state rules, menus, skills
or executor branches that can share an existing implementation as "consolidation". For each consolidation,
name the branch, the common operation, and which fixed fields, objects or task-specific conditions could be
bound from public inputs. Name a likely existing receiver when the trace and catalogue support one.
Consider merging wording-specific routes into one Jev choice about intent. Check the
actual chosen effect and count any added Jev call when comparing cost. The optimizer
will group these opportunities across successful tasks. Cite the applicable trace even if it used no paid inference.
For a saving, cite an actual paid model call inside start..end and
after..through. For both, choose ordered after and through lines from cost_anchors that enclose the affected span
and should still exist after the change. Zero denotes task start. Use start and end of the task if the intervening
public reads can legitimately change. Return empty findings with none_reason if neither improvement is supported.
A review action proposes no edits."""


def review_one(root, batch, phase, row, provider, catalogue, previous=None, *, previous_stage="repair_1",
               catalogue_version=None, prior_repairs=()):
    from optimizer_campaign import inspect_windows, remembered_evidence

    task = row["task_id"]
    out = root / "rounds" / batch / phase / "reviews" / task
    final = out / "review.json"
    if final.is_file():
        return read(final)
    efficiency = phase_kind(phase) == "efficiency"
    same_catalogue = catalogue_version is not None and previous and previous.get("catalogue_version") == catalogue_version
    if (not efficiency or same_catalogue) and previous and not any(out.glob("turn_*.json")) and (
            previous["task"] == task and all(previous[k] == row[k] for k in ("folder", "seed", "version"))):
        # A refresh retains the original row only after its complete path replayed identically.
        result = {**previous, "reused_from_stage": previous_stage,
                  "calls_outside_budget": 0, "input_tokens": 0, "output_tokens": 0}
        save(final, result)
        return result
    events = trace_events(row)
    timeline = trajectory(events, show_choices=True)
    anchor_map = anchors(events) if efficiency else {}
    context = {"batch": batch, "phase": phase, "review_task": task, "instruction": row["instruction"],
               "official_pass": row["success"], "official_checks": official_check_summary(row),
               "total_online_tokens": row["total_tokens"], "timeline": timeline}
    if anchor_map:
        context.update(cost_anchors={k: value[:2] for k, value in anchor_map.items()},
                       online_components=catalogue)
    if not efficiency:
        context["online_components"] = {k: catalogue[k] for k in ("programs", "skills", "previous_operations") if k in catalogue}
        if prior_repairs:
            context["previous_local_repairs"] = prior_repairs
    sites = {} if efficiency else review_sites(events)
    indexed = dict(events)
    windows, opened, feedback, reopen = {}, [], "", []
    turn = 0
    instructions = EFFICIENCY_REVIEW if efficiency else REVIEW + REPAIR_CONTEXT + "\n\n" + CHECK_INSTRUCTIONS
    instructions += (" All windows requested together are returned in opened_windows. Use a next_read for "
                     "more characters, next_window for later lines, or an evidence ID to reopen a prior page.")
    while True:
        turn += 1
        payload = {**context, "turn": turn, "opened_windows": opened,
                   "evidence_so_far": remembered_evidence(windows, opened), "feedback": feedback,
                   "reopen_evidence": reopen}
        if not efficiency:
            payload["focused_sites"] = dict(sites)
        msg = budgeted_turn(provider, out, turn, {"turns": turn}, instructions, payload)
        reopen = []
        try:
            if msg.get("action") == "inspect":
                requests = []
                for window in msg["reads"]:
                    request = {k: window[k] for k in ("start", "lines", "offset") if k in window}
                    requests.append({"id": window["id"]} if "id" in window else {**request, "task": task})
                reopen = [str(request["id"]) for request in requests if "id" in request]
                opened = inspect_windows(requests, out / f"evidence_{turn:02d}.json", root, root,
                                         {"current": {task: row}}, windows)
                feedback = ""
                continue
            findings = msg["findings"]
            if msg.get("action") != "review" or not isinstance(findings, list):
                raise ValueError("Return a review with a findings list")
            if not findings and (not efficiency or not msg.get("none_reason")):
                raise ValueError("Explain the observed failure, or explain why this success has no supported improvement")
            newly_located = {}
            for n, f in enumerate(findings, 1):
                if not (type(f["start"]) is int and type(f["end"]) is int and
                        1 <= f["start"] <= f["end"] <= len(events) and f["cause"] and f["expected"]):
                    raise ValueError("Give real trace lines, a cause, and the positive expected effect")
                f["id"] = f"{task}/{n}"
                if not efficiency:
                    if f.get("error_family") not in ERROR_FAMILIES:
                        f["error_family"] = "unknown"
                    if f.get("failure_site") not in FAILURE_SITES:
                        f["failure_site"] = "unknown"
                    related = f.get("related_families", [])
                    f["related_families"] = [x for x in related if x in ERROR_FAMILIES and
                                              x != f["error_family"]] if isinstance(related, list) else []
                    line = decision_site(events, f["start"], f["end"], f.get("decision_line"))
                    if line is not None:
                        f["decision_line"] = line
                    site = f["start"] if line is None else line
                    if site not in sites and indexed[site]["event"] in {
                            "model", "work_state", "api", "native_operation", "native_feedback", "program_run",
                            "native_generated_binding", "native_observation", "native_effect", "handoff", "execution_error"}:
                        newly_located[site] = site_evidence(events, site, ballot=line is not None)
                if efficiency:
                    kind = f.get("kind", "saving")
                    if kind not in ("saving", "consolidation"):
                        raise ValueError("An efficiency finding is a saving or a consolidation")
                    f["kind"] = kind
                    after, through = f["after"], f["through"]
                    if not f.get("reuse") or after not in anchor_map or through not in anchor_map or after >= through:
                        raise ValueError("Choose ordered cost_anchors and identify a reusable component")
                    if kind == "consolidation" and not after < f["start"] <= f["end"] <= through:
                        raise ValueError("Enclose the cited specialized path in the consolidation interval")
                    f["cited_model_tokens"] = sum(tokens(e) for i, e in events if after < i <= through
                                                  and f["start"] <= i <= f["end"])
                    if kind == "saving" and not f["cited_model_tokens"]:
                        raise ValueError("Include the targeted paid inference line in both the finding and cost interval")
            delivery = msg.get("delivery")
            if not efficiency and delivery is not None:
                if not isinstance(delivery, dict) or not isinstance(delivery.get("lines"), list) or not all(
                        type(n) is int and n in indexed for n in delivery["lines"]):
                    raise ValueError("Cite original trace lines in delivery.lines; use an empty list for unknown evidence")
            if newly_located:
                sites.update(newly_located)
                context["previous_findings"] = findings
                feedback = ("The sites you located have now been expanded in focused_sites. Confirm or correct "
                            "the findings using the recorded decision or operation, state and observed steps.")
                continue
            break
        except (ValueError, TypeError, KeyError) as error:
            feedback = str(error)
    calls = [read(p) for p in out.glob("turn_*.json")]
    result = {"task": task, "folder": row["folder"], "seed": row["seed"], "version": row["version"],
              "findings": findings, "none_reason": msg.get("none_reason"), "calls_outside_budget": len(calls),
              "input_tokens": sum((c.get("input_tokens") or 0) for c in calls),
              "output_tokens": sum((c.get("output_tokens") or 0) for c in calls)}
    if efficiency and catalogue_version is not None:
        result["catalogue_version"] = catalogue_version
    if not efficiency:
        if not delivery:
            _, observed = execution_highlights(row, events=events)
            delivery = {"required": row["instruction"], "observed": {k: observed[k] for k in (
                "confirmed_writes_by_tool", "actual_submission", "execution_error", "last_feedback") if k in observed},
                "remaining": "Unspecified in this review; inspect the current findings and recorded effects."}
        result["delivery"] = delivery
    save(final, result)
    return result


@contextmanager
def review_queue(root, batch, phase, parent, provider, workers=REVIEW_WORKERS, *, previous_stage=None,
                 prior_repairs=None, prior_reviews=None):
    from optimizer_campaign import source_index

    efficiency = phase_kind(phase) == "efficiency"
    directory = root / "versions" / parent
    library = read(directory / "catalog.json")
    catalogue = {"programs": library["programs"], "skills": library["skills"], "symbols": source_index(directory)}
    if not efficiency:
        names = Counter(f["operation"] for r in (prior_reviews or {}).values()
                        for f in r["findings"] if isinstance(f.get("operation"), str))
        catalogue["previous_operations"] = [name for name, _ in names.most_common(32)]
    earlier = {}
    if phase.startswith("repair_"):
        number = phase.removeprefix("repair_")
        if previous_stage is None and number.isdigit() and int(number) > 1:
            previous_stage = f"repair_{int(number) - 1}"
    if previous_stage is not None and phase_kind(previous_stage) == phase_kind(phase):
        previous = root / "rounds" / batch / previous_stage / "reviewed.json"
        if previous.is_file():
            earlier = read(previous)
    def review(row):
        context = provider.conversation(review=True) if isinstance(provider, AccountSol) else nullcontext(provider)
        with context as reviewer:
            return review_one(root, batch, phase, row, reviewer, catalogue,
                              earlier.get(row["task_id"]), previous_stage=previous_stage,
                              catalogue_version=parent, prior_repairs=(prior_repairs or {}).get(row["task_id"], ()))

    with ThreadPoolExecutor(workers) as pool:
        jobs = {}

        def enqueue(task, row):
            if row["success"] == efficiency and task not in jobs:
                jobs[task] = pool.submit(review, row)

        def collect(current):
            return {task: jobs[task].result() for task, row in current.items() if row["success"] == efficiency}

        try:
            yield enqueue, collect
        except BaseException:
            for job in jobs.values():
                job.cancel()
            raise


def review_all(root, batch, phase, parent, current, provider, workers=REVIEW_WORKERS, *, previous_stage=None,
               prior_repairs=None, prior_reviews=None):
    with review_queue(root, batch, phase, parent, provider, workers, previous_stage=previous_stage,
                      prior_repairs=prior_repairs, prior_reviews=prior_reviews) as (enqueue, collect):
        for task in sorted(current, key=lambda t: -current[t].get("total_tokens", 0)):
            enqueue(task, current[task])
        return collect(current)
