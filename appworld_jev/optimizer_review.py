"""Per-trajectory Sol review and local cost measurement from observed AppWorld events."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from optimizer_local_checks import CHECK_INSTRUCTIONS
from optimizer_sol import ResponsesSol, budgeted_turn, phase_kind, save
from optimizer_tools import compact_value, official_check_summary, public_event, read, training_trace


class AccountSol:
    parameters = ResponsesSol.parameters

    def __init__(self, root):
        self.root = root
        os.environ.setdefault("JEV_SOL_PROVIDER", "openai_http")

    def generate(self, request):
        from jev_harness.sol_account import SolAccount

        data = json.loads(request["input"])
        folder = self.root / "account" / data["batch"] / data["phase"]
        if data.get("review_task"):
            folder = folder / "reviews" / data["review_task"]
        folder = folder / f"turn_{data['turn']:02d}"
        session = SolAccount(folder, folder)
        try:
            thread = session.start(folder, request["instructions"])
            answer = session.turn(thread, request["input"], folder)
            usage = read(folder / "usage.json")
            return answer, usage.get("inputTokens"), usage.get("outputTokens")
        finally:
            session.close()


def trace_events(row):
    return list(training_trace(Path(row["folder"]).parent, row["task_id"]))


def tokens(event):
    if event["event"] != "model":
        return 0
    result = event["response"]
    return result.get("input_tokens", 0) + result.get("output_tokens", 0) + (
        result.get("readout_tokens", 0) if event["operation"] == "decide" else 0)


def trajectory(events):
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
errors earlier or later belong to their own findings, even when they keep the whole task incorrect."""

EFFICIENCY_REVIEW = """Inspect this successful AppWorld trajectory, including the public steps, costs and
online components. Request details with {"action":"inspect","reads":[{"start":12,"lines":6,"offset":0}]}.
Return {"action":"review","findings":[{"kind":"saving","start":12,"end":17,"after":10,"through":18,
"cause":"observed opportunity","expected":"observable behavior to preserve","reuse":"existing component and binding"}]}.
Mark paid inference that can be eliminated as "saving". Mark specialized programs, state rules, menus, skills
or executor branches that can share an existing implementation as "consolidation". For each consolidation,
name the branch, the common operation, and which fixed fields, objects or task-specific conditions could be
bound from public inputs. Name a likely existing receiver when the trace and catalogue support one. The optimizer
will group these opportunities across successful tasks. Cite the applicable trace even if it used no paid inference.
For a saving, cite an actual paid model call inside start..end and
after..through. For both, choose ordered after and through lines from cost_anchors that enclose the affected span
and should still exist after the change. Zero denotes task start. Use start and end of the task if the intervening
public reads can legitimately change. Return empty findings with none_reason if neither improvement is supported.
A review action proposes no edits."""


def review_one(root, batch, phase, row, provider, catalogue, previous=None, *, previous_stage="repair_1"):
    from optimizer_campaign import excerpt

    task = row["task_id"]
    out = root / "rounds" / batch / phase / "reviews" / task
    final = out / "review.json"
    if final.is_file():
        return read(final)
    if phase.startswith("repair_") and previous and not any(out.glob("turn_*.json")) and (
            previous["task"] == task and all(previous[k] == row[k] for k in ("folder", "seed", "version"))):
        # A refresh retains the original row only after its complete path replayed identically.
        result = {**previous, "reused_from_stage": previous_stage,
                  "calls_outside_budget": 0, "input_tokens": 0, "output_tokens": 0}
        save(final, result)
        return result
    events = trace_events(row)
    timeline = trajectory(events)
    efficiency = phase_kind(phase) == "efficiency"
    anchor_map = anchors(events) if efficiency else {}
    context = {"batch": batch, "phase": phase, "review_task": task, "instruction": row["instruction"],
               "official_pass": row["success"], "official_checks": official_check_summary(row),
               "total_online_tokens": row["total_tokens"], "timeline": timeline}
    if anchor_map:
        context.update(cost_anchors={k: value[:2] for k, value in anchor_map.items()},
                       online_components=catalogue)
    opened, feedback = [], ""
    turn = 0
    instructions = EFFICIENCY_REVIEW if efficiency else REVIEW + "\n\n" + CHECK_INSTRUCTIONS
    while True:
        turn += 1
        payload = {**context, "turn": turn, "opened_windows": opened[-4:], "feedback": feedback}
        msg = budgeted_turn(provider, out, turn, {"turns": turn}, instructions, payload)
        try:
            if msg.get("action") == "inspect":
                for window in msg["reads"]:
                    request = {k: window[k] for k in ("start", "lines", "offset") if k in window}
                    opened.append(excerpt({**request, "task": task}, root, {"current": {task: row}}))
                feedback = ""
                continue
            findings = msg["findings"]
            if msg.get("action") != "review" or not isinstance(findings, list):
                raise ValueError("Return a review with a findings list")
            if not findings and (not efficiency or not msg.get("none_reason")):
                raise ValueError("Explain the observed failure, or explain why this success has no supported improvement")
            for n, f in enumerate(findings, 1):
                if not (type(f["start"]) is int and type(f["end"]) is int and
                        1 <= f["start"] <= f["end"] <= len(events) and f["cause"] and f["expected"]):
                    raise ValueError("Give real trace lines, a cause, and the positive expected effect")
                f["id"] = f"{task}/{n}"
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
                    if kind == "saving" and not any(tokens(e) and after < i <= through and
                                                     f["start"] <= i <= f["end"] for i, e in events):
                        raise ValueError("Include the targeted paid inference line in both the finding and cost interval")
            break
        except (ValueError, TypeError, KeyError) as error:
            feedback = str(error)
    calls = [read(p) for p in out.glob("turn_*.json")]
    result = {"task": task, "folder": row["folder"], "seed": row["seed"], "version": row["version"],
              "findings": findings, "none_reason": msg.get("none_reason"), "calls_outside_budget": len(calls),
              "input_tokens": sum((c.get("input_tokens") or 0) for c in calls),
              "output_tokens": sum((c.get("output_tokens") or 0) for c in calls)}
    save(final, result)
    return result


def review_all(root, batch, phase, parent, current, provider, workers=6, *, previous_stage=None):
    from optimizer_campaign import source_index

    efficiency = phase_kind(phase) == "efficiency"
    rows = [r for r in current.values() if r["success"] == efficiency]
    directory = root / "versions" / parent
    library = read(directory / "catalog.json")
    catalogue = {"programs": library["programs"], "symbols": source_index(directory)}
    if efficiency:
        catalogue["skills"] = library["skills"]
    earlier = {}
    if phase.startswith("repair_"):
        number = phase.removeprefix("repair_")
        if previous_stage is None and number.isdigit() and int(number) > 1:
            previous_stage = f"repair_{int(number) - 1}"
        if previous_stage is not None:
            previous = root / "rounds" / batch / previous_stage / "reviewed.json"
            if previous.is_file():
                earlier = read(previous)
    ordered = sorted(rows, key=lambda row: row.get("total_tokens", 0), reverse=True)
    with ThreadPoolExecutor(workers) as pool:
        results = {r["task"]: r for r in pool.map(
            lambda row: review_one(root, batch, phase, row, provider, catalogue,
                                   earlier.get(row["task_id"]), previous_stage=previous_stage), ordered)}
    return {row["task_id"]: results[row["task_id"]] for row in rows}
