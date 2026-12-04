"""Measure equivalent successful intervals and confirm execution of a shared implementation."""

import ast
import json
from collections import Counter

from optimizer_impact import impact_case, replay_cases
from optimizer_retention import equal
from optimizer_review import anchors, measured_span, tokens, trace_events
from optimizer_sol import FILES, resource_text
from optimizer_tools import compact_value, read


def span_breakdown(events, span):
    if not span["matched"]:
        return {}
    paid = [(line, event) for line, event in events
            if span["start"] < line <= span["end"] and event["event"] == "model"]
    charges = {key: sum(event["response"].get(key, 0) for _, event in paid)
               for key in ("input_tokens", "output_tokens")}
    charges["readout_tokens"] = sum(event["response"].get("readout_tokens", 0)
                                    for _, event in paid if event["operation"] == "decide")
    charges["outside_span"] = sum(tokens(event) for _, event in events) - span["tokens"]
    charges["calls"] = [{"line": line, "operation": event["operation"],
                         "purpose": event["request"].get("purpose"), "tokens": tokens(event)}
                        for line, event in paid[:16]]
    return charges


def relocated_calls(original, revised, parent, candidate):
    def split(events, span):
        inside, outside = Counter(), {}
        for line, event in events:
            if event["event"] != "model" or not tokens(event):
                continue
            request = json.dumps([event["operation"], event["request"]], sort_keys=True)
            if span["start"] < line <= span["end"]:
                inside[request] += 1
            else:
                outside.setdefault(request, []).append({"line": line, "tokens": tokens(event)})
        return inside, outside

    parent_inside, parent_outside = split(original, parent)
    draft_inside, draft_outside = split(revised, candidate)
    moved = []
    for request, count in (parent_inside - draft_inside).items():
        old_count = len(parent_outside.get(request, ()))
        moved.extend(draft_outside.get(request, ())[old_count:old_count + count])
    return moved


def measure_finding(finding, original, revised, defaults, success, target_feedback=None):
    points = anchors(original, defaults)
    left, right = points[finding["after"]], points[finding["through"]]
    parent, candidate = (measured_span(events, left, right, defaults) for events in (original, revised))
    merge = finding.get("kind") == "consolidation"
    result = {"parent": parent, "candidate": candidate}
    result["cost"] = {"parent": span_breakdown(original, parent), "candidate": span_breakdown(revised, candidate)}
    if not success:
        status, action = "official_outcome_failed", "restore_required_behavior"
    elif not (parent["matched"] and candidate["matched"]):
        status, action = "endpoints_unmatched", "compare_observed_effects_before_measuring"
    elif merge or candidate["tokens"] < parent["tokens"]:
        moved = [] if merge else relocated_calls(original, revised, parent, candidate)
        if moved:
            result["relocated_paid_calls"] = moved
            result["candidate_tokens_with_relocated_calls"] = candidate["tokens"] + sum(call["tokens"] for call in moved)
        if not moved or result["candidate_tokens_with_relocated_calls"] < parent["tokens"]:
            result["verdict"] = "preserved" if merge else "saved"
            return result
        status, action = "cost_relocated", "remove_paid_calls_across_the_complete_operation"
    else:
        status, action = "matched_without_saving", "remove_remaining_paid_calls"
    result.update(verdict="consolidation_unverified" if merge else "no_verified_saving", status=status, next_action=action)
    if target_feedback and target_feedback.get("first_changed_operation"):
        result["first_changed_operation"] = target_feedback["first_changed_operation"]
    if not candidate["matched"]:
        seen = anchors(revised, defaults)
        result["endpoint_evidence"] = [
            {"side": label, "parent_line": finding[field], "expected": compact_value(point, 620),
             "candidate_line": candidate[label],
             "nearby_candidates": [{"line": line, "observed": compact_value(value, 400)}
                                   for line, value in seen.items() if value[:2] == point[:2]][:5]}
            for label, field, point in (("start", "after", left), ("end", "through", right))
        ]
    return result


def named_function(source, name):
    matches = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) > 1:
        raise ValueError(f"Function {name} is ambiguous in the declared resource")
    return matches[0] if matches else None


def direct_delegation(node, target):
    body = node.body
    if ast.get_docstring(node):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return False
    result = body[0].value
    if isinstance(result, ast.ListComp) and len(result.generators) == 1:
        generator = result.generators[0]
        if (not isinstance(generator.target, ast.Name) or generator.ifs or generator.is_async
                or not isinstance(result.elt, ast.Dict)
                or any(not isinstance(item, (ast.Name, ast.Constant)) for item in result.elt.keys)
                or any(not isinstance(item, ast.Name) or item.id != generator.target.id
                       for item in result.elt.values)):
            return False
        # An adapter can wrap each shared value with the legacy field names.
        result = generator.iter
    if not isinstance(result, ast.Call):
        return False
    callee = result.func
    return (isinstance(callee, ast.Name) and callee.id == target or
            isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name) and callee.attr == target)


def skill_merge(directories, targets, rows, spec, *, min_scenarios=None):
    retired, shared = spec["retired"], spec["shared"]
    before, after = [read(directory / "catalog.json")["skills"].get("rules", {}) for directory in directories]
    if not (retired in before and (min_scenarios or shared in before) and shared in after and retired not in after):
        return {"status": "specialized_rule_remains", "next_action": "replace_specialized_rule_with_shared_rule",
                "source": spec}
    observed = {}
    for task, previous in targets.items():
        observed[task] = {
            side: [line for line, event in trace_events(row)
                   if event["event"] == "jev_choice" and event.get("skill_rule") == rule]
            for side, row, rule in (("parent", previous, retired), ("candidate", rows[task], shared))
        }
    if min_scenarios:
        return shared_scenarios(rows, observed, min_scenarios, spec, lambda entry: bool(entry["candidate"]))
    missing = [task for task, recorded in observed.items() if not all(recorded.values())]
    return {"status": "dispatch_unproven" if missing else "verified", "source": spec,
            "observed": observed, "unproven_tasks": missing,
            **({"next_action": "verify_shared_rule_was_actually_used"} if missing else {})}


def program_outputs(row, names):
    events = trace_events(row)
    outputs = {event["ref"]: event["value"] for _, event in events
               if event["event"] == "native_observation" and event.get("complete") is True}
    return [outputs[event["output"]] for _, event in events
            if event["event"] == "program_run" and event["program"] in names and event.get("output") in outputs]


def shared_scenarios(rows, observed, minimum, spec, used):
    tasks = [task for task, evidence in observed.items() if rows[task]["success"] and used(evidence)]
    scenarios = sorted({task.rsplit("_", 1)[0] for task in tasks})
    return {"status": "verified" if len(scenarios) >= minimum else "insufficient_shared_scenarios",
            "source": spec, "observed": observed, "shared_tasks": tasks, "shared_scenarios": scenarios,
            "required_scenarios": minimum,
            **({"next_action": "demonstrate_the_shared_path_on_other_successful_scenarios"}
               if len(scenarios) < minimum else {})}


def consolidation_evidence(root, archive, parent, version, targets, rows, spec, *, min_scenarios=None):
    """Verify a declared function absorption against the edited code and actual recorded inputs."""
    required = {"resource", "retired", "shared"}
    if not isinstance(spec, dict) or not required <= set(spec) <= required | {"shared_resource"}:
        return {"status": "missing_declaration", "next_action": "name_retired_and_shared_function"}
    resource, retired, shared = (spec[key] for key in ("resource", "retired", "shared"))
    receiver = spec.get("shared_resource", resource)
    if (not all(isinstance(v, str) for v in (resource, receiver, retired, shared))
            or resource not in (*FILES, "catalog.skills") or receiver not in (*FILES, "catalog.skills")
            or (resource == "catalog.skills") != (receiver == "catalog.skills")
            or (retired, resource) == (shared, receiver)):
        return {"status": "invalid_declaration", "next_action": "name_distinct_functions_in_changed_resource"}
    directories = [root / "versions" / name for name in (parent, version)]
    if resource == "catalog.skills":
        return skill_merge(directories, targets, rows, spec, min_scenarios=min_scenarios)
    try:
        locations = ((resource, retired), (receiver, shared))
        symbols = [[named_function(resource_text(directory, file), name) for file, name in locations] for directory in directories]
    except ValueError as error:
        return {"status": "invalid_declaration", "detail": str(error), "next_action": "locate_functions"}
    old, new = symbols
    if not old[0] or (not min_scenarios and not old[1]) or not new[1]:
        return {"status": "unlocated_implementation", "next_action": "locate_original_and_shared_implementation"}
    if direct_delegation(old[0], shared) or (new[0] is not None and not direct_delegation(new[0], shared)):
        return {"status": "specialized_logic_remains", "next_action": "absorb_specialized_logic_into_shared_function",
                "source": spec, "parent_line": old[0].lineno, "candidate_line": new[0].lineno if new[0] else None}
    functions = read(archive / "offline/public_functions.json")
    observed = {task: {} for task in targets}
    for side, directory, nodes, cases in zip(("parent", "candidate"), directories, symbols, (targets, rows)):
        files = {}
        for node, file, label in zip(nodes, (resource, receiver), ("retired", "shared")):
            if node:
                line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                files.setdefault(file, {})[line] = label
        replayed = replay_cases(directory, archive, root / "public_returns.json",
                                {task: cases[task] for task in targets},
                                lambda stream, _, row: impact_case(stream, row, functions), watch={"files": files})
        for task, evidence in replayed.items():
            observed[task][side] = evidence
    if min_scenarios:
        return shared_scenarios(rows, observed, min_scenarios, spec, lambda entry:
                                bool(entry["candidate"].get("observed_function_calls", {}).get("shared")))
    candidate_signal = "shared_from_retired" if new[0] else "shared"
    missing = [task for task, result in observed.items()
               if not result["parent"].get("observed_function_calls", {}).get("retired")
               or not result["candidate"].get("observed_function_calls", {}).get(candidate_signal)]
    changed = []
    if resource == "programs.py" and new[0] is not None:
        for task, previous in targets.items():
            parent_outputs = program_outputs(previous, {retired})
            if parent_outputs:
                candidate_outputs = program_outputs(rows[task], {retired})
                observed[task]["compared_outputs"] = [len(parent_outputs), len(candidate_outputs)]
                if not equal(parent_outputs, candidate_outputs):
                    changed.append(task)
    if changed:
        return {"status": "outputs_changed", "source": spec, "observed": observed, "changed_tasks": changed,
                "next_action": "preserve_ordered_public_outputs_of_replaced_program"}
    return {"status": "dispatch_unproven" if missing else "verified",
            "source": spec, "observed": observed, "unproven_tasks": missing,
            **({"next_action": "locate_real_inputs_and_replay_shared_dispatch"} if missing else {})}
