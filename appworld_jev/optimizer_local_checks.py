"""Check a repair at cited public calls and receipts, independent of whole-task success."""

from optimizer_evidence import (CONTROL_EVENTS, STEP_FIELDS, ExecutionEvidence, field_at,
                                public_operations as index_operations, public_step)
from optimizer_receipt_checks import check_coverage, validate_coverage
from optimizer_retention import equal
from optimizer_tools import compact_value


CHECK_INSTRUCTIONS = """When public inputs and outputs let you recompute the required behavior, provide its "checks" list.
Use the semantic judge when the necessary relation cannot be expressed with public checks.
Each check names a public tool and a condition, e.g.
{"tool":"supervisor__complete_task","args":{"answer":null,"status":"success"}} or
{"tool":"venmo__show_received_payment_requests","args":{"status":"pending"},"omit":["query"],
 "complete":true,"fields":["payment_request_id","sender.email"]}.
"args" compares supplied arguments with official defaults filled in. "omit" requires absent keys in actual calls.
"complete" requires a complete receipt for the same operation. "fields" requires a value in each record
of that receipt. Dotted field paths are supported. Checks apply to the first operation of that tool unless
"occurrence" is supplied. For several jointly necessary receipts list all checks. At least one check must
fail at the cited parent operation. Describe only the chosen defect. Leave independent writes, reads and
other failures to their own findings. If semantics or an alternative route require interpretation, omit checks.

When the entire finding is which tool and arguments must be dispatched FIRST, even if the official API
returns an error, set "dispatch":"first" on a tool check. For example, {"tool":"app__list_items",
"args":{"folder":"incoming"},"dispatch":"first"}. This examines the first actual non-session call.
It proves neither a successful operation nor any returned data or writes. Use the ordinary receipt,
coverage or effect conditions whenever those are part of the selected requirement.

For a projection, collection scope, or join, compare complete public receipts by key. Example:
{"coverage":{"expected":[{"source":"file_system__show_directory","keys":[""]}],
 "actual":[{"source":"file_system__show_file","keys":["path"],"fields":["created_at"],"occurrence":"all"}],
 "relation":"covers","parent_at":36}}.
Use public fields and named receipt producers. A proposed program output can be absent from the parent;
e.g. compare a scalar listing with keys [""] against a proposed projection receipt with keys ["value"].
Each side unions its selectors. An optional "intersect" list restricts the expected side to its keys.
An empty key path uses the scalar row. Multiple keys preserve tuples such as ["playlist_id","song_ids"],
expanding at most one list field in each row. If a finding requires linking each member to its parent, check
those pairs and any required metadata values. Fetching every member individually proves read coverage only.
For an invariant that must hold before a particular executed API, use "before_tool":{"tool":"app__api",
"args":{},"occurrence":1}. Use parent_at for the original failing site. The draft check observes only
receipts already available before that API. An unreached boundary cannot establish the invariant.
Use "where" for exact scalar filters or bounds such as {"date":{"ge":"2026-01-01","lt":"2026-02-01"}},
and "fields" for required populated metadata. Use equal for the same key set, unique_equal when the
projected result must also contain each key once, covers for required coverage, nonempty_subset for
a nonempty selection and ordered_equal for an exact sequence.
An expected selector can specify "order":{"field":"score","descending":true},"limit":5.
For ordered_equal project the relevant identity and value keys directly from the recorded actual rows.
Completeness applies to the selected query scope. Use a separate API check when a particular scope or
first attempted call is essential.
Receipt occurrence defaults to the first. Use an ordinal or all when appropriate. Use a consumed receipt
when actual use matters, e.g. {"keys":["id"],"used_by":{"args":{"op":"sum","field":"amount"}}}.
Specify only identifying arguments that should hold on both paths, regardless of unrelated earlier calculations.
Optional used_by keys are program, occurrence and input (ref by default, or other). Specify occurrence only
when a particular attempt matters. An ambiguous selector is left to the semantic judge. A bare program name still selects
its first use. Source is optional with used_by. If the selected operation can take a legitimate
alternative form outside this check, leave it to the semantic judge using the observed execution evidence.
Set parent_at to the cited consuming operation or failure when possible. The parent check uses evidence
available then, including when a later retry reached the result. A cited failed binding or program-result
choice can demonstrate the absence of the expected result when the source receipts were already available.
A recorded rejection of the relevant generated binding or calculation can also establish that absence.
Prefer the observed producer and occurrence over a speculative program name.
For a local decision or handoff, a transition check can compare executed control steps after the same
recorded prefix. Example: {"transition":{"parent_at":42,
 "before":{"event":"decide","option_count":1,"failed":true},
 "after":[{"event":"jev_choice","stage":"program_result","selected":"gap","option_count":1},
          {"event":"handoff"}],"next":{"event":"generate"}}}. Use the recorded failing line for parent_at.
An optional "next" checks only which model or tool request the draft reached. Match public scalar fields
such as stage, option_count, selected, tool or goal. The draft steps must establish the entire local
expectation. A recorded native_generated_binding establishes binding registration. Tool results and
writes require their own receipts. A pending request shows only what would be requested next.
Select conditions before reviewing a draft.
Only use checks when together they establish the entire selected local expectation."""


def validate_transition(spec):
    def valid_step(step, events):
        return (isinstance(step, dict) and set(step) <= STEP_FIELDS and isinstance(step.get("event"), str)
                and step["event"] in events and all(value is None or type(value) in (str, int, bool)
                                                    for value in step.values()))

    fields = {"parent_at", "before", "after"}
    if (not isinstance(spec, dict) or not fields <= set(spec) <= fields | {"next"}
            or type(spec["parent_at"]) is not int or spec["parent_at"] < 1
            or not valid_step(spec["before"], CONTROL_EVENTS | {"decide", "native_feedback"})
            or len(spec["before"]) < 2
            or not isinstance(spec["after"], list) or not 1 <= len(spec["after"]) <= 5
            or not all(valid_step(step, CONTROL_EVENTS) for step in spec["after"])
            or ("next" in spec and not valid_step(spec["next"], {"decide", "generate", "call", "execute"}))):
        raise ValueError("Use transition parent_at, before, observed control steps and an optional next request")
    return spec


def check_transition(spec, finding, evidence, replay):
    def matches(step, expected):
        return all(k in step and equal(step[k], value) for k, value in expected.items())

    line = spec["parent_at"]
    report = {"kind": "transition", "operation_line": line, "passed": None}
    if finding is not None:
        event = evidence.events.get(line)
        if not event or not finding["start"] <= line <= finding["end"] or event.get("node") == "session":
            return {**report, "reason": "parent_at is outside the public finding"}
        actual = (public_step(event["operation"], event["request"], event["response"])
                  if event["event"] == "model" else public_step(event["event"], event))
        if not matches(actual, spec["before"]):
            return {**report, "reason": "the cited parent event does not match the failing transition", "observed": actual}
        return {**report, "passed": False, "observed": actual}
    if not replay or replay["parent_line"] != line or not matches(replay["parent"], spec["before"]):
        return {**report, "reason": "the draft did not reach this checkpoint on the same recorded prefix"}
    steps = replay["candidate_steps"]
    expected = spec["after"]
    if (len(steps) >= len(expected) and all(matches(step, want) for step, want in zip(steps, expected))
            and ("next" not in spec or matches(replay.get("next_checkpoint", {}), spec["next"]))):
        return {**report, "passed": True, "observed": steps[:len(expected)]}
    return {**report, "reason": "the replay did not establish the declared control steps", "observed": steps}


def normalize_checks(specs, *, program_names=()):
    if not isinstance(specs, list) or not specs:
        raise ValueError("Supply a nonempty list of public checks")
    normalized = []
    for spec in specs:
        if isinstance(spec, dict) and set(spec) == {"coverage"}:
            normalized.append({"coverage": validate_coverage(spec["coverage"], program_names=program_names)})
            continue
        if isinstance(spec, dict) and set(spec) == {"transition"}:
            normalized.append({"transition": validate_transition(spec["transition"])})
            continue
        if not isinstance(spec, dict) or set(spec) - {"tool", "args", "omit", "complete", "fields", "occurrence", "dispatch"}:
            raise ValueError("Use tool, args, omit, complete, fields, occurrence or a first-dispatch check")
        name = spec.get("tool")
        if not isinstance(name, str) or "__" not in name or not all(name.split("__", 1)):
            raise ValueError("Name a public app__api")
        args, omit, fields = spec.get("args", {}), spec.get("omit", []), spec.get("fields", [])
        if not isinstance(args, dict) or not all(isinstance(k, str) and k for k in args):
            raise ValueError("args must map public argument names to expected values")
        if any(not isinstance(names, list) or not all(isinstance(s, str) and s for s in names)
               for names in (omit, fields)) or set(omit) & args.keys():
            raise ValueError("Use lists of field names and check each argument only once")
        if "dispatch" in spec:
            if spec["dispatch"] != "first" or set(spec) - {"dispatch", "tool", "args", "omit"}:
                raise ValueError('Use "dispatch":"first" with tool and optionally args or omit')
            normalized.append(spec)
            continue
        if ("complete" in spec and spec["complete"] is not True) or not (args or omit or fields or spec.get("complete")):
            raise ValueError("Check arguments, receipt completeness or fields")
        number = spec.get("occurrence", 1)
        if type(number) is not int or number < 1:
            raise ValueError("occurrence must be a positive integer")
        normalized.append(spec)
    return normalized


def public_operations(events):
    """Associate the actual calls and complete receipt with their native operation."""
    events = tuple(events)
    # Batch responses can hide an earlier attempt of the same tool.
    return {} if any(e["event"] == "tool_batch" for _, e in events) else index_operations(events)


def nonempty_field(row, name):
    return field_at(row, name) not in (None, "", [], {})


def check_first_dispatch(spec, evidence, defaults):
    report = {"kind": "first_dispatch", "tool": spec["tool"], "passed": None}
    for line, event in evidence.events.items():
        if event["event"] == "tool_batch":
            return {**report, "reason": "opaque tool batch precedes the first visible call", "call_line": line}
        if event["event"] != "api" or event.get("node") == "session":
            continue
        response = event.get("response", {})
        value = response.get("value", response.get("output"))
        tool = event["app"] + "__" + event["api"]
        raw = event["arguments"]
        report.update(call_line=line, operation_line=evidence.site(line), observed_tool=tool,
                      arguments=compact_value(raw, 550), result=compact_value(value, 350),
                      api_calls=response.get("api_calls"))
        if (type(report["api_calls"]) is not int or report["api_calls"] != 1
                or not ({"value", "output"} & response.keys()) or value == "Task API budget exhausted"):
            return {**report, "reason": "the first call record does not establish dispatch to the official API"}
        arguments = {**defaults.get(tool, {}), **raw}
        wrong = [k for k, v in spec.get("args", {}).items() if k not in arguments or not equal(arguments[k], v)]
        unwanted = sorted(set(spec.get("omit", ())) & raw.keys())
        problems = ([{"line": line, "observed_tool": tool, "wrong_arguments": wrong, "unwanted_arguments": unwanted}]
                    if tool != spec["tool"] or wrong or unwanted else [])
        return {**report, "passed": not problems, "problems": problems}
    return {**report, "reason": "no actual non-session API call was observed"}


def evaluate_checks(specs, operations, defaults, official, *, events=(), finding=None, evidence=None, replay=None):
    evidence = evidence if evidence is not None else ExecutionEvidence(events)
    if operations is None:
        operations = {} if evidence.hidden_calls else evidence.tools
    outcomes = []
    for spec in specs:
        if "dispatch" in spec:
            outcomes.append(check_first_dispatch(spec, evidence, defaults))
            continue
        if "coverage" in spec:
            outcomes.append(check_coverage(spec["coverage"], events, finding, evidence=evidence))
            continue
        if "transition" in spec:
            outcomes.append(check_transition(spec["transition"], finding, evidence, replay))
            continue
        tool, occurrence = spec["tool"], spec.get("occurrence", 1)
        report = {"tool": tool, "occurrence": occurrence}
        attempts = operations.get(tool, [])
        if len(attempts) < occurrence:
            outcomes.append({**report, "passed": None, "reason": "operation was not observed"})
            continue
        attempt = attempts[occurrence - 1]
        report["operation_line"] = attempt["start"]
        problems = []
        for line, call in attempt["calls"]:
            raw = call["arguments"]
            arguments = {**defaults.get(tool, {}), **raw}
            wrong = [key for key, value in spec.get("args", {}).items()
                     if key not in arguments or not equal(arguments[key], value)]
            present = sorted(set(spec.get("omit", [])) & raw.keys())
            response = call["response"]
            value = response.get("value", response.get("output"))
            if wrong or present:
                problems.append({"line": line, "wrong_arguments": wrong, "unwanted_arguments": present,
                                 "observed": compact_value(raw, 360)})
            if response.get("api_budget_hit") or isinstance(value, str) and value.startswith("Execution failed."):
                problems.append({"line": line, "error": compact_value(value, 360)})
            if tool == "supervisor__complete_task" and (
                    not response.get("done") or arguments.get("status", "success") != "success"):
                problems.append({"line": line, "error": "supervisor did not successfully complete the task"})
        report["call_line"] = attempt["calls"][0][0]
        report["api_calls"] = len(attempt["calls"])
        if spec.get("complete") or spec.get("fields"):
            receipt = attempt["receipt"]
            if not receipt or receipt[1].get("complete") is not True:
                problems.append({"line": receipt[0] if receipt else report["call_line"],
                                 "error": "no complete receipt for this operation"})
            else:
                line, event = receipt
                report["receipt_line"] = line
                values = event.get("value")
                records = values if isinstance(values, list) else [values]
                report["records"] = len(records)
                missing = [field for field in spec.get("fields", [])
                           if any(not nonempty_field(record, field) for record in records)]
                if missing:
                    problems.append({"line": line, "missing_fields": missing})
        if tool == "supervisor__complete_task" and ("answer" in spec.get("args", {}) or "answer" in spec.get("omit", [])):
            if "answer_failures" not in official:
                outcomes.append({**report, "passed": None, "reason": "official answer check unavailable"})
                continue
            report["answer_failures"] = official["answer_failures"]
            if official["answer_failures"]:
                problems.append({"line": report["call_line"], "error": "official answer check still failed"})
        outcomes.append({**report, "passed": not problems, "problems": problems[:4]})
    return outcomes


def observed_failure(finding, checks):
    """A generic check is usable only if it witnesses the stated failure on the original trace."""
    return any(outcome["passed"] is False and (
        finding["start"] <= outcome["operation_line"] <= finding["end"] or
        any(finding["start"] <= problem["line"] <= finding["end"] for problem in outcome.get("problems", ())))
        for outcome in checks)
