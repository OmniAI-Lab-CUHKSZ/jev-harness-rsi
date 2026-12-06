"""Inspect training evidence, probe bindings and programs, and compare official outcomes."""

import argparse
import json
import os
import re
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory


SPLIT = Path(__file__).with_name("optimizer_split.json")
TRAINING_SPLIT_ENV = "APPWORLD_JEV_TRAINING_SPLIT"
ARCHIVE = Path(os.environ.get("APPWORLD_JEV_ARCHIVE", Path(__file__).resolve().parents[1]))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def training_ids():
    campaign_split = os.environ.get(TRAINING_SPLIT_ENV)
    split = read(Path(campaign_split) if campaign_split else SPLIT)
    scenarios = split["scenarios"]["train"]
    if not campaign_split:
        scenarios = scenarios + split["batch30_expansion"]["scenarios"]
    return {f"{s}_{i}" for s in scenarios for i in split["instances_per_scenario"]}


def result(run, task):
    for filename in ("result.json", "record.json"):
        path = run / task / filename
        if path.is_file():
            record = read(path)
            if record.get("task_id") != task:
                raise ValueError(f"Task mismatch in {path}")
            return record
    return None


def training_trace(run, task):
    if task not in training_ids():
        raise ValueError(f"{task} is outside the optimizer training set")
    folder = run / task
    path = folder / "trace.jsonl"
    if not path.exists():
        record = result(run, task) or {}
        # Archives reference the selected attempt relative to the original installation.
        match = re.search(r"(?:^|[/\\])(attempt_\d+)[/\\]trace\.jsonl$", record.get("trace_path", ""))
        if not match:
            raise ValueError(f"No recorded training attempt for {task} in {run}")
        path = folder / match[1] / "trace.jsonl"
    with path.open(encoding="utf-8-sig") as stream:
        for line, item in enumerate(stream, 1):
            event = json.loads(item)
            if line == 1 and (event.get("event") != "task" or event.get("task_id") != task):
                raise ValueError(f"Unexpected task at the start of {path}")
            yield line, event


def public_event(event):
    tag = event["event"]
    if tag == "task":
        return {k: event[k] for k in ("event", "task_id", "datetime", "instruction", "seed") if k in event}
    if tag == "summary":
        return {k: event[k] for k in ("event", "success", "error", "open_calls", "api_calls", "input_tokens",
                                      "output_tokens", "model_calls", "open_output_tokens", "decision_output_tokens") if k in event}
    if tag == "api" and event.get("node") != "session":
        # Official traces already record public tool I/O. An expanded window must expose
        # the same call as the compact review timeline, including unshortened return values.
        response = event.get("response", {})
        return {"event": tag, "tool": event["app"] + "__" + event["api"],
                "arguments": event["arguments"], "result": response.get("value", response.get("output")),
                **{k: response[k] for k in ("api_calls", "api_total", "api_budget_hit", "done", "error") if k in response}}
    if tag == "model":
        request, response = event["request"], event["response"]
        view = {"event": tag, "operation": event["operation"],
                "usage": {k: response[k] for k in ("input_tokens", "output_tokens", "readout_tokens") if k in response}}
        if event["operation"] == "generate":
            view["output"] = response.get("text")
            if "messages" in request:
                view["messages"] = request["messages"]
        else:
            view.update(question=request.get("question"), options=request.get("options"), index=response.get("index"),
                        skill=request.get("skill"), state=request.get("state"))
        return view
    if tag in {"native_protocol", "work_state", "semantic_menu", "jev_choice", "decision", "handoff", "program_run",
               "program_bound", "native_generated_binding", "native_feedback", "native_discovery",
               "native_operation", "native_observation", "native_effect", "execution_error"}:
        return event
    return None


def compact_value(value, limit=240):
    rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return value if len(rendered) <= limit else rendered[:limit - 1] + "…"


def evidence_page(request, content, *, more_lines=None, size=10000, **metadata):
    """Return an exact slice and the next executable request for each remaining dimension."""
    offset = max(0, int(request.get("offset", 0)))
    end = min(offset + size, len(content))
    page = {"request": request, "chars": len(content), "excerpt": content[offset:end], **metadata}
    if end < len(content):
        page["next_read"] = {**request, "offset": end}
    if more_lines is not None:
        page["next_window"] = {**request, "start": more_lines, "offset": 0}
    return page


def action_event(event):
    """Expose the operational timeline without the repeated model context."""
    tag = event["event"]
    if tag in {"model", "semantic_menu", "work_state"}:
        return None
    row = public_event(event)
    if tag == "jev_choice":
        return {k: row[k] for k in ("event", "stage", "selected", "label", "skill_rule") if k in row}
    if tag == "native_observation":
        return {**row, "value": compact_value(row.get("value"), 900)}
    if tag == "native_operation":
        return {**row, "arguments": compact_value(row.get("arguments"), 650)}
    return row


def official_check_summary(row):
    """Report types of failed checks without exposing evaluator expressions or expected values."""
    score = Path(row["folder"]) / "result.json"
    if not score.is_file():
        return {}
    record = read(score)
    failures = record.get("failures", [])
    answer = sum(f.get("requirement", "").strip().rstrip(".").casefold() == "assert answers match" for f in failures)
    other = len(failures) - answer
    if record["success"]:
        outcome = "passed"
    elif answer and other:
        outcome = "answer_and_other_checks_failed"
    elif answer:
        outcome = "answer_check_only_failed"
    elif other:
        outcome = "other_checks_failed"
    else:
        outcome = "no_failed_checks_reported"
    return {"outcome": outcome, "answer_failures": answer, "other_failures": other}


def successful_public_response(response):
    value = response.get("value", response.get("output"))
    return (("value" in response or "output" in response) and response.get("api_calls") != 0
            and not response.get("error") and not response.get("api_budget_hit")
            and value != "Task API budget exhausted" and not (isinstance(value, str) and value.startswith("Execution failed.")))


def execution_highlights(row, *, events=None):
    """Summarize public execution events without copying model prompts or evaluator details."""
    if events is None:
        folder = Path(row["folder"])
        if not (folder / "trace.jsonl").is_file():
            return None, {}
        events = training_trace(folder.parent, row["task_id"])

    operations, findings = [], {}
    operation = None
    confirmed_writes = 0
    writes = []
    write_counts = {}
    successful_call = None
    feedback_lines = {}
    for line, event in events:
        tag = event["event"]
        if tag == "native_operation":
            successful_call = None
            args = event.get("arguments") or []
            operation = {"line": line, "tool": event["tool"], "count": event.get("count", len(args)),
                         "arguments_sample": compact_value(args[:2]),
                         "source_refs": list(event.get("sources") or {})[:4]}
            signature = (event["tool"], json.dumps(args, sort_keys=True))
            operations.append((signature, operation))
            confirmed_writes = 0
            if event["tool"] == "supervisor__complete_task":
                findings["submission"] = operation
        elif tag == "native_observation" and operation and event["source"] == operation["tool"]:
            operation["receipt"] = {"line": line, **{k: event[k] for k in ("ref", "count", "complete") if k in event}}
        elif tag == "native_effect" and operation and event["tool"] == operation["tool"]:
            if event["tool"] != "supervisor__complete_task":
                confirmed_writes += 1
                if event["tool"] == successful_call:
                    counts = write_counts.setdefault(event["tool"], {"effects": 0, "first_line": line})
                    counts["effects"] += 1
                    counts["last_line"] = line
                    successful_call = None
                operation["confirmed_writes"] = confirmed_writes
                if confirmed_writes == 1:
                    writes.append(operation)
        elif tag == "api" and event.get("node") != "session":
            response = event["response"]
            value = response.get("value", response.get("output"))
            tool = f"{event['app']}__{event['api']}"
            successful_call = tool if successful_public_response(response) else None
            if successful_call == "supervisor__complete_task":
                findings["actual_submission"] = {"line": line, "arguments": compact_value(event.get("arguments", {}))}
            if "first_api_error" not in findings and isinstance(value, str) and value.startswith("Execution failed."):
                error = {"line": line, "tool": tool, "arguments": compact_value(event.get("arguments", {})),
                         "message": compact_value(value)}
                if operation and operation["tool"] == tool:
                    error.update(operation_line=operation["line"], planned_calls=operation["count"],
                                 confirmed_writes_before_error=confirmed_writes)
                findings["first_api_error"] = error
        elif tag == "native_feedback":
            feedback = {"line": line, "reason": compact_value(event["reason"])}
            findings.setdefault("first_feedback", feedback)
            findings["last_feedback"] = feedback
            if isinstance(event["reason"], str):
                feedback_lines.setdefault(event["reason"], []).append(line)
        elif tag == "jev_choice":
            findings["last_choice"] = {"line": line, "stage": event.get("stage"),
                                       "label": compact_value(event.get("label", event.get("selected", "")))}
        elif tag == "execution_error":
            findings["execution_error"] = {"line": line, "message": compact_value(event["error"])}
    if operation:
        findings["last_operation"] = operation
    if feedback_lines:
        message, lines = max(feedback_lines.items(), key=lambda item: len(item[1]))
        if len(lines) > 1:
            findings["repeated_feedback"] = {"count": len(lines), "first": lines[0], "last": lines[-1],
                                             "reason": compact_value(message)}
    if writes:
        findings["writes"] = writes[-2:]
        findings["write_operations"] = len(writes)
    if write_counts:
        findings["confirmed_writes_by_tool"] = write_counts
    if not writes and operations and operations[-1][1]["tool"] == "supervisor__complete_task" and len(operations) > 1:
        findings["last_data_operation"] = operations[-2][1]
    return operations, findings


def target_execution_feedback(parents, drafts):
    """Pair official outcomes and the earliest differing tool operation in each training run."""
    fields = ("success", "status", "total_tokens", "jev_choices", "open_calls", "api_calls")
    results = {}
    for task, parent in parents.items():
        result, traces = {}, []
        for side, row in (("parent", parent), ("draft", drafts[task])):
            operations, findings = execution_highlights(row)
            result[side] = {k: row[k] for k in fields if k in row}
            result[side]["trace"] = findings
            if checks := official_check_summary(row):
                result[side]["official_checks"] = checks
            traces.append(operations)
        if all(operations is not None for operations in traces):
            for before, after in zip_longest(*traces, fillvalue=(None, None)):
                if before[0] != after[0]:
                    result["first_changed_operation"] = {"parent": before[1], "draft": after[1]}
                    break
        results[f"{parent['task_id']}@{parent['seed']}"] = result
    return results


def probe_inputs(events, before, *, wording=None, synthetic_receipts=None):
    from jev_harness.schema_tools import Observation

    observations = []
    task = {}
    requirement = None
    for line, event in events:
        if line == before:
            break
        tag = event["event"]
        if tag == "task":
            task = event
            requirement = event["instruction"]
        elif tag == "work_state":
            active = next((g for g in event["requirements"] if g["status"] == "current"), None)
            if active:
                requirement = active["text"]
        elif tag == "semantic_menu" and "requirement" in event:
            requirement = event["requirement"]
        elif tag == "native_observation":
            observations.append(Observation(event["ref"], event["source"], event["value"],
                                            event["scope"], event["complete"]))
    else:
        raise ValueError("The requested decision line is beyond this training trace")
    if "datetime" not in task:
        raise ValueError("The prefix must contain the task instruction and clock")
    context = {}
    if wording is not None:
        if not isinstance(wording, str) or not wording.strip():
            raise ValueError("Supply a nonempty wording for this hypothetical prefix probe")
        context = {"recorded_requirement": requirement, "hypothetical_wording": True}
        requirement = wording
    if synthetic_receipts is not None:
        if not isinstance(synthetic_receipts, list):
            raise ValueError("synthetic_receipts must be a list of public observations")
        observations = []
        refs = set()
        for receipt in synthetic_receipts:
            if not isinstance(receipt, dict) or not {"ref", "source", "value", "complete"} <= receipt.keys():
                raise ValueError("Each synthetic receipt needs ref, source, value and complete")
            ref, source = receipt["ref"], receipt["source"]
            scope = receipt.get("scope", "result")
            if not all(isinstance(key, str) and key.strip() for key in (ref, source, scope)):
                raise ValueError("Synthetic receipt ref, source and scope must be nonempty strings")
            if ref in refs or type(receipt["complete"]) is not bool:
                raise ValueError("Use distinct receipt refs and a boolean complete flag for each")
            observations.append(Observation(ref, source, receipt["value"], scope, receipt["complete"]))
            refs.add(ref)
        context["hypothetical_receipts"] = True
    context["requirement_used"] = requirement
    return task, observations, context


def probe(events, before, binding, catalog, *, get_tool=None, wording=None, synthetic_receipts=None):
    """Exercise the actual binding code with a training prefix or explicitly hypothetical inputs."""
    from choices import apply_program
    from semantic_choices import binding_options, typed_programs, with_result

    task, observations, context = probe_inputs(events, before, wording=wording, synthetic_receipts=synthetic_receipts)
    requirement, clock = context["requirement_used"], task["datetime"]
    if isinstance(binding, dict) and "tool" in binding:
        name = binding["tool"]
        if get_tool is None:
            raise ValueError("An API binding probe requires the public tool definition")
        plans = binding_options(get_tool(name), requirement, clock, observations, catalog["programs"])
        return {**context, "tool": name, "candidate_count": len(plans), "candidates": [
            {"score": option.score, "label": compact_value(option.label), "calls": len(option.data[0]),
             "arguments": compact_value(option.data[0], 900), "source_refs": list(option.data[1])}
            for option in plans[:4]
        ]}
    options, table = typed_programs(requirement, clock, observations, catalog["programs"])
    name = binding.get("name") if isinstance(binding, dict) else None
    if not isinstance(name, str):
        receipts = []
        for obs in observations[-6:]:
            data = obs.data
            receipt = {"ref": obs.ref, "source": obs.source, "shape": type(data).__name__,
                       "complete": obs.complete,
                       "scopes": [ref for ref in table if ref == obs.ref or ref.startswith(obs.ref + ".")][:6]}
            if isinstance(data, list):
                receipt["items"] = len(data)
                if data and all(isinstance(group, list) for group in data):
                    receipt.update(shape="list_of_lists", total_group_items=sum(map(len, data)))
            receipts.append(receipt)
        result = {**context, "observations": receipts,
                  "candidate_bindings": [compact_value(c.data) for c in options[:8]]}
        if binding is not None:
            result["binding_error"] = "Use a candidate binding with a 'name', or omit binding to inspect the available data."
        return result
    position = next((i for i, choice in enumerate(options) if choice.data == binding), None)
    candidate = options[position] if position is not None else None
    rendered = with_result(candidate, table, requirement, clock) if candidate else None
    findings = {**context, "binding": binding, "enabled": name in catalog["programs"],
                "enumerated": candidate is not None, "candidate_count": len(options),
                "binding_rank": position + 1 if position is not None else None,
                "preview": rendered.label if rendered else None}
    try:
        findings["computed"] = apply_program(binding, table, requirement, clock)
    except (KeyError, TypeError, ValueError) as exc:
        findings["program_error"] = str(exc)
        findings["candidate_bindings"] = [compact_value(c.data) for c in options if c.data["name"] == name][:4]
    return findings


def task_tool(archive, task, name):
    """Read the official public schema from an isolated AppWorld worker."""
    from jev_harness.schema_tools import catalog
    from jev_harness.transport import Worker

    spec = read(archive / "deployment/connections.json")["environment"]
    with TemporaryDirectory(prefix="appworld-tool-probe-") as folder:
        env = Worker(spec, Path(folder) / "environment.stderr.log")
        try:
            prepared = env.request("prepare", task_id=task, experiment_name=f"optimizer_tool_probe_{os.getpid()}")
            return catalog(prepared["functions"])[name]
        finally:
            env.close()


def evaluated(record):
    return record is not None and type(record.get("success")) is bool and not record.get("infrastructure_error")


def comparable(left, right):
    if left.get("seed") is None or not left.get("execution_settings"):
        return False
    if (left["seed"], left["execution_settings"]) != (right.get("seed"), right.get("execution_settings")):
        return False
    a, b = left.get("execution_model"), right.get("execution_model")
    return a == b if a and b else True  # Older records omit the served model.


def prepare_trial(out, tasks, catalog, returns):
    tasks = list(dict.fromkeys(tasks))
    if not tasks or not set(tasks) <= training_ids():
        raise ValueError("A training trial needs one or more tasks from the training pool")
    inputs = {"sample.json": {"tasks": tasks}, "catalog.json": read(catalog), "public_returns.json": read(returns)}
    # The native runner resumes existing results. A draft must get its own result directory.
    out.mkdir(parents=True, exist_ok=False)
    for filename, contents in inputs.items():
        (out / filename).write_text(json.dumps(contents, ensure_ascii=False), encoding="utf-8")


def compare(parent, candidate, history, sample, allowed):
    """Compare the current sample plus every known success of supplied accepted versions."""
    if not set(sample) <= allowed:
        raise ValueError("The comparison sample contains a task outside training")
    parents = {t: result(parent, t) for t in allowed}
    protected = {}
    for t in allowed:
        prior = [parents[t]] + [result(run, t) for run in history]
        wins = [r for r in prior if evaluated(r) and r["success"]]
        if wins:
            protected[t] = wins
    expected = set(sample) | protected.keys()
    report = {"expected": len(expected), "protected": len(protected), "paired": 0, "pairs_without_model_id": 0,
              "parent_pass": 0, "candidate_pass": 0, "gained": [], "lost": [], "lost_ever_solved": [],
              "missing_parent": [], "missing_candidate": [], "unmatched_settings": [], "unmatched_history": []}
    for t in sorted(expected):
        a, b = parents[t], result(candidate, t)
        if not evaluated(a):
            report["missing_parent"].append(t)
        if not evaluated(b):
            report["missing_candidate"].append(t)
        elif t in protected:
            matches = [comparable(ref, b) for ref in protected[t]]
            if not all(matches):
                report["unmatched_history"].append(t)
            if any(matches) and not b["success"]:
                report["lost_ever_solved"].append(t)
        if not (evaluated(a) and evaluated(b)):
            continue
        if not comparable(a, b):
            report["unmatched_settings"].append(t)
            continue
        report["paired"] += 1
        if not (a.get("execution_model") and b.get("execution_model")):
            report["pairs_without_model_id"] += 1
        report["parent_pass"] += a["success"]
        report["candidate_pass"] += b["success"]
        if a["success"] != b["success"]:
            report["gained" if b["success"] else "lost"].append(t)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    evidence = actions.add_parser("evidence", help="read a window of public events from one training task")
    replay = actions.add_parser("probe", help="inspect one program or API binding before a trace line")
    for sub in (evidence, replay):
        sub.add_argument("--run", type=Path, required=True)
        sub.add_argument("--task", required=True)
    evidence.add_argument("--start", type=int, default=1)
    evidence.add_argument("--end", type=int)
    replay.add_argument("--before", type=int, required=True)
    replay.add_argument("--binding", type=json.loads, help="Program arguments or {'tool': 'APP__API'}")
    replay.add_argument("--wording", help="Hypothetical instruction applied only to this recorded prefix")
    replay.add_argument("--synthetic-receipts", action="store_true",
                        help="Replace every observation for this local probe with a JSON list on stdin")
    replay.add_argument("--live-choice", nargs=2, metavar=("NODE", "PORT"),
                        help="Ask live Jev for the next action from these public receipts")
    replay.add_argument("--returns", type=Path, help="Campaign public return-field catalogue for the live choice")
    replay.add_argument("--catalog", type=Path, required=True)
    replay.add_argument("--archive-root", type=Path, default=ARCHIVE)
    replay.add_argument("--version-dir", type=Path, help="candidate components for this prefix probe")
    trial = actions.add_parser("trial", help="run the semantic harness from scratch on named training tasks")
    trial.add_argument("--tasks", nargs="+", required=True)
    trial.add_argument("--out", type=Path, required=True, help="new output directory for this draft")
    trial.add_argument("--catalog", type=Path, required=True)
    trial.add_argument("--returns", type=Path, required=True, help="public API return-field index")
    trial.add_argument("--ports", required=True, help="live official Jev service ports")
    trial.add_argument("--node", default="node04")
    trial.add_argument("--seed", type=int, default=20261119)
    trial.add_argument("--archive-root", type=Path, default=ARCHIVE)
    paired = actions.add_parser("compare", help="list paired flips and untested historical successes")
    paired.add_argument("--parent", type=Path, required=True)
    paired.add_argument("--candidate", type=Path, required=True)
    paired.add_argument("--history", type=Path, nargs="*", default=[], help="earlier accepted canonical-seed runs")
    paired.add_argument("--sample", type=Path, help="runner sample.json; defaults to every training instance")
    args = parser.parse_args()
    if args.action == "trial":
        prepare_trial(args.out, args.tasks, args.catalog, args.returns)
        subprocess.run([sys.executable, str(Path(__file__).with_name("run_pilot.py")),
                        "--out", str(args.out), "--arm", "semantic", "--node", args.node, "--ports", args.ports,
                        "--seed", str(args.seed), "--archive-root", str(args.archive_root)], check=True)
        return
    if args.action == "compare":
        allowed = training_ids()
        sample = read(args.sample)["tasks"] if args.sample else allowed
        output = compare(args.parent, args.candidate, args.history, sample, allowed)
    elif args.action == "probe":
        from functools import cache
        from itertools import islice

        sys.path.insert(0, str(args.archive_root / "deployment/src"))
        if args.version_dir:
            sys.path.insert(0, str(args.version_dir.resolve()))
        catalog = read(args.catalog)
        get_tool = cache(lambda name: task_tool(args.archive_root, args.task, name))
        events = training_trace(args.run, args.task)
        comparison = args.wording is not None or args.synthetic_receipts
        if comparison or args.live_choice:
            events = list(islice(events, max(0, args.before)))
        receipts = json.load(sys.stdin) if args.synthetic_receipts else None
        if args.synthetic_receipts and not isinstance(receipts, list):
            parser.error("--synthetic-receipts expects a JSON list on stdin")
        if args.live_choice:
            if args.returns is None:
                parser.error("--live-choice needs --returns")
            from optimizer_decision_probe import live_decision

            task, observations, context = probe_inputs(events, args.before, wording=args.wording,
                                                       synthetic_receipts=receipts)
            output = {**context, "live_choice": live_decision(
                args.archive_root, args.live_choice, task, context["requirement_used"], observations,
                {**catalog, "public_returns": read(args.returns)},
                execution_settings=(result(args.run, args.task) or {}).get("execution_settings", {}))}
        else:
            output = probe(events, args.before, args.binding, catalog, wording=args.wording, get_tool=get_tool,
                           synthetic_receipts=receipts)
            if comparison:
                output["recorded_binding"] = probe(events, args.before, args.binding, catalog, get_tool=get_tool)
    else:
        if args.start < 1 or (args.end is not None and args.end < args.start):
            parser.error("use an inclusive trace range starting at line 1 or later")
        for line, event in training_trace(args.run, args.task):
            if args.end is not None and line > args.end:
                break
            if line >= args.start and (entry := public_event(event)):
                print(json.dumps({"line": line, **entry}, ensure_ascii=False))
        return
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
