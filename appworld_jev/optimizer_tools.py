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
ARCHIVE = Path(os.environ.get("APPWORLD_JEV_ARCHIVE", Path(__file__).resolve().parents[1]))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def training_ids():
    split = read(SPLIT)
    scenarios = split["scenarios"]["train"] + split["batch30_expansion"]["scenarios"]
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
        return {k: event[k] for k in ("event", "task_id", "datetime", "instruction")}
    if tag == "summary":
        return {k: event[k] for k in ("event", "success", "error", "open_calls", "api_calls") if k in event}
    if tag == "api" and event.get("node") != "session":
        # Official traces already record public tool I/O. An expanded window must expose
        # the same call as the compact review timeline, including unshortened return values.
        response = event.get("response", {})
        return {"event": tag, "tool": event["app"] + "__" + event["api"],
                "arguments": event["arguments"], "result": response.get("value", response.get("output"))}
    if tag == "model":
        request, response = event["request"], event["response"]
        view = {"event": tag, "operation": event["operation"],
                "usage": {k: response[k] for k in ("input_tokens", "output_tokens", "readout_tokens") if k in response}}
        if event["operation"] == "generate":
            view["output"] = response.get("text")
        else:
            view.update(question=request.get("question"), options=request.get("options"), index=response.get("index"),
                        skill=request.get("skill"), state=request.get("state"))
        return view
    if tag in {"work_state", "semantic_menu", "jev_choice", "decision", "handoff", "program_run",
               "program_bound", "native_generated_binding", "native_feedback", "native_discovery",
               "native_operation", "native_observation", "native_effect", "execution_error"}:
        return event
    return None


def compact_value(value, limit=240):
    rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return value if len(rendered) <= limit else rendered[:limit - 1] + "…"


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


def execution_highlights(row):
    """Summarize public execution events without copying model prompts or evaluator details."""
    folder = Path(row["folder"])
    if not (folder / "trace.jsonl").is_file():
        return None, {}

    operations, findings = [], {}
    operation = None
    confirmed_writes = 0
    writes = []
    for line, event in training_trace(folder.parent, row["task_id"]):
        tag = event["event"]
        if tag == "native_operation":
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
                operation["confirmed_writes"] = confirmed_writes
                if confirmed_writes == 1:
                    writes.append(operation)
        elif tag == "api" and event.get("node") != "session" and "first_api_error" not in findings:
            value = event["response"].get("value")
            if isinstance(value, str) and value.startswith("Execution failed."):
                tool = f"{event['app']}__{event['api']}"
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
        elif tag == "jev_choice":
            findings["last_choice"] = {"line": line, "stage": event["stage"],
                                       "label": compact_value(event.get("label", event.get("selected", "")))}
        elif tag == "execution_error":
            findings["execution_error"] = {"line": line, "message": compact_value(event["error"])}
    if operation:
        findings["last_operation"] = operation
    if writes:
        findings["writes"] = writes[-2:]
        findings["write_operations"] = len(writes)
    elif operations and operations[-1][1]["tool"] == "supervisor__complete_task" and len(operations) > 1:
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


def probe(events, before, binding, catalog, *, get_tool=None):
    """Recompute a program or tool binding from a historical public prefix."""
    from choices import apply_program
    from jev_harness.schema_tools import Observation
    from semantic_choices import binding_options, typed_programs, with_result

    observations = []
    requirement = clock = None
    for line, event in events:
        if line == before:
            break
        tag = event["event"]
        if tag == "task":
            requirement, clock = event["instruction"], event["datetime"]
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
    if clock is None:
        raise ValueError("The prefix must contain the task instruction and clock")
    if isinstance(binding, dict) and "tool" in binding:
        name = binding["tool"]
        if get_tool is None:
            raise ValueError("An API binding probe requires the public tool definition")
        plans = binding_options(get_tool(name), requirement, clock, observations, catalog["programs"])
        return {"requirement_used": requirement, "tool": name, "candidate_count": len(plans), "candidates": [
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
        result = {"requirement_used": requirement, "observations": receipts,
                  "candidate_bindings": [compact_value(c.data) for c in options[:8]]}
        if binding is not None:
            result["binding_error"] = "Use a candidate binding with a 'name', or omit binding to inspect the available data."
        return result
    candidate = next((c for c in options if c.data == binding), None)
    rendered = with_result(candidate, table, requirement, clock) if candidate else None
    findings = {"requirement_used": requirement, "binding": binding, "enabled": name in catalog["programs"],
                "enumerated": candidate is not None, "preview": rendered.label if rendered else None}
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
        sys.path.insert(0, str(args.archive_root / "deployment/src"))
        if args.version_dir:
            sys.path.insert(0, str(args.version_dir.resolve()))
        output = probe(training_trace(args.run, args.task), args.before, args.binding, read(args.catalog),
                       get_tool=lambda name: task_tool(args.archive_root, args.task, name))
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
