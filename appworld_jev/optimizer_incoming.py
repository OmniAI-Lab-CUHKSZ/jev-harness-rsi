"""Follow accepted patches on the next normal training sample, using recorded replies only."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from optimizer_campaign import runner_env
from optimizer_evidence import ExecutionEvidence, no_official_call
from optimizer_impact import impact_case
from optimizer_retention import version_stream
from optimizer_review import trace_events
from optimizer_sol import save
from optimizer_tools import compact_value, execution_highlights, read, successful_public_response


def compare_incoming(parent, child, events, success):
    result = {"incoming_pass": success,
              "whole_task_from_recording": {"parent": success if parent.get("reuse") else None,
                                           "child": success if child.get("reuse") else None}}
    if parent.get("reuse") and child.get("reuse"):
        return {**result, "status": "identical_recorded_path"}
    start = parent.get("line")
    stop = events[-1][0] + 1 if child.get("reuse") and events else child.get("line")
    if not parent.get("replay") or start is None or stop is None or stop <= start:
        return {**result, "status": "not_attributable", "parent_stopped": parent.get("line"),
                "child_stopped": child.get("line"), "parent_reason": parent["reason"], "child_reason": child["reason"]}
    replay = parent["replay"]
    result.update(status="changed_on_incoming_prefix", first_change=start, child_matched_through=stop - 1,
                  incoming_step=compact_value(replay.get("parent"), 350),
                  parent_alternative=compact_value(replay.get("candidate_steps") or replay.get("next_checkpoint"), 350))
    # The child followed this portion of the incoming sample, while the direct parent diverged.
    # Report the observed choice, actual execution and linked use separately.
    prefix = ExecutionEvidence([(n, e) for n, e in events if n < stop])
    for n, e in events:
        if not start <= n < stop:
            continue
        tag = e["event"]
        if tag == "jev_choice" and "choice" not in result:
            result["choice"] = {"line": n, "selected": e.get("selected"), "label": compact_value(e.get("label"), 160)}
        elif tag == "api" and e.get("node") != "session" and not no_official_call(e) and "actual_call" not in result:
            result["actual_call"] = {"line": n, "tool": e["app"] + "__" + e["api"],
                                     "arguments": compact_value(e["arguments"], 220),
                                     "succeeded": successful_public_response(e["response"]),
                                     "result": compact_value(e["response"].get("value", e["response"].get("output")), 180)}
        elif tag == "program_run" and "program" not in result:
            ref = e.get("output")
            result["program"] = {"line": n, "name": e["program"], "output": ref}
            if first_use := next((c for c in prefix.consumers.get(ref, ()) if c["line"] > n and (
                    "program" in c or any(not no_official_call(call) for _, call in prefix.api_sites[c["line"]]["calls"]))), None):
                result["program"]["observed_use"] = first_use
    if not success:
        feedback = next(((n, e) for n, e in events if n >= start and e["event"] in
                         ("native_feedback", "execution_error")), None)
        if feedback:
            n, e = feedback
            result["incoming_trace_feedback"] = {"line": n, "detail": compact_value(e.get("reason", e.get("error")), 220)}
    _, observed = execution_highlights(None, events=events)
    result["incoming_delivery"] = {k: observed[k] for k in (
        "confirmed_writes_by_tool", "actual_submission", "last_feedback", "execution_error") if k in observed}
    result["incoming_delivery"]["official_pass"] = success
    # Later recorded effects belong to the incoming run even if the child only matched its prefix.
    result["incoming_delivery"]["child_matched_to_end"] = bool(child.get("reuse"))
    return result


def build_report(root, archive, rows, patches):
    functions = read(archive / "offline/public_functions.json")
    sys.path.insert(0, str(archive / "deployment/src"))
    valid, events, replays = {}, {}, {}
    for task, row in rows.items():
        try:
            events[task] = trace_events(row)
        except (OSError, ValueError):
            continue
        valid[task] = row
    versions = dict.fromkeys(p[key] for p in patches for key in ("parent", "version"))
    for version in versions:
        results = {}
        if (root / "versions" / version / "catalog.json").is_file() and valid:
            with version_stream(root / "versions" / version, archive, root / "public_returns.json") as stream:
                for task, row in valid.items():
                    try:
                        results[task] = impact_case(stream, row, functions, events=[e for _, e in events[task]])
                    except (OSError, ValueError) as exc:
                        results[task] = {"reuse": False, "reason": str(exc)}
        replays[version] = results
    full, summaries = {}, []
    for patch in patches:
        parent, child = patch["parent"], patch["version"]
        tasks = {}
        for task, row in rows.items():
            missing = {"reuse": False, "reason": "training trace or version unavailable"}
            tasks[task] = compare_incoming(replays[parent].get(task, missing), replays[child].get(task, missing),
                                           events.get(task, []), row["success"])
        changed = [t for t, record in tasks.items() if record["status"] == "changed_on_incoming_prefix"]
        examples = []
        for passed in (False, True):
            if task := next((t for t in changed if rows[t]["success"] == passed), None):
                examples.append({"task": task, **tasks[task]})
        full[child] = tasks
        summaries.append({**patch, "counts": dict(Counter(r["status"] for r in tasks.values())),
                          "examples": examples})
    return {"patches": summaries, "by_version": full}


def incoming_feedback(root, archive, initial, earlier, directory):
    path = directory / "patch_feedback.json"
    earlier_report = None
    if path.is_file():
        report = read(path)
        if report.get("status") != "unavailable":
            if all("whole_task_from_recording" in result for cases in report.get("by_version", {}).values()
                   for result in cases.values()):
                return report
            earlier_report = report
    patches = [{k: p[k] for k in ("parent", "version", "focus", "phase") if k in p}
               for p in earlier if p["outcome"] == "accepted"]
    if not patches:
        return {}
    if not isinstance(archive, (str, Path)) or not (Path(archive) / "offline/public_functions.json").is_file():
        if earlier_report:
            return earlier_report
        report = {"status": "unavailable", "reason": "offline replay runtime unavailable", "patches": patches}
        save(path, report)
        return report
    for patch in patches:
        selected = root / "rounds" / earlier[0]["batch"] / patch["phase"] / "categories.json"
        if selected.is_file():
            selection = read(selected)
            patch["reuse"] = compact_value(selection.get("reuse"), 500)
            if selection.get("kind"):
                patch["kind"] = selection["kind"]
    # Match the seeded official run, including the environment inherited by its version workers.
    # The subprocess reads the incoming recordings and executes neither Jev nor an AppWorld service.
    job = {"root": str(root.resolve()), "archive": str(Path(archive).resolve()), "rows": initial, "patches": patches}
    try:
        run = subprocess.run([sys.executable, str(Path(__file__).resolve())], input=json.dumps(job),
                             capture_output=True, text=True, encoding="utf8", env=runner_env(), check=True)
        report = json.loads(run.stdout)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        # This is evidence for choosing the next repair. A missing comparison must not block its normal trials.
        detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
        if earlier_report:
            return {**earlier_report, "delivery_update_error": (detail or str(error))[-600:]}
        report = {"status": "unavailable", "reason": (detail or str(error))[-600:], "patches": patches}
    save(path, report)
    return report


if __name__ == "__main__":
    job = json.load(sys.stdin)
    print(json.dumps(build_report(Path(job["root"]), Path(job["archive"]), job["rows"], job["patches"])))
