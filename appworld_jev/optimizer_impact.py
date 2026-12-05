"""Replay a complete public trace without calling Jev to identify tasks requiring fresh sampling."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from optimizer_evidence import public_step
from optimizer_retention import IMPACT_EVENTS, IO, MODEL, cursor, equal, version_stream
from optimizer_sol import save
from optimizer_tools import read


def replay_cases(directory, archive, returns, rows, check, *, watch=None):
    """Reuse one isolated version worker per lane across independent task recordings."""
    entries = list(rows.items())
    if not entries:
        return {}

    def lane(items):
        with version_stream(directory, archive, returns, watch=watch) as stream:
            return {task: check(stream, task, row) for task, row in items}

    if len(entries) <= 3:
        return lane(entries)
    entries.sort(key=lambda item: -item[1].get("total_tokens", 0))
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = (entries[index::4] for index in range(4))
        result = {task: value for group in pool.map(lane, groups) for task, value in group.items()}
    return {task: result[task] for task in rows}


def observe_divergence(line, expected, args, answer, frame, advance):
    steps = []
    while frame[0] in IMPACT_EVENTS and len(steps) < 5:
        steps.append(public_step(frame[0], frame[1]))
        # A trace event needs no reply. Stop before a new request would need an unrecorded reply.
        frame = advance(None)
    evidence = {"parent_line": line, "parent": public_step(expected, args, answer), "candidate_steps": steps}
    if frame[0] not in IMPACT_EVENTS:
        from jev_harness.schema_tools import public_value

        kind, data, _ = frame
        evidence["next_checkpoint"] = public_step(kind, public_value(data) if kind in IO else data)
    return evidence


def impact_case(stream, row, functions, *, events=None):
    from jev_harness.schema_tools import public_value
    from jev_harness.trace_comparison import recorded_requests

    if events is None:
        folder = Path(row["folder"])
        events = [json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    first = events[0]
    if first.get("task_id") != row["task_id"] or first.get("seed") != row["seed"]:
        raise ValueError("Historical trace identity does not match its row")
    task = {k: first[k] for k in ("task_id", "instruction", "datetime", "supervisor")}
    task["functions"] = functions
    settings = dict(row["conditions"][1])
    settings["max_calls"] = settings.pop("max_model_calls")
    requests = {i: (kind, args, result) for i, kind, args, result in recorded_requests(events)
                if events[i].get("node") != "session"}
    tape = []
    for i, event in enumerate(events):
        kind = event["event"]
        if i in requests:
            tape.append((i + 1, *requests[i]))
        elif kind in IMPACT_EVENTS:
            tape.append((i + 1, kind, {k: v for k, v in event.items() if k != "event"}, None))
    prefix = {"matched_model_calls": 0, "matched_model_tokens": 0}
    with cursor(stream, (task, row["seed"], settings, "impact")) as (frame, advance):
        if frame[0] != "prepare":
            return {"reuse": False, "line": 1, "reason": f"candidate starts with {frame[0]}"}
        frame = advance(task)
        for line, expected, args, answer in tape:
            kind, actual, _ = frame
            if kind in IO:
                actual = public_value(actual)
                if kind == "call":
                    actual["arguments"].pop("raise_on_failure", None)
            if kind == "bind_progress" or kind == "need_world":
                return {"reuse": False, "line": line, "reason": "public recording lacks complete inputs",
                        **prefix}
            if kind != expected or not equal(actual, args):
                return {"reuse": False, "line": line, "reason": "different request or observable effect",
                        "recorded": expected, "candidate": kind, **prefix,
                        "replay": observe_divergence(line, expected, args, answer, frame, advance)}
            if kind in MODEL:
                if answer.get("error"):
                    return {"reuse": False, "line": line, "reason": "recorded inference unavailable",
                            **prefix}
                prefix["matched_model_calls"] += 1
                prefix["matched_model_tokens"] += sum(answer.get(k, 0) for k in ("input_tokens", "output_tokens"))
                if kind == "decide":
                    prefix["matched_model_tokens"] += answer.get("readout_tokens", 0)
            frame = advance(answer)
        if frame[0] != "end" or "error" in frame[1]:
            return {"reuse": False, "line": len(events), "reason": "candidate continued or failed after the trace",
                    **prefix}
        done = any(e.get("response", {}).get("done") for e in events if e["event"] in {"api", "tool_batch"})
        if frame[1].get("done") != done:
            return {"reuse": False, "line": len(events), "reason": "different termination", **prefix}
        result = {"reuse": True, "checkpoints": len(tape), "reason": "identical recorded path to termination"}
        if "observed_function_calls" in frame[1]:
            result["observed_function_calls"] = frame[1]["observed_function_calls"]
        return result


def impacts(root, archive, version, rows, out, *, previous=None, parent_impacts=None):
    file = out / "impact.json"
    decisions = read(file) if file.is_file() else {}

    def missing_replay(task):
        existing = decisions.get(task, {})
        parent = existing.get("first_parent_difference", existing)
        return "recorded" in parent and "replay" not in parent

    todo = {t: r for t, r in rows.items() if t not in decisions or missing_replay(t)}
    previous = previous or {}
    parent_impacts = parent_impacts or {}
    alternate_rows = {task: previous[task] for task, row in todo.items()
                      if task in previous and "folder" in previous[task] and previous[task]["folder"] != row["folder"]
                      and all(previous[task].get(key) == row[key] for key in ("task_id", "seed", "conditions"))}
    replay = {}
    for task, row in todo.items():
        # A divergent preview still needs the usual comparison against any earlier completed draft.
        proof = parent_impacts.get(task)
        if proof is not None and (proof["reuse"] or task not in alternate_rows):
            decisions[task] = proof
        else:
            replay[task] = row
    if len(replay) < len(todo):
        save(file, decisions)
    if replay:
        if str(archive / "deployment/src") not in sys.path:
            sys.path.insert(0, str(archive / "deployment/src"))
        functions = read(archive / "offline/public_functions.json")
        writer = Lock()

        def prefix_length(proof):
            return proof.get("matched_model_calls", 0), proof.get("matched_model_tokens", 0)

        def compare(stream, task, row):
            result = parent_impacts.get(task)
            if result is None:
                result = impact_case(stream, row, functions)
            last = alternate_rows.get(task)
            if not result["reuse"] and last is not None:
                alternate = impact_case(stream, last, functions)
                if alternate["reuse"]:
                    result = {**alternate, "reference": "previous_draft", "recorded_version": last["version"],
                              "first_parent_difference": result}
                elif prefix_length(alternate) > prefix_length(result):
                    result = {**result, "prefix_reference": "previous_draft",
                              "prefix_model_calls": alternate["matched_model_calls"],
                              "prefix_model_tokens": alternate.get("matched_model_tokens", 0)}
            with writer:
                decisions[task] = result
                save(file, decisions)
            return result

        replay_cases(root / "versions" / version, archive, root / "public_returns.json", replay, compare)
    return {t: decisions[t] for t in rows}


def preview_impact(root, archive, version, rows, out):
    """Compare the draft with this batch's recorded paths without calling a model or scoring a world."""
    available = {task: row for task, row in rows.items() if (Path(row["folder"]) / "trace.jsonl").is_file()}
    report = {"tasks": len(rows), "unchanged": [], "diverged": [], "unverified": sorted(rows.keys() - available.keys()),
              "examples": {}}
    try:
        proofs = impacts(root, archive, version, available, out) if available else {}
    except (EOFError, OSError, RuntimeError, ValueError) as error:
        file = out / "impact.json"
        proofs = read(file) if file.is_file() else {}
        report["unverified"].extend(sorted(available.keys() - proofs.keys()))
        report["replay_error"] = str(error)
    for task, proof in sorted(proofs.items()):
        if proof["reuse"]:
            report["unchanged"].append(task)
        elif proof["reason"] in {"public recording lacks complete inputs", "recorded inference unavailable"}:
            report["unverified"].append(task)
        else:
            report["diverged"].append(task)
            if len(report["examples"]) < 4:
                report["examples"][task] = proof
    report["counts"] = {key: len(report[key]) for key in ("unchanged", "diverged", "unverified")}
    return report


def preview_proofs(draft):
    file = draft / "preview_impact" / "impact.json"
    return read(file) if file.is_file() else {}
