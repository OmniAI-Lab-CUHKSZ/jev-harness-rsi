"""Replay a complete public trace without calling Jev to identify tasks requiring fresh sampling."""

import json
import sys
from pathlib import Path

from optimizer_evidence import public_step
from optimizer_retention import IMPACT_EVENTS, IO, MODEL, cursor, equal, version_stream
from optimizer_sol import save
from optimizer_tools import read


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
                return {"reuse": False, "line": line, "reason": "public recording lacks complete inputs"}
            if kind != expected or not equal(actual, args):
                return {"reuse": False, "line": line, "reason": "different request or observable effect",
                        "recorded": expected, "candidate": kind,
                        "replay": observe_divergence(line, expected, args, answer, frame, advance)}
            if kind in MODEL and answer.get("error"):
                return {"reuse": False, "line": line, "reason": "recorded inference unavailable"}
            frame = advance(answer)
        if frame[0] != "end" or "error" in frame[1]:
            return {"reuse": False, "line": len(events), "reason": "candidate continued or failed after the trace"}
        done = any(e.get("response", {}).get("done") for e in events if e["event"] in {"api", "tool_batch"})
        if frame[1].get("done") != done:
            return {"reuse": False, "line": len(events), "reason": "different termination"}
        result = {"reuse": True, "checkpoints": len(tape), "reason": "identical recorded path to termination"}
        if "observed_function_calls" in frame[1]:
            result["observed_function_calls"] = frame[1]["observed_function_calls"]
        return result


def impacts(root, archive, version, rows, out, *, previous=None):
    file = out / "impact.json"
    decisions = read(file) if file.is_file() else {}
    def missing_replay(task):
        existing = decisions.get(task, {})
        parent = existing.get("first_parent_difference", existing)
        return "recorded" in parent and "replay" not in parent

    todo = {t: r for t, r in rows.items() if t not in decisions or missing_replay(t)}
    previous = previous or {}
    if todo:
        if str(archive / "deployment/src") not in sys.path:
            sys.path.insert(0, str(archive / "deployment/src"))
        functions = read(archive / "offline/public_functions.json")
        with version_stream(root / "versions" / version, archive, root / "public_returns.json") as stream:
            for task, row in todo.items():
                against_parent = impact_case(stream, row, functions)
                last = previous.get(task)
                if not against_parent["reuse"] and last and last["folder"] != row["folder"] and all(
                        last[k] == row[k] for k in ("task_id", "seed", "conditions")):
                    against_previous = impact_case(stream, last, functions)
                    if against_previous["reuse"]:
                        against_parent = {**against_previous, "reference": "previous_draft",
                                          "recorded_version": last["version"],
                                          "first_parent_difference": against_parent}
                decisions[task] = against_parent
                save(file, decisions)
    return {t: decisions[t] for t in rows}
