"""Compare two online versions at their first differing step on an observed training success."""

import json
import multiprocessing as mp
import re
import sys
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from optimizer_tools import compact_value, read, successful_public_response


MODEL = {"decide", "generate"}
IO = {"call", "execute", "bind_progress"}
EFFECTS = {"native_operation", "native_observation", "native_effect", "work_state", "handoff",
           "native_feedback", "execution_error", "program_run", "program_bound"}
IMPACT_EVENTS = EFFECTS | {"semantic_menu", "jev_choice", "native_generated_binding", "native_discovery"}


def equal(left, right):
    # JSON scalar types matter for bindings, including True versus the identifier 1.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


class EndStep(BaseException):
    """Interrupt the online loop after its local effect, including loops that catch Exception."""


class AtEvaluation(BaseException):
    """A local comparison ends before the official scoring call."""


def version_worker(pipe, directory, archive, returns, watch=None):
    # Spawn imports the controller before entering this isolated worker. Its imports can
    # leave online modules such as state in the cache, ahead of the selected version.
    for source in directory.glob("*.py"):
        sys.modules.pop(source.stem, None)
    sys.path[:0] = [str(directory), str(archive / "deployment/src")]
    from jev_harness import native_assembly, runtime
    from jev_harness.native_assembly import NativeAssembly

    library = {**read(directory / "catalog.json"), "public_returns": read(returns)}
    format_raw_error = native_assembly.tool_error
    recorded_errors = set()

    def format_error(value):
        # A replayed API response already contains the exact public error from the live run.
        # Formatting it a second time would drop, for example, the 409 that triggers recovery.
        return value if value in recorded_errors else format_raw_error(value)

    native_assembly.tool_error = format_error

    class RecordedTask(dict):
        def __missing__(self, key):
            if key == "app_descriptions":
                checkpoint("need_world", {"reason": "public app descriptions are absent from this trace"})
            raise KeyError(key)

        def get(self, key, default=None):
            return self[key] if key == "app_descriptions" else super().get(key, default)

        def __contains__(self, key):
            if key == "app_descriptions" and not super().__contains__(key):
                checkpoint("need_world", {"reason": "public app descriptions are absent from this trace"})
            return super().__contains__(key)

    class Channel:
        def request(self, op, **data):
            if op == "evaluate":
                raise AtEvaluation
            value = checkpoint(op, data)
            if recorded and op == "call":
                message = value.get("value", value.get("output"))
                if isinstance(message, str) and message.startswith("Execution failed."):
                    recorded_errors.add(message)
            return RecordedTask(value) if op == "prepare" and recorded else value

    class StepTrace(runtime.Trace):
        def add(self, tag, **data):
            nonlocal choice
            event = super().add(tag, **data)
            if tag == "jev_choice":
                choice = {k: data[k] for k in ("stage", "selected", "label")}
                for item in data.get("program_options", []):
                    if item["index"] == data["index"]:
                        choice["binding"] = item["arguments"]
            if tag in (IMPACT_EVENTS if recorded == "impact" else EFFECTS):
                checkpoint(tag, data)
            return event

    def checkpoint(kind, data):
        pipe.send((kind, data, choice))
        action, value = pipe.recv()
        if action == "stop":
            raise EndStep
        return value

    # This private worker loads a single version. Use its normal run entry point and observe its trace.
    runtime.Trace = StepTrace
    from adaptive_choice import AdaptiveChoice
    from semantic_harness import SemanticReceiptHarness

    class ReplayHarness(AdaptiveChoice, SemanticReceiptHarness):
        pass

    watched_lines = {}
    if watch:
        files = watch["files"] if "files" in watch else {watch["resource"]: watch["lines"]}
        for file, lines in files.items():
            path = str(directory / file).casefold()
            for line, label in lines.items():
                watched_lines.setdefault(line, {})[path] = label
    calls = {}

    def watched_label(code):
        files = watched_lines.get(code.co_firstlineno)
        return files.get(code.co_filename.casefold()) if files else None

    def observe_calls(frame, event, _):
        if event == "call" and (label := watched_label(frame.f_code)):
            calls[label] = calls.get(label, 0) + 1
            if label == "shared" and frame.f_back is not None and watched_label(frame.f_back.f_code) == "retired":
                calls["shared_from_retired"] = calls.get("shared_from_retired", 0) + 1

    while job := pipe.recv():
        task, seed, settings, recorded = job
        recorded_errors.clear()
        calls.clear()
        choice = None
        try:
            engine = ReplayHarness(Channel(), Channel(), **settings)
            if recorded:
                # Account setup is redacted from public recordings. The live prefix uses normal sessions.
                if type(engine).session_token is not NativeAssembly.session_token:
                    checkpoint("need_world", {"reason": "version supplies its own session handling"})
                engine.session_token = lambda app: "<session>"
            if watch:
                sys.setprofile(observe_calls)
            engine.run(task["task_id"], seed=seed, library=deepcopy(library), label="receipt_pilot_semantic")
            complete = {"done": engine.done}
        except AtEvaluation:
            complete = {"done": engine.done}
        except EndStep:
            complete = {"stopped": True}
        except Exception as exc:
            complete = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if watch:
                sys.setprofile(None)
        if watch:
            complete["observed_function_calls"] = calls.copy()
        pipe.send(("end", complete, choice))


@contextmanager
def version_stream(directory, archive, returns, *, watch=None):
    ctx = mp.get_context("spawn")
    main, child = ctx.Pipe()
    process = ctx.Process(target=version_worker, args=(child, directory, archive, returns, watch), daemon=True)
    process.start()
    child.close()
    try:
        yield main
    finally:
        try:
            main.send(None)
        except (BrokenPipeError, OSError):
            pass
        main.close()
        process.join(3)
        if process.is_alive():
            process.terminate()
            process.join()


@contextmanager
def cursor(stream, job):
    stream.send(job)
    frame = stream.recv()

    def advance(value):
        nonlocal frame
        stream.send(("reply", value))
        frame = stream.recv()
        return frame
    try:
        yield frame, advance
    finally:
        if frame[0] != "end":
            stream.send(("stop", None))
            stream.recv()


def effect(frame):
    kind, data, choice = frame
    if kind == "native_operation":
        return {"tool": data["tool"], "arguments": data["arguments"]}
    if kind == "native_observation":
        # A renamed program can return the same value from the same inputs.
        origin = data["source"]
        return {"value": data["value"], "complete": data["complete"], "scope": data.get("scope"),
                "sources": data.get("sources"),
                "source": "program" if origin.startswith("program:") else origin}
    if kind in MODEL:
        return {"choice": choice, "next_request": data}
    if kind == "call":
        from jev_harness.schema_tools import public_value
        return public_value(data)
    return data


class NeedWorld(Exception):
    """Both versions need the same receipt outside the historical trajectory."""


def normalize_recovery_request(kind, request, old, new):
    """Canonicalize the top-level diagnostic list without rewriting observed data."""
    def normalize_state(value):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return value
        if isinstance(value, dict) and isinstance(value.get("recent_feedback"), list):
            return {**value, "recent_feedback": [old if message == new else message
                                                 for message in value["recent_feedback"]]}
        return value

    if kind == "decide" and "state" in request:
        return {**request, "state": normalize_state(request["state"])}
    if kind == "generate" and "messages" in request:
        return {**request, "messages": [
            {**message, "content": normalize_state(message.get("content"))}
            if message.get("role") == "user" else message for message in request["messages"]
        ]}
    return request


def replay_recovery(prefix, responses, advance_parent, advance_draft, old_notice, new_notice, anchor):
    """Replay up to the first matching executed API and complete receipt after a rejection."""
    from jev_harness.schema_tools import public_value

    evidence = {"after_recorded_line": anchor + 1, "matched_followup_inference_lines": [],
                "diagnostic_only_inference_lines": []}
    operation, calls = None, []
    reply = None
    for index, kind, expected in prefix:
        line = index + 1
        parent, draft = advance_parent(reply), advance_draft(reply)
        if parent[0] != kind or draft[0] != kind:
            return {**evidence, "stopped": {"line": line, "parent": parent[0], "draft": draft[0]}}
        old, new = parent[1], draft[1]
        reply = None
        if kind in MODEL:
            reply = responses[index]
            if reply.get("error") or not equal(old, expected):
                return {**evidence, "stopped": {"line": line, "reason": "parent model request differs from the recording"}}
            if not equal(new, old):
                saved = normalize_recovery_request(kind, old, old_notice, old_notice)
                observed = normalize_recovery_request(kind, new, old_notice, new_notice)
                if not equal(saved, observed):
                    return {**evidence, "stopped": {"line": line, "reason": "draft model request differs beyond the diagnostic"}}
                evidence["diagnostic_only_inference_lines"].append(line)
            evidence["matched_followup_inference_lines"].append(line)
            continue
        if kind in IO:
            old, new = public_value(old), public_value(new)
            if kind == "call":
                for request in (old, new):
                    request["arguments"].pop("raise_on_failure", None)
            reply = responses[index]
        if not equal(old, expected) or not equal(new, expected):
            return {**evidence, "stopped": {"line": line, "reason": "operation or public state differs from the recording"}}
        if kind == "native_operation":
            operation = {"line": line, "tool": old["tool"], "bound_count": old.get("count"),
                         "arguments": compact_value(public_value(old["arguments"]), 900),
                         "sources": public_value(old.get("sources"))}
            calls = []
        elif kind == "call" and operation and operation["tool"] == old["app"] + "__" + old["api"]:
            calls.append(line)
        elif (kind == "native_observation" and operation and calls and old.get("complete") is True
              and old["source"] == operation["tool"]):
            return {**evidence, "matched_operation": operation, "recorded_call_lines": calls,
                    "matched_receipt": {"line": line, "ref": old["ref"], "source": old["source"],
                                        "count": old.get("count"), "complete": True,
                                        "value": compact_value(public_value(old["value"]), 1700)}}
    return {**evidence, "stopped": {"reason": "no matching complete receipt on the recorded suffix"}}


def short_arguments(entry):
    return {key: value for key, value in entry.get("call_arguments", {}).items()
            if isinstance(value, (bool, int, float)) or isinstance(value, str) and len(value) <= 180}


def prefix_binding_pairs(records):
    """Align recorded source fields and actual successful arguments at the recorded batch index."""
    observed = {}
    for entry in records:
        data = entry["data"]
        if entry["event"] == "native_observation":
            observed[data["ref"]] = entry
        if entry["event"] != "native_effect" or not entry.get("call_succeeded"):
            continue
        for ref, binding in (data.get("sources") or {}).items():
            origin = observed.get(ref)
            fields = binding.get("fields") if isinstance(binding, dict) else None
            if not origin or not isinstance(fields, dict):
                continue
            receipt = origin["data"]
            rows, i = receipt.get("value"), data.get("batch_index")
            if (not isinstance(rows, list) or len(rows) != data.get("count") or type(i) is not int
                    or not 0 <= i < len(rows) or not isinstance(rows[i], dict)):
                continue
            for arg, field in fields.items():
                if isinstance(field, str) and field in rows[i] and arg in entry["call_arguments"]:
                    yield (data["tool"], ref, field, arg), receipt, {
                        "row": i + 1, "source_checkpoint": origin["checkpoint"], "write_checkpoint": entry["checkpoint"],
                        "source_value": rows[i][field], "argument_value": entry["call_arguments"][arg]}


def shared_prefix_summary(records):
    writes, unconfirmed, receipts, work = {}, {}, [], None
    for entry in records:
        event, data, checkpoint = entry["event"], entry["data"], entry["checkpoint"]
        if event == "work_state":
            work = entry
        elif event == "native_effect":
            if not entry.get("call_succeeded"):
                unconfirmed[data["tool"]] = unconfirmed.get(data["tool"], 0) + 1
                continue
            group = writes.setdefault(data["tool"], {"count": 0, "first_checkpoint": checkpoint})
            group.update(count=group["count"] + 1, last_checkpoint=checkpoint,
                         last_object=compact_value(data.get("effect"), 210))
            if group["count"] <= 2:
                group.setdefault("example_bindings", []).append({"checkpoint": checkpoint,
                                               "arguments": compact_value(short_arguments(entry), 320)})
        else:
            receipts.append({"checkpoint": checkpoint, **{k: data[k] for k in ("ref", "source", "count", "complete")
                                                          if k in data}})
    indices, room = {}, 9000
    for key, source, pair in prefix_binding_pairs(records):
        tool, ref, field, arg = key
        bindings = writes[tool].setdefault("source_bindings", {}).setdefault(ref, {})
        comparison = bindings.setdefault(f"{field} -> {arg}", {
            "source_checkpoint": pair["source_checkpoint"], "source_rows": len(source["value"]),
            "complete": source.get("complete"), "compared": 0, "exact_at_same_index": 0})
        indices.setdefault(key, set()).add(pair["row"])
        comparison["distinct_source_rows"] = len(indices[key])
        comparison["compared"] += 1
        if equal(pair["source_value"], pair["argument_value"]):
            comparison["exact_at_same_index"] += 1
        else:
            values = [pair["row"], compact_value(pair["source_value"], 180), compact_value(pair["argument_value"], 240)]
            size = len(json.dumps(values, ensure_ascii=False))
            shown = comparison.setdefault("different_values_row_source_argument", [])
            if len(shown) < 32 and room >= size:
                shown.append(values)
                room -= size
    result = {"confirmed_effects_by_tool": writes, "receipt_count": len(receipts), "latest_receipts": receipts[-8:]}
    if unconfirmed:
        result["effects_without_confirmed_call"] = unconfirmed
    if work:
        goals = work["data"].get("requirements", [])
        pending = [goal for goal in goals if goal.get("status") != "done"]
        result.update(work_state_checkpoint=work["checkpoint"], outstanding_count=len(pending),
                      outstanding=[{k: compact_value(goal[k], 270) for k in ("goal", "status", "text", "evidence")
                                    if k in goal} for goal in pending[:6]])
    return result


def compare_case(streams, events, conditions, functions, model, open_world, *, prior_judgments=None,
                 defer_judgment=False):
    from jev_harness.schema_tools import public_value
    from jev_harness.trace_comparison import recorded_requests

    first = events[0]
    task = {k: first[k] for k in ("task_id", "instruction", "datetime", "supervisor")}
    settings = dict(conditions[1])
    settings["max_calls"] = settings.pop("max_model_calls")
    seed = first["seed"]
    tape = list(recorded_requests(events))
    models = [row for row in tape if row[1] in MODEL]
    tools = [row for row in tape if row[1] in IO and events[row[0]].get("node") != "session"]
    recorded_prefix = []
    if prior_judgments is not None or defer_judgment:
        recorded_prefix = [(i, op, args) for i, op, args, _ in models + tools]
        recorded_prefix += [(i, event["event"], {k: v for k, v in event.items() if k != "event"})
                            for i, event in enumerate(events) if event["event"] in EFFECTS]
        recorded_prefix.sort(key=lambda checkpoint: checkpoint[0])
    cache = {}
    candidate_answer = None
    counts = {"reused_model_calls": 0, "shared_model_calls": 0, "parent_selections": 0,
              "candidate_selections": 0, "local_judgments": 0, "reused_local_judgments": 0, "live_world": False}

    def infer(kind, args, counter):
        counts[counter] += 1
        return model(kind, **args)

    def compare(inputs, world=None):
        mi = ti = 0
        state = {}
        shared = 0
        shared_records = []
        last_call = None
        last_execution_error = None
        prefix = iter(recorded_prefix)
        matches_recording = bool(recorded_prefix) and world is None
        job = (inputs, seed, settings, world is None)
        with cursor(streams[0], job) as (left, next_left), cursor(streams[1], job) as (right, next_right):
            def original(frame, shared_request):
                nonlocal mi
                op, args, _ = frame
                saved = models[mi] if mi < len(models) else None
                slot = mi
                mi += 1
                if saved and op == saved[1] and equal(args, saved[2]) and not saved[3].get("error"):
                    counts["reused_model_calls"] += 1
                    return deepcopy(saved[3])
                if slot not in cache or not equal(cache[slot][:2], (op, args)):
                    cache[slot] = (op, args, infer(op, args, "shared_model_calls" if shared_request else "parent_selections"))
                return deepcopy(cache[slot][2])

            def local(frame, advance, parent_side):
                nonlocal candidate_answer
                if frame[0] in MODEL:
                    if parent_side:
                        return advance(original(frame, False))
                    if candidate_answer is None or not equal(candidate_answer[:2], frame[:2]):
                        candidate_answer = (*frame[:2], infer(frame[0], frame[1], "candidate_selections"))
                    return advance(candidate_answer[2])
                return frame

            while True:
                if "need_world" in (left[0], right[0]):
                    raise NeedWorld
                if left[0] != right[0] or not equal(left[1], right[1]):
                    break
                kind, args, _ = left
                if kind == "end":
                    result = {"status": "unchanged" if args.get("done") else "undetermined",
                              "first_change": None, "shared_checkpoints": shared}
                    if not args.get("done"):
                        result["shared_end"] = public_value(args)
                        if last_execution_error is not None:
                            result["last_execution_error"] = last_execution_error
                    return result
                observed = args
                if kind == "prepare":
                    value = (world.request(kind, **{**args, "experiment_name": f"jev_local_{task['task_id']}_{seed}"})
                             if world else inputs)
                elif kind in MODEL:
                    state = args.get("state", state)
                    value = original(left, True)
                elif kind in IO:
                    if world:
                        value = world.request(kind, **args)
                    else:
                        row = tools[ti] if ti < len(tools) else None
                        public = public_value(args)
                        if kind == "call":
                            public["arguments"].pop("raise_on_failure", None)
                        if not row or kind != row[1] or not equal(public, row[2]):
                            raise NeedWorld
                        ti += 1
                        value = row[3]
                        observed = public
                else:
                    value = None
                if matches_recording and kind != "prepare":
                    index, expected, recorded = next(prefix, (None, None, None))
                    matches_recording = kind == expected and equal(observed, recorded)
                shared += 1
                if kind == "execution_error":
                    last_execution_error = {"checkpoint": shared, **public_value(args)}
                if kind == "call":
                    last_call = (args, value)
                elif kind == "native_operation":
                    last_call = None
                elif kind in {"work_state", "native_observation", "native_effect"}:
                    entry = {"checkpoint": shared, "event": kind, "data": public_value(args)}
                    if matches_recording:
                        entry["recorded_line"] = index + 1
                    if kind == "work_state":
                        state = entry["data"]
                    if kind == "native_effect" and last_call:
                        call, reply = last_call
                        if call["app"] + "__" + call["api"] == args["tool"]:
                            entry["call_arguments"] = public_value(call["arguments"])
                            entry["call_arguments"].pop("raise_on_failure", None)
                            entry["call_succeeded"] = successful_public_response(reply)
                            entry["call_response"] = public_value(reply)
                        last_call = None
                    shared_records.append(entry)
                left, right = next_left(value), next_right(value)

            location = {"parent": left[0], "draft": right[0], "after_shared_checkpoints": shared}
            if left[0] in MODEL and mi < len(models) and equal(left[1], models[mi][2]):
                location["reference_line"] = models[mi][0] + 1
            divergent_requests = public_value([list(left[:2]), list(right[:2])])
            left = local(left, next_left, True)
            right = local(right, next_right, False)
            if "need_world" in (left[0], right[0]):
                raise NeedWorld
            old, new = effect(left), effect(right)
            result = {"first_change": location, "parent_step": [left[0], str(public_value(old))[:700]],
                      "draft_step": [right[0], str(public_value(new))[:700]]}
            parent_stopped = left[0] == "end" and not old.get("done")
            program_regression = (not parent_stopped and left[0] not in {"execution_error", "native_feedback"}
                                  and (right[0] == "execution_error" or right[0] == "end" and new.get("error")))
            if program_regression:
                result["program_verdict"] = "regression"
            if parent_stopped:
                status = "undetermined"
            elif program_regression and not defer_judgment:
                status = "regression"
            elif left[0] == right[0] and equal(old, new):
                status = "same_effect"
            else:
                evidence = public_value({"instruction": task["instruction"], "prior_state": state,
                                         "parent": [left[0], old], "draft": [right[0], new]})
                if shared_records:
                    evidence["shared_prefix"] = shared_prefix_summary(shared_records)
                if program_regression:
                    evidence["program_verdict"] = {
                        "status": "regression",
                        "reason": "The draft encountered an execution error at the first difference while the parent advanced.",
                    }
                if (defer_judgment and matches_recording and counts["shared_model_calls"] == 0
                        and location["parent"] == location["draft"] == "native_feedback"
                        and isinstance(old.get("reason"), str) and isinstance(new.get("reason"), str)):
                    index, event, recorded = next(prefix, (None, None, None))
                    if event == "native_feedback" and equal(old, recorded):
                        recovery = replay_recovery(prefix, {i: reply for i, _, _, reply in tape},
                                                   next_left, next_right, old["reason"], new["reason"], index)
                        evidence["recorded_recovery"] = recovery
                        result["recorded_recovery"] = recovery
                # Keep both effects visible even for long lists. Truncated evidence can be judged insufficient.
                view = {}
                for k, value in evidence.items():
                    if k in {"recorded_recovery", "shared_prefix"}:
                        view[k] = value
                        continue
                    rendered = json.dumps(value, ensure_ascii=False)
                    view[k] = rendered if len(rendered) <= 3000 else rendered[:2250] + " [omitted] " + rendered[-700:]
                request = {
                    "question": "At this step, does the draft preserve a valid way to advance the user's requirement?",
                    "options": ["Valid equivalent or alternative step", "The parent step is valid and the draft step violates the requirement",
                                "Insufficient local evidence to decide"],
                    "skill": "Use the public evidence, object identity, direction, arguments, units and effects. "
                             "Ignore cost and route differences. A step in a successful trace can itself be unnecessary. "
                             "Use the shared prefix to check what was already written or read before the divergence. "
                             "Source binding counts measure literal equality at the same row index. A renamed, "
                             "transformed or reordered value requires checking the requested transformation. "
                             "A requirement marked current may already have an executed effect. Check its receipts. "
                             "If the evidence is insufficient, choose the third option.", "thinking": "off"}
                if "recorded_recovery" in evidence:
                    request["skill"] += (
                        " The recovery replay uses recorded responses while public requests match. A subsequent "
                        "model request can differ in the rejection text in its diagnostic fields. Compare the "
                        "actual matched operation and complete receipt, or the stopping point if replay diverges. "
                        "This is evidence about availability of the recovery route."
                    )
                if program_regression:
                    request["skill"] += (
                        " Review the program's regression verdict at the identified step. Ground an equivalent "
                        "step in observed effects or a supported recovery at this checkpoint. A recorded terminal "
                        "execution error does not establish a continuation."
                    )
                # Only equivalent recorded prefixes can reuse evidence. The current draft still
                # executes both branches to obtain their actual first differing effects.
                if (prior_judgments is not None and matches_recording
                        and not (counts["shared_model_calls"] or counts["parent_selections"])):
                    basis = {"requests": divergent_requests, "evidence": evidence, "judge_request": request}
                    for draft, prior in prior_judgments():
                        if (prior["status"] in ("valid_alternative", "regression")
                                and equal(prior["first_change"], location) and equal(prior.get("judgment_basis"), basis)):
                            counts["reused_local_judgments"] += 1
                            return {**result, "status": prior["status"], "judgment_basis": basis,
                                    "judgment_from": prior.get("judgment_from", draft)}
                    result["judgment_basis"] = basis
                request = {**request, "state": json.dumps(view, ensure_ascii=False)}
                if defer_judgment:
                    pending = {"request": request, "evidence": evidence, "shared_records": shared_records}
                    return {**result, "status": "undetermined", "pending_judgment": pending}
                answer = infer("decide", request, "local_judgments")
                index = answer.get("index")
                if type(index) is not int or not 0 <= index < 3:
                    raise ValueError("Local Jev judgment returned an invalid option")
                status = ("valid_alternative", "regression", "undetermined")[index]
            return {"status": status, **result}

    try:
        result = compare({**task, "functions": functions})
    except NeedWorld:
        counts["live_world"] = True
        with open_world() as world:
            result = compare(task, world)
    return {**result, **counts}


def previous_judgments(out, spec, task):
    """Read earlier comparisons from this phase for the same parent and official trace."""
    draft = next((p for p in out.parents if re.fullmatch(r"draft_\d+", p.name)), None)
    if draft is None:
        return
    relative = out.relative_to(draft)
    reference = spec["references"][task]
    for number in range(int(draft.name[6:]) - 1, 0, -1):
        name = f"draft_{number}"
        previous = draft.parent / name / relative
        comparison = previous / "comparison.json"
        local = previous / task / "local.json"
        if not (comparison.is_file() and local.is_file()):
            continue
        old = read(comparison)
        if (old["directories"][0] != spec["directories"][0]
                or any(old[k] != spec[k] for k in ("archive", "returns"))
                or old.get("defer_judgment", False) != spec.get("defer_judgment", False)
                or not equal(old["references"].get(task), reference)):
            continue
        result = read(local)
        if result["task_id"] == task and result["seed"] == reference["seed"] and not result["live_world"]:
            if "judgment_basis" in result:
                yield name, result


def run_group(spec, out):
    archive = Path(spec["archive"])
    sys.path.insert(0, str(archive / "deployment/src"))
    config = read(archive / "deployment/connections.json")
    functions = read(archive / "offline/public_functions.json")
    tasks = [t for t in spec["references"] if not (out / t / "local.json").is_file()]
    ports = spec["ports"][:len(tasks)]
    if not ports:
        return
    with ThreadPoolExecutor(len(ports)) as pool:
        jobs = [pool.submit(run_lane, spec, out, archive, config, functions, port, tasks[i::len(ports)])
                for i, port in enumerate(ports)]
        for job in jobs:
            job.result()


def run_lane(spec, out, archive, config, functions, port, tasks):
    from jev_harness.transport import Worker
    from optimizer_sol import save

    with ExitStack() as stack:
        streams = [stack.enter_context(version_stream(Path(folder), archive, Path(spec["returns"])))
                   for folder in spec["directories"]]
        client = None
        expected_model = served_model = None

        def model(op, **args):
            nonlocal client, served_model
            if client is None:
                cfg = deepcopy(config["model_nodes"][spec["node"]])
                cfg["args"] += ["--attach-port", str(port)]
                client = Worker(cfg, out / f"local_model_{port}.stderr.log")
                stack.callback(client.close)
                served_model = client.request("info")["profile"]["model"]
            if served_model != expected_model:
                raise RuntimeError("Local replay needs the recorded online model")
            return client.request(op, **args)

        @contextmanager
        def world():
            worker = Worker(config["environment"], out / f"prefix_world_{port}.stderr.log")
            try:
                yield worker
            finally:
                worker.close()

        for task in tasks:
            row = spec["references"][task]
            result = out / task / "local.json"
            path = Path(row["folder"])
            record = read(path / "result.json")
            expected_model = row["conditions"][0]
            if (record["success"] is not True or record["task_id"] != task or record["seed"] != row["seed"]
                    or [record["execution_model"], record["execution_settings"]] != row["conditions"]):
                raise ValueError(f"Missing matching official success for {task}")
            events = [json.loads(line) for line in (path / "trace.jsonl").read_text(encoding="utf-8-sig").splitlines()]
            if events[0].get("task_id") != task or events[0].get("seed") != row["seed"]:
                raise ValueError(f"Trace does not match the recorded success for {task}")
            outcome = compare_case(streams, events, row["conditions"], functions, model, world,
                                   prior_judgments=lambda: previous_judgments(out, spec, task),
                                   defer_judgment=spec.get("defer_judgment", False))
            save(result, {"task_id": task, "seed": row["seed"], **outcome})


if __name__ == "__main__":
    source = Path(sys.argv[1])
    spec = read(source)
    sys.path.insert(0, str(Path(spec["archive"]) / "deployment/src"))
    from jev_harness.transport import WorkerError, WorkerUnavailable
    try:
        run_group(spec, source.parent)
    except (WorkerError, WorkerUnavailable) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
