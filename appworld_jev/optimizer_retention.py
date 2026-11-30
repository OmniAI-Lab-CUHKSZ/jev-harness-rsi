"""Compare two online versions at their first differing step on an observed training success."""

import json
import multiprocessing as mp
import re
import sys
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from optimizer_tools import read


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


def version_worker(pipe, directory, archive, returns):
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
    from semantic_harness import SemanticReceiptHarness

    while job := pipe.recv():
        task, seed, settings, recorded = job
        recorded_errors.clear()
        choice = None
        try:
            engine = SemanticReceiptHarness(Channel(), Channel(), **settings)
            if recorded:
                # Account setup is redacted from public recordings. The live prefix uses normal sessions.
                if type(engine).session_token is not NativeAssembly.session_token:
                    checkpoint("need_world", {"reason": "version supplies its own session handling"})
                engine.session_token = lambda app: "<session>"
            engine.run(task["task_id"], seed=seed, library=deepcopy(library), label="receipt_pilot_semantic")
            complete = {"done": engine.done}
        except AtEvaluation:
            complete = {"done": engine.done}
        except EndStep:
            complete = {"stopped": True}
        except Exception as exc:
            complete = {"error": f"{type(exc).__name__}: {exc}"}
        pipe.send(("end", complete, choice))


@contextmanager
def version_stream(directory, archive, returns):
    ctx = mp.get_context("spawn")
    main, child = ctx.Pipe()
    process = ctx.Process(target=version_worker, args=(child, directory, archive, returns), daemon=True)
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
    if prior_judgments is not None:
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
        prefix = iter(recorded_prefix)
        matches_recording = prior_judgments is not None and world is None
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
                    status = "unchanged" if args.get("done") else "undetermined"
                    return {"status": status, "first_change": None, "shared_checkpoints": shared}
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
                    _, expected, recorded = next(prefix, (None, None, None))
                    matches_recording = kind == expected and equal(observed, recorded)
                shared += 1
                left, right = next_left(value), next_right(value)

            location = {"parent": left[0], "draft": right[0], "after_shared_checkpoints": shared}
            if left[0] in MODEL and mi < len(models) and equal(left[1], models[mi][2]):
                location["reference_line"] = models[mi][0] + 1
            divergent_requests = public_value([list(left[:2]), list(right[:2])])
            state = left[1].get("state", state)
            left = local(left, next_left, True)
            right = local(right, next_right, False)
            if "need_world" in (left[0], right[0]):
                raise NeedWorld
            old, new = effect(left), effect(right)
            result = {"first_change": location, "parent_step": [left[0], str(public_value(old))[:700]],
                      "draft_step": [right[0], str(public_value(new))[:700]]}
            if left[0] == "end" and not old.get("done"):
                status = "undetermined"
            elif (right[0] == "execution_error" or right[0] == "end" and new.get("error")) and left[0] not in {
                    "execution_error", "native_feedback"}:
                status = "regression"
            elif left[0] == right[0] and equal(old, new):
                status = "same_effect"
            else:
                evidence = public_value({"instruction": task["instruction"], "prior_state": state,
                                         "parent": [left[0], old], "draft": [right[0], new]})
                # Keep both effects visible even for long lists. Truncated evidence can be judged insufficient.
                view = {}
                for k, value in evidence.items():
                    rendered = json.dumps(value, ensure_ascii=False)
                    view[k] = rendered if len(rendered) <= 3000 else rendered[:2250] + " [omitted] " + rendered[-700:]
                request = {
                    "question": "At this step, does the draft preserve a valid way to advance the user's requirement?",
                    "options": ["Valid equivalent or alternative step", "The parent step is valid and the draft step violates the requirement",
                                "Insufficient local evidence to decide"],
                    "skill": "Use the public evidence, object identity, direction, arguments, units and effects. "
                             "Ignore cost and route differences. A step in a successful trace can itself be unnecessary. "
                             "If the evidence is insufficient, choose the third option.", "thinking": "off"}
                # Only equivalent recorded prefixes can reuse evidence. The current draft still
                # executes both branches to obtain their actual first differing effects.
                if matches_recording and not (counts["shared_model_calls"] or counts["parent_selections"]):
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
                    return {**result, "status": "undetermined", "pending_judgment": {"request": request,
                                                                                    "evidence": evidence}}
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
