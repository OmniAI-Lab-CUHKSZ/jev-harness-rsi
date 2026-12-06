"""Run one ordinary online decision with a fresh goal and explicitly supplied public receipts."""

from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_choice import AdaptiveChoice, review_settings
from optimizer_tools import read


def decide_from_receipts(model, task, instruction, observations, functions, library, settings):
    from jev_harness.runtime import Trace
    from semantic_harness import SemanticReceiptHarness

    result = {"context": "fresh goal with supplied receipts", "official_score": None}

    class DecisionObserved(BaseException):
        """The selected effect or handoff has been observed."""

    class NoWorld:
        def request(self, op, **kwargs):
            result.update(outcome="requires_world", requested_operation=op)
            raise DecisionObserved

    class DecisionTrace(Trace):
        def add(self, tag, **fields):
            event = super().add(tag, **fields)
            if tag == "program_run":
                obs = engine.observed[-1]
                result.update(outcome="executed_program", selected_binding=fields["arguments"],
                              selected_program=fields["program"], selected_output=obs.data,
                              complete=obs.complete)
                raise DecisionObserved
            return event

    class ProbeHarness(AdaptiveChoice, SemanticReceiptHarness):
        def initialize_native(self, native_library):
            super().initialize_native(native_library)
            self.observed = list(observations)

        def choose_action(self, *args, **kwargs):
            if "selected_action" in result:
                result["outcome"] = "next_decision"
                raise DecisionObserved
            selected, table = super().choose_action(*args, **kwargs)
            result["selected_action"] = selected.kind if selected else "handoff"
            if selected:
                result["selected_label"] = selected.label
            return selected, table

        def perform(self, name, batch, label, sources):
            result.update(outcome="bound_official_call", selected_tool=name, selected_arguments=batch,
                          label=label, sources=sources, dispatched=False)
            raise DecisionObserved

        def local(self, name, reason):
            result.update(outcome="requested_generation", selected_tool=name, reason=reason)
            raise DecisionObserved

        def _model(self, operation, **request):
            if operation == "generate":
                result.update(outcome="requested_generation", purpose=request.get("purpose"))
                raise DecisionObserved
            return super()._model(operation, **request)

    engine = ProbeHarness(model, NoWorld(), **settings)
    engine.trace = DecisionTrace()
    engine.prepare_options()
    engine.seed, engine.done = task["seed"], False
    public_task = {k: task[k] for k in ("task_id", "datetime", "supervisor") if k in task}
    engine.context = {"task": {**public_task, "instruction": instruction, "functions": functions},
                      "vars": {}, "generated": {}, "history": []}
    try:
        engine.execute_task(library)
    except DecisionObserved:
        pass
    calls = [e for e in engine.trace.events if e["event"] == "model"]
    result["model_calls"] = len(calls)
    result["tokens"] = sum(sum(e["response"].get(k, 0) for k in ("input_tokens", "output_tokens", "readout_tokens"))
                           for e in calls)
    result["choices"] = [{**{k: e["request"][k] for k in ("question", "options", "state", "skill")
                             if k in e["request"]}, "index": e["response"].get("index")}
                         for e in calls if e["operation"] == "decide"]
    result["feedback"] = [e["reason"] for e in engine.trace.events if e["event"] == "native_feedback" and "reason" in e]
    return result


def live_decision(archive, service, task, instruction, observations, library, *, execution_settings):
    from jev_harness.transport import Worker

    node, port = service
    cfg = read(archive / "deployment/connections.json")["model_nodes"][node]
    cfg["args"] = [*cfg["args"], "--attach-port", str(port)]
    configured = read(archive / "configuration.json")["execution"]
    settings = {k: configured[k] for k in ("max_calls", "output_budget", "generation_tokens", "api_budget",
                "timeout_seconds", "thinking_budget", "generation_thinking", "history_chars") if k in configured}
    settings.update(review_settings(execution_settings))
    functions = read(archive / "offline/public_functions.json")
    with TemporaryDirectory(prefix="appworld-jev-choice-") as tmp:
        worker = Worker(cfg, Path(tmp) / "model.stderr.log")
        try:
            profile = worker.request("info")["profile"]["model"]
            return {"model": profile, **decide_from_receipts(
                worker, task, instruction, observations, functions, library, settings)}
        finally:
            worker.close()
