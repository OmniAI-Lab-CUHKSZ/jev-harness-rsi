"""Reuse historical inference only while a fresh simulator follows the recorded prefix."""

import json
from copy import deepcopy

from optimizer_retention import equal


OBSERVED = {"api", "api_action", "tool_batch", "native_operation", "native_effect", "native_observation",
            "program_bound", "program_run", "work_state", "semantic_menu", "jev_choice", "handoff",
            "native_feedback", "execution_error", "native_generated_binding", "native_discovery"}


class ModelUsage:
    """Measure complete online requests, including the original charge of an identical replayed prefix."""
    def __init__(self, worker):
        self.worker = worker
        self.tokens = self.decisions = self.generations = 0

    def request(self, operation, **kwargs):
        response = self.worker.request(operation, **kwargs)
        self.tokens += response["input_tokens"] + response["output_tokens"]
        if operation == "decide":
            self.tokens += response.get("readout_tokens", 0)
            self.decisions += 1
        elif operation == "generate":
            self.generations += 1
        return response


class OfficialScore:
    def __init__(self, worker):
        self.worker, self.success = worker, None

    def request(self, operation, **kwargs):
        response = self.worker.request(operation, **kwargs)
        if operation == "evaluate":
            self.success = response["success"]
        return response


class PrefixModel:
    def __init__(self, live, trace_path):
        self.live = live
        with trace_path.open(encoding="utf-8-sig") as stream:
            self.history = [e for line in stream if (e := json.loads(line))["event"] in OBSERVED | {"model"}]
        self.index = self.seen = self.reused = self.fresh = 0
        self.reused_tokens = 0
        self.change = None

    def observe(self, events):
        for i in range(self.seen, len(events)):
            event = events[i]
            if event["event"] in OBSERVED and self.change is None:
                if self.index >= len(self.history) or not equal(event, self.history[self.index]):
                    self.change = f"changed {event['event']} at trace line {i + 1}"
                else:
                    self.index += 1
        self.seen = len(events)

    def request(self, operation, **values):
        self.observe(self.executor.trace.events)
        if self.change is None:
            old = self.history[self.index] if self.index < len(self.history) else {}
            if old.get("event") == "model" and old["operation"] == operation:
                recorded, response = old["request"], old["response"]
                if operation == "decide" and response.get("thinking_used"):
                    # The runtime annotates the recorded request after the worker has returned.
                    from jev_harness.trace_comparison import recorded_requests

                    _, _, recorded, _ = next(recorded_requests([old]))
                if equal(recorded, values) and "error" not in response:
                    self.index += 1
                    self.reused += 1
                    self.reused_tokens += response.get("input_tokens", 0) + response.get("output_tokens", 0)
                    if operation == "decide":
                        self.reused_tokens += response.get("readout_tokens", 0)
                    return deepcopy(response)
            self.change = f"changed {operation} request at trace line {len(self.executor.trace.events) + 1}"
        self.fresh += 1
        return self.live.request(operation, **values)

    def summary(self):
        self.observe(self.executor.trace.events)
        if self.change is None and self.index != len(self.history):
            self.change = "candidate finished before the recorded prefix"
        return {"reused_model_calls": self.reused, "live_model_calls": self.fresh,
                "reused_model_tokens": self.reused_tokens, "first_change": self.change}
