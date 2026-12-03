"""Index observed operations and the public receipts they actually use."""

from collections import deque
import json
import re

from optimizer_retention import equal
from optimizer_tools import compact_value, public_event


def no_official_call(event):
    response = event.get("response", {})
    return response.get("api_calls") == 0 or response.get("value", response.get("output")) == "Task API budget exhausted"


def public_operations(events):
    operations = {}
    current = None
    for line, event in events:
        tag = event["event"]
        if tag == "native_operation":
            current = {"tool": event["tool"], "start": line, "sources": event.get("sources", {}),
                       "calls": [], "receipt": None, "effects": []}
        elif tag == "api" and event.get("node") != "session":
            name = event["app"] + "__" + event["api"]
            if current is None or current["tool"] != name:
                current = {"tool": name, "start": line, "sources": {}, "calls": [], "receipt": None, "effects": []}
            if not current["calls"]:
                operations.setdefault(name, []).append(current)
            current["calls"].append((line, event))
        elif tag == "native_observation" and current and event["source"] == current["tool"]:
            current["receipt"] = (line, event)
            current = None
        elif tag == "native_effect" and current and event["tool"] == current["tool"]:
            current["effects"].append((line, event))
    return operations


def base_ref(value):
    return re.split(r"[.\[]", value, maxsplit=1)[0] if isinstance(value, str) else None


def program_refs(arguments):
    refs = arguments.get("refs", [])
    return [arguments.get("ref"), arguments.get("other"), *(refs if isinstance(refs, list) else [])]


def field_at(row, path):
    for part in path.split(".") if path else ():
        if not isinstance(row, dict) or part not in row:
            return None
        row = row[part]
    return row


def argument_paths(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for child in value:
            yield from argument_paths(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from argument_paths(child)


def numeric_order(records, columns):
    facts = {}
    for field in columns:
        values = [field_at(row, field) for row in records]
        if len(values) > 1 and all(type(value) in (int, float) for value in values):
            increases = next((i for i, (a, b) in enumerate(zip(values, values[1:]), 2) if a < b), None)
            decreases = next((i for i, (a, b) in enumerate(zip(values, values[1:]), 2) if a > b), None)
            facts[field] = {"nonincreasing": increases is None, "first_increase_at_row": increases,
                            "nondecreasing": decreases is None, "first_decrease_at_row": decreases}
    return facts


CONTROL_EVENTS = {"jev_choice", "handoff", "native_generated_binding"}
STEP_FIELDS = {"event", "stage", "goal", "selected", "option_count", "label", "tool", "reason", "failed"}


def scalar_list_counts(rows, fields):
    counts = {}
    for field in fields:
        lists = [field_at(row, field) for row in rows]
        if not lists or not all(isinstance(value, list) for value in lists):
            continue
        items = [item for value in lists for item in value]
        if all(type(item) in (str, int, float, bool) for item in items):
            counts[field] = {"entries": len(items),
                             "distinct_entries": len({json.dumps(item) for item in items})}
    return counts


def public_step(kind, data, response=None):
    """Summarize a replay checkpoint without prompts, generated code or session inputs."""
    step = {"event": kind}
    for key in ("stage", "goal", "selected", "option_count", "label", "tool", "reason",
                "source", "ref", "complete", "program", "count", "done", "error"):
        if key in data:
            step[key] = compact_value(data[key], 360)
    if kind == "decide":
        options = data.get("options") or []
        step["option_count"] = len(options)
        step["question"] = compact_value(data.get("question"), 240)
        step["options"] = compact_value(options, 420)
    if kind == "call":
        step["tool"] = data["app"] + "__" + data["api"]
        step["arguments"] = compact_value(data.get("arguments", {}), 400)
    if response is not None and kind in {"decide", "generate"}:
        step["failed"] = bool(response.get("error"))
        if step["failed"]:
            step["error"] = compact_value(response["error"], 360)
    return step


class ExecutionEvidence:
    def __init__(self, events):
        events = tuple(events)
        self.events = dict(events)
        self.receipts = [(n, e) for n, e in events if e["event"] == "native_observation"]
        self.by_ref = {e["ref"]: (n, e) for n, e in self.receipts}
        self.programs = [(n, e) for n, e in events if e["event"] == "program_run"]
        self.producers = {e["output"]: n for n, e in self.programs if e.get("output")}
        self.hidden_calls = any(e["event"] == "tool_batch" for _, e in events)
        self.tools = public_operations(events)
        self.api_sites = {}
        self.consumers = {}
        for line, program in self.programs:
            args = program["arguments"]
            self.record_uses(program_refs(args), {"line": line, "program": program["program"],
                                                  "arguments": compact_value(args, 140)})
        for attempts in self.tools.values():
            for op in attempts:
                for n, _ in op["calls"] + op["effects"] + ([op["receipt"]] if op["receipt"] else []):
                    self.api_sites[n] = op
                self.api_sites[op["start"]] = op
                self.record_uses(op["sources"], {"line": op["start"], "tool": op["tool"]})

    def record_uses(self, refs, site):
        for ref in dict.fromkeys(base_ref(ref) for ref in refs):
            if ref:
                self.consumers.setdefault(ref, []).append(site)

    def site(self, line):
        """A receipt/end marker and its producing operation identify the same observed site."""
        event = self.events.get(line, {})
        if event.get("event") == "native_observation" and event["ref"] in self.producers:
            return self.producers[event["ref"]]
        if line in self.api_sites:
            return self.api_sites[line]["start"]
        return line

    def signature(self, line):
        event = self.events.get(self.site(line), {})
        if line in self.api_sites:
            return ("tool", self.api_sites[line]["tool"])
        if event.get("event") == "program_run":
            return ("program", event["program"], event["arguments"].get("op"))
        return None

    def receipt_witness(self, line):
        """Resolve an operation start to its executed, complete receipt if available."""
        operation = self.api_sites.get(line)
        if (not operation or operation["start"] != line or not operation["calls"]
                or any(no_official_call(call) for _, call in operation["calls"])):
            return None
        receipt = operation["receipt"]
        if (not receipt or receipt[1].get("complete") is not True
                or receipt[0] <= operation["calls"][-1][0]):
            return None
        return receipt[0]

    def matching_call(self, checkpoint):
        """Locate an actual call with the pending request's public binding."""
        arguments = checkpoint.get("arguments")
        if checkpoint.get("event") != "call" or not isinstance(arguments, dict):
            return None
        arguments = {k: v for k, v in arguments.items() if k != "raise_on_failure"}
        matches = [line for op in self.tools.get(checkpoint.get("tool"), ()) for line, call in op["calls"]
                   if equal(call["arguments"], arguments) and not no_official_call(call)]
        return matches[0] if len(matches) == 1 else None

    def cites_unexecuted_call(self, line):
        event = self.events.get(line, {})
        if event.get("event") == "api":
            return no_official_call(event)
        operation = self.api_sites.get(line)
        if not operation:
            return False
        calls = [call for n, call in operation["calls"] if n < line]
        if event.get("event") == "native_effect":
            return bool(calls) and no_official_call(calls[-1])
        return event.get("event") == "native_observation" and any(no_official_call(call) for call in calls)

    def receipt_before(self, ref, line):
        receipt = self.by_ref.get(base_ref(ref))
        return receipt if receipt and receipt[0] < line else None

    def consumer(self, selector, through=None, anchor=None):
        selector = {"program": selector, "occurrence": 1} if isinstance(selector, str) else selector
        name, args = selector.get("program"), selector.get("args", {})
        matches = [(n, e) for n, e in self.programs if (through is None or n <= through)
                   and (name is None or e["program"] == name)
                   and all(k in e["arguments"] and equal(e["arguments"][k], v) for k, v in args.items())]
        if anchor is not None:
            exact = next((entry for entry in matches if entry[0] == anchor), None)
            if exact:
                return exact
        occurrence = selector.get("occurrence")
        if occurrence is not None:
            return matches[occurrence - 1] if occurrence <= len(matches) else None
        return matches[0] if len(matches) == 1 else None

    def describe(self, line, keywords):
        site = self.site(line)
        event = self.events.get(site, {})
        if event.get("event") == "program_run":
            args = event["arguments"]
            bound_fields = set(argument_paths(args))
            refs = program_refs(args)
            output = self.by_ref.get(event.get("output"))
            if output:
                refs += list(output[1].get("sources", {}))
            return {"line": site, "program": event["program"], "arguments": compact_value(args, 360), "goal": event.get("goal"),
                    "inputs": self.describe_refs(refs, site, keywords, bound_fields),
                    "output": self.describe_receipt(output, keywords, bound_fields)
                    if output and output[0] <= site else None}
        if line in self.api_sites:
            op = self.api_sites[line]
            result = {"line": site, "tool": op["tool"], "calls": len(op["calls"]),
                      "inputs": self.describe_refs(op["sources"], site, keywords)}
            samples = op["calls"] if len(op["calls"]) <= 3 else [*op["calls"][:2], op["calls"][-1]]
            selected = next(((n, call) for n, call in op["calls"] if n == line), None)
            if selected and selected not in samples:
                samples = sorted([*samples, selected], key=lambda item: item[0])
            result["observed_calls"] = [{"line": n, "args": compact_value(call["arguments"], 260),
                                         "done": call["response"].get("done"),
                                         **{k: call["response"][k] for k in ("api_calls", "api_budget_hit") if k in call["response"]},
                                         "response": compact_value(call["response"].get(
                                             "value", call["response"].get("output")), 240)} for n, call in samples]
            if op["receipt"]:
                result["output"] = self.describe_receipt(op["receipt"], keywords)
            if op["effects"]:
                result["effects"] = [{"line": n, "effect": compact_value(effect["effect"], 280)}
                                     for n, effect in op["effects"][:5]]
            return result
        if event.get("event") == "native_observation":
            return self.describe_receipt((site, event), keywords)
        public = public_event(event) if event else None
        return {"line": site, "event": compact_value(public or event, 530)}

    def describe_refs(self, refs, before, keywords, bound_fields=()):
        pending = deque(ref for value in refs if (ref := base_ref(value)))
        seen, records = set(), []
        while pending and len(records) < 4:
            ref = pending.popleft()
            if ref in seen:
                continue
            seen.add(ref)
            if receipt := self.receipt_before(ref, before):
                records.append(self.describe_receipt(receipt, keywords, bound_fields))
                pending.extend(base_ref(source) for source in receipt[1].get("sources", {}))
        return records

    def describe_receipt(self, receipt, keywords, bound_fields=()):
        line, event = receipt
        value = event.get("value")
        result = {"line": line, "ref": event["ref"], "source": event["source"], "complete": event.get("complete"),
                  "scope": compact_value(event.get("scope"), 160), "input_refs": list(event.get("sources", {}))[:12]}
        if used := self.consumers.get(event["ref"]):
            result["observed_uses"] = sorted(used, key=lambda item: item["line"])[:3]
        if not isinstance(value, list):
            return {**result, "value": compact_value(value, 320)}
        indices = list(range(len(value))) if len(value) <= 10 else [*range(7), *range(len(value) - 3, len(value))]
        records = [value[i] for i in indices]
        if records and all(isinstance(row, dict) for row in records):
            keys = list(dict.fromkeys(key for row in records for key in row))
            bound = sorted(path for path in bound_fields if any(field_at(row, path) is not None for row in records))
            keys.sort(key=lambda key: (key.lower() in keywords, key == "id" or key.endswith("_id"),
                                       key in ("name", "title", "path", "value")), reverse=True)
            projected = list(dict.fromkeys([*bound, *keys]))[:max(4, min(len(bound), 8))]
            records = [{key: compact_value(field_at(row, key), 90) for key in projected} for row in records]
            result["projected_fields"] = projected
            if event.get("complete") is True:
                if order := numeric_order(value, [key for key in projected if key in bound]):
                    result["measured_numeric_order"] = order
                if counts := scalar_list_counts(value, projected):
                    result["scalar_list_counts"] = counts
        else:
            records = [compact_value(row, 110) for row in records]
        return {**result, "row_count": len(value), "observed_rows_in_order": records,
                "omitted_rows": len(value) - len(records), **({"row_indices": indices} if len(value) > len(records) else {})}
