"""Compare key sets projected from complete public AppWorld receipts."""

from itertools import product
import json
from operator import ge, gt, le, lt

from optimizer_evidence import ExecutionEvidence, field_at
from optimizer_retention import equal


COMPARISONS = {"ge": ge, "gt": gt, "le": le, "lt": lt}


def scalar(value):
    return type(value) in (str, int, float, bool)


def valid_filter(value):
    return scalar(value) or (isinstance(value, dict) and bool(value) and
                             all(k in COMPARISONS and scalar(v) for k, v in value.items()))


def valid_consumer(selector):
    if isinstance(selector, str):
        return bool(selector)
    if not isinstance(selector, dict) or set(selector) - {"program", "args", "input", "occurrence"}:
        return False
    name, args = selector.get("program"), selector.get("args", {})
    return (isinstance(args, dict) and (name is not None or bool(args)) and
            (name is None or isinstance(name, str) and bool(name)) and
            selector.get("input", "ref") in ("ref", "other") and
            type(selector.get("occurrence", 1)) is int and selector.get("occurrence", 1) > 0)


def validate_coverage(spec, *, program_names=()):
    if not isinstance(spec, dict) or set(spec) - {"expected", "actual", "intersect", "relation", "parent_at"}:
        raise ValueError("Use coverage expected, actual, intersect, relation and parent_at")
    relation = spec.get("relation", "equal")
    if relation not in ("equal", "covers", "nonempty_subset", "ordered_equal"):
        raise ValueError("Use equal, covers, nonempty_subset or ordered_equal")
    if "parent_at" in spec and (type(spec["parent_at"]) is not int or spec["parent_at"] < 1):
        raise ValueError("parent_at must be a cited parent trace line")
    normalized = dict(spec)
    widths = set()
    consumers = set()
    for side in ("expected", "actual", "intersect"):
        selectors = spec.get(side, [] if side == "intersect" else None)
        if not isinstance(selectors, list) or (not selectors and side != "intersect"):
            raise ValueError(f"Coverage needs receipt selectors for {side}")
        normalized_selectors = []
        for item in selectors:
            if not isinstance(item, dict) or set(item) - {
                    "source", "keys", "occurrence", "where", "fields", "used_by", "order", "limit"}:
                raise ValueError("Use source, keys, occurrence, where, fields, used_by, order and limit on a receipt selector")
            source = item.get("source")
            if isinstance(source, str) and "__" not in source and ":" not in source and source in program_names:
                source = "program:" + source
                item = {**item, "source": source}
            if source is None:
                if "used_by" not in item:
                    raise ValueError("Select the receipt by its source or consuming program")
            elif not isinstance(source, str) or not (source.startswith("program:") or "__" in source):
                raise ValueError("Name the receipt's official tool or program:NAME source")
            keys, fields, where = item.get("keys"), item.get("fields", []), item.get("where", {})
            if (not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys)
                    or not isinstance(fields, list) or not all(isinstance(k, str) and k for k in fields)
                    or not isinstance(where, dict) or not all(isinstance(k, str) and k and
                        valid_filter(v) for k, v in where.items())):
                raise ValueError("Give projected keys, optional required fields and scalar filters or bounds")
            widths.add(len(keys))
            if side == "actual" and ("order" in item or "limit" in item or
                                     relation == "ordered_equal" and (where or fields)):
                raise ValueError("Compare actual ordered values as recorded, without sorting, limiting or filtering")
            occurrence = item.get("occurrence", 1)
            if occurrence != "all" and (type(occurrence) is not int or occurrence < 1):
                raise ValueError("Receipt occurrence must be a positive integer or all")
            if "order" in item:
                order = item["order"]
                if (not isinstance(order, dict) or set(order) - {"field", "descending"} or
                        not isinstance(order.get("field"), str) or not order["field"] or
                        type(order.get("descending", False)) is not bool):
                    raise ValueError("order uses a scalar field and optional descending")
            if "limit" in item and (type(item["limit"]) is not int or item["limit"] <= 0):
                raise ValueError("limit must be a positive integer")
            if "used_by" in item and (side != "actual" or "occurrence" in item or not valid_consumer(item["used_by"])):
                raise ValueError("used_by selects a consuming program by name and optional arguments")
            if "used_by" in item:
                selector = item["used_by"]
                if isinstance(selector, str):
                    selector = {"program": selector, "occurrence": 1}
                consumers.add(json.dumps({k: v for k, v in selector.items() if k != "input"}, sort_keys=True))
            normalized_selectors.append(item)
        if side in spec:
            normalized[side] = normalized_selectors
    if len(widths) != 1:
        raise ValueError("Both sides must project the same number of keys")
    if len(consumers) > 1:
        raise ValueError("Use a separate coverage check for each consuming program")
    return normalized


def selected_receipts(spec, receipts, evidence, checkpoint, use, through):
    source = spec.get("source")
    matches = [(n, e) for n, e in receipts if source is None or e["source"] == source]
    if "used_by" in spec:
        if checkpoint.get("event") == "jev_choice" and checkpoint.get("stage") == "program_source":
            ref = checkpoint.get("label", "").partition(" — ")[0]
        else:
            if use is None:
                return []
            through, event = use
            selector = spec["used_by"]
            slot = selector.get("input", "ref") if isinstance(selector, dict) else "ref"
            ref = event["arguments"].get(slot)
        picked = evidence.receipt_before(ref, through)
        return [picked] if picked and (source is None or picked[1]["source"] == source) else []
    occurrence = spec.get("occurrence", 1)
    return matches if occurrence == "all" else matches[occurrence - 1:occurrence]


def matches_filter(value, expected):
    if value is None:
        raise ValueError("a filter field is missing")
    if not isinstance(expected, dict):
        return equal(value, expected)
    return all(COMPARISONS[op](value, bound) for op, bound in expected.items())


def projected_keys(spec, receipts):
    rows = []
    filters = spec.get("where", {})
    for _, receipt in receipts:
        if receipt.get("complete") is not True:
            raise ValueError("receipt is incomplete")
        value = receipt.get("value")
        if value is None:
            raise ValueError("receipt has no recorded value")
        rows.extend(row for row in (value if isinstance(value, list) else [value])
                    if all(matches_filter(field_at(row, key), condition) for key, condition in filters.items()))
    if order := spec.get("order"):
        field = order["field"]
        if not all(scalar(field_at(row, field)) for row in rows):
            raise ValueError("an ordering field is missing or non-scalar")
        rows.sort(key=lambda row: field_at(row, field), reverse=order.get("descending", False))
    result = []
    for row in rows[:spec.get("limit")]:
        if any(field_at(row, field) in (None, "", [], {}) for field in spec.get("fields", [])):
            continue
        values = [field_at(row, key) for key in spec["keys"]]
        if sum(isinstance(v, list) for v in values) > 1:
            raise ValueError("a row has more than one list-valued key")
        columns = [v if isinstance(v, list) else [v] for v in values]
        for key in product(*columns):
            if any(not scalar(v) or v == "" for v in key):
                raise ValueError("a projected key is missing or has unsupported shape")
            result.append(json.dumps(key, ensure_ascii=False))
    return result


def receipt_keys(selectors, receipts, evidence, checkpoint, use, through):
    keys, selected = [], []
    for selector in selectors:
        matches = selected_receipts(selector, receipts, evidence, checkpoint, use, through)
        source = selector.get("source") or "the recorded input of the selected operation"
        if not matches:
            return None, selected, f"no observed receipt from {source}"
        try:
            keys.extend(projected_keys(selector, matches))
        except (ValueError, TypeError) as error:
            return None, selected + matches, f"{source}: {error}"
        selected.extend(matches)
    return keys, selected, None


def references(receipts):
    return [{"ref": e["ref"], "source": e["source"], "line": n} for n, e in receipts[:8]]


def check_coverage(spec, events, finding=None, *, evidence=None):
    evidence = evidence if evidence is not None else ExecutionEvidence(events)
    report = {"kind": "coverage", "relation": spec.get("relation", "equal")}
    line = spec.get("parent_at") if finding else None
    checkpoint = {}
    if line is not None:
        checkpoint = evidence.events.get(line, {})
        if not checkpoint or not finding["start"] <= line <= finding["end"]:
            return {**report, "passed": None, "reason": "parent_at is outside the cited finding"}
    consumer = next((selector["used_by"] for selector in spec["actual"] if "used_by" in selector), None)
    source_choice = checkpoint.get("event") == "jev_choice" and checkpoint.get("stage") == "program_source"
    use = evidence.consumer(consumer, through=line, anchor=line) if consumer and not source_choice else None
    through = use[0] if use else line
    prefix = [(n, e) for n, e in evidence.events.items() if through is None or n <= through]
    receipts = [(n, e) for n, e in evidence.receipts if through is None or n <= through]
    expected, inputs, issue = receipt_keys(spec["expected"], receipts, evidence, checkpoint, use, through)
    if issue:
        return {**report, "passed": None, "reason": issue, "inputs": references(inputs)}
    if spec.get("intersect"):
        restrict, refs, issue = receipt_keys(spec["intersect"], receipts, evidence, checkpoint, use, through)
        inputs.extend(refs)
        if issue:
            return {**report, "passed": None, "reason": issue, "inputs": references(inputs)}
        allowed = set(restrict)
        expected = [key for key in expected if key in allowed]
    actual, outputs, issue = receipt_keys(spec["actual"], receipts, evidence, checkpoint, use, through)
    relation = report["relation"]
    ordered = relation == "ordered_equal"
    expected_set = set(expected)
    report.update(inputs=references(inputs), outputs=references(outputs),
                  expected_keys=len(expected) if ordered else len(expected_set))
    if use:
        report["consumer"] = {"line": use[0], "program": use[1]["program"], "arguments": use[1]["arguments"]}
    # A failed attempt at the cited site can demonstrate an absent parent result.
    repeated_read = checkpoint.get("event") == "native_observation" and checkpoint.get("complete") is True and any(
        n < line and e["source"] == checkpoint["source"] and equal(e["value"], checkpoint["value"])
        for n, e in inputs)
    if issue:
        error_line = None
        if line is not None and not outputs:
            last_input = max(n for n, _ in inputs)
            error_line = next((n for n, e in reversed(prefix) if n > last_input and n >= finding["start"]
                               and ((e["event"] == "native_feedback" and e.get("reason") in (
                                   "Unknown observation field", "Missing field in the selected scope")) or
                                    (e["event"] == "jev_choice" and e.get("selected") == "gap" and
                                     e.get("stage") in {"program_result", "binding"}))), None)
        visible_absence = (not outputs and (repeated_read or error_line is not None) and expected
                           and not any(e["event"] == "tool_batch" for _, e in prefix))
        if visible_absence:
            witness = error_line if error_line is not None else line
            return {**report, "passed": False, "operation_line": witness,
                    "problems": [{"line": witness, "error": issue}], "missing_keys": report["expected_keys"], "extra_keys": 0}
        return {**report, "passed": None, "reason": issue}
    actual_set = set(actual)
    missing, extra = expected_set - actual_set, actual_set - expected_set
    if relation == "covers":
        passed = not missing
    elif relation == "nonempty_subset":
        passed = bool(actual) and not extra
    elif ordered:
        passed = expected == actual
    else:
        passed = not missing and not extra
    witness = use[0] if use else max(n for n, _ in outputs)
    if repeated_read or (checkpoint.get("event") == "native_observation" and witness == line) or (
            source_choice and consumer):
        witness = line
    if ordered and not passed:
        first = next((i for i, (a, b) in enumerate(zip(expected, actual), 1) if a != b),
                     min(len(expected), len(actual)) + 1)
        report["first_different_position"] = first
    return {**report, "passed": passed, "operation_line": witness, "observed_keys": len(actual) if ordered else len(actual_set),
            "missing_keys": len(missing), "extra_keys": len(extra),
            "problems": [] if passed else [{"line": witness, "error": "receipt key relation failed"}]}
