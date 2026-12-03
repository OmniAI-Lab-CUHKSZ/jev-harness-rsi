"""Pure operations over public evidence. No task IDs, API calls or model calls."""

import json
import re
from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal


def fields(row, prefix=""):
    if isinstance(row, dict):
        for name, value in row.items():
            path = prefix + "." + name if prefix else name
            if isinstance(value, dict):
                yield from fields(value, path)
            else:
                yield path, value


def get(row, path):
    for name in path.split("."):
        if not isinstance(row, dict) or name not in row:
            return None
        row = row[name]
    return row


def money_mentions(text):
    result = []
    pattern = r"(?<![\w.])(?:\$|USD\s*)\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)(?!\d|[.,]\d)"
    for m in re.finditer(pattern, text, re.IGNORECASE):
        value = Decimal(m[1].replace(",", ""))
        result.append(
            {
                "amount": int(value) if value == value.to_integral_value() else float(value),
                "span": list(m.span()),
                "quote": text[max(0, m.start() - 45) : m.end() + 45],
            }
        )
    return result


def calendar_window(text, clock):
    today = date.fromisoformat(str(clock)[:10])
    t = text.casefold()
    start = end = None
    if re.search(r"\blast (\d+) days?\b", t):
        n = int(re.search(r"\blast (\d+) days?\b", t)[1])
        start = today - timedelta(days=max(0, n - 1))
        end = today
    elif "yesterday" in t:
        start = end = today - timedelta(days=1)
    elif re.search(r"\b(today|tonight)\b", t):
        start = end = today
    elif re.search(r"\b(this|current|last|previous)(?: calendar)? month\b", t):
        mid = (
            today.replace(day=1) - timedelta(days=1) if re.search(r"\b(last|previous) month", t) else today
        )
        start = mid.replace(day=1)
        end = mid.replace(day=monthrange(mid.year, mid.month)[1])
    elif re.search(r"\b(?:this|current)(?:(?: calendar)? year)?\s+(?:or|and)\s+(?:last|previous)(?: calendar)? year\b", t):
        start = date(today.year - 1, 1, 1)
        end = date(today.year, 12, 31)
    elif re.search(r"\b(this|current|ongoing|last|previous)(?: calendar)? year\b", t):
        year = today.year - int(bool(re.search(r"\b(last|previous) year\b", t)))
        start = date(year, 1, 1)
        end = date(year, 12, 31)
    if start is None:
        return None
    if "so far" in t or "until today" in t:
        end = min(today, end)
    return {"start": start.isoformat(), "end": end.isoformat()}


def identity(value):
    return value.strip().casefold() if isinstance(value, str) else value


def identity_keys(rows, field):
    values = [get(row, field) for row in rows]
    if any(type(v) is not int and not (isinstance(v, str) and v.strip()) for v in values):
        raise ValueError("Absence needs a usable identity on every row")
    return [identity(v) for v in values]


def match_records(left, left_key, right, right_key, *, exclude=False):
    if exclude:
        keep = identity_keys(left, left_key)
        other = identity_keys(right, right_key)
        if len({type(value) for value in keep + other}) > 1:
            raise ValueError("Absence needs compatible identity types")
        seen = set(other)
        result = []
        for row, value in zip(left, keep):
            if value not in seen:
                result.append(row)
                seen.add(value)
        return result
    keys = {
        identity(v)
        for r in right
        if isinstance((v := get(r, right_key)), (str, int)) and not isinstance(v, bool)
    }
    return [
        r
        for r in left
        if isinstance((v := get(r, left_key)), (str, int))
        and not isinstance(v, bool)
        and identity(v) in keys
    ]


def filter_rows(rows, field, op, value):
    def keep(row):
        x = get(row, field)
        if x is None:
            return False
        if op == "eq":
            return type(x) == type(value) and identity(x) == identity(value)
        if type(x) in (int, float) and type(value) in (int, float):
            return {"gt": x > value, "ge": x >= value, "lt": x < value, "le": x <= value}.get(op, False)
        return False

    return [r for r in rows if keep(r)]


def project_unique(collections, field):
    seen = set()
    result = []
    for rows in collections:
        for r in rows:
            v = get(r, field)
            for item in v if isinstance(v, list) else [v]:
                if item is None:
                    continue
                key = json.dumps(item, sort_keys=True, ensure_ascii=False)
                if key not in seen:
                    seen.add(key)
                    result.append(item)
    return result


def aggregate_rows(rows, field, op):
    if op == "count":
        return len(rows)
    values = [get(r, field) for r in rows]
    if any(type(v) not in (int, float) for v in values):
        raise ValueError("The selected field is not numeric across this scope")
    if op == "sum":
        return (
            float(sum(Decimal(str(v)) for v in values))
            if any(isinstance(v, float) for v in values)
            else sum(values)
        )
    if not values:
        raise ValueError("No records in this scope")
    if op not in ("min", "max"):
        raise ValueError("Unknown aggregate")
    target = (min if op == "min" else max)(values)
    return [row for row, v in zip(rows, values) if v == target]
