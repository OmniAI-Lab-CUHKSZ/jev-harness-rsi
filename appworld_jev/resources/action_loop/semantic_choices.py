"""Build options from public input types and render the effects of exact bindings."""

import re
from collections import Counter

from choices import Choice, Scope, apply_program, bindings, program_choices, same_key
from jev_harness.retrieval import terms
from jev_harness.schema_tools import MANAGED, accepts, check_args, has_update, key
from programs import fields, get, identity_keys


def return_catalog(docs):
    """The standard AppWorld docs give public example shapes. Retain field names only."""
    result = {}
    for path, app in docs.items():
        if "/standard/" not in path:
            continue
        for spec in app.values():
            sample = spec.get("response_schemas", {}).get("success")
            many = isinstance(sample, list)
            item = next(iter(sample), None) if many else sample
            result[spec["app_name"] + "__" + spec["api_name"]] = {
                "kind": "list" if many else "record" if isinstance(item, dict) else "value",
                "fields": [name for name, _ in fields(item)],
                "method": spec.get("method", "").upper(),
            }
    return result


def typed_programs(text, clock, observations, enabled):
    ranked, table = program_choices(text, clock, observations, enabled)
    choices = {key(c.data): c for c in ranked}
    keywords = terms(text)
    collection = {o.ref for o in observations if isinstance(o.data, list)}
    for o in observations:
        if o.ref not in table and isinstance(o.data, list) and all(
            type(v) in (str, int, float, bool) for v in o.data
        ):
            table[o.ref] = Scope(o.ref, o.source, [{"value": v} for v in o.data], o.complete, o.scope)
        elif o.ref not in table and isinstance(o.data, str):
            table[o.ref] = Scope(o.ref, o.source, [{"text": o.data}], o.complete, o.scope)

    def add(name, label, score, **args):
        if name not in enabled:
            return
        args = {"name": name, **args}
        sig = key(args)
        if sig not in choices or score > choices[sig].score:
            choices[sig] = Choice("program", label, args, score)

    # Phrase matches rank proposals. Availability comes from the operator and the input.
    numbers = list(dict.fromkeys(float(v) for v in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)", text)))
    previous_keys = []
    for i, s in enumerate(table.values()):
        is_collection = s.ref in collection or "." in s.ref
        recent = (i + 1) / (len(table) + 1) * 0.4
        source = f"{s.ref} {s.source.replace('__', '.')}"
        if s.complete and is_collection:
            add("aggregate_rows", f"Count records in {source}", 2.8 + recent, ref=s.ref, op="count", field="")
        props = dict.fromkeys(f for row in s.rows for f, _ in fields(row))
        identity_fields = []
        for field in props:
            vals = [get(row, field) for row in s.rows]
            leaf = field.rsplit(".", 1)[-1]
            rel = len(keywords & terms(field))
            weight = min(rel, 3) + recent
            target = f"{s.ref}.{field} ({s.source.replace('__', '.')})"
            numeric = bool(vals) and all(type(v) in (int, float) for v in vals)
            is_id = leaf == "id" or leaf.endswith(("_id", "_ids"))
            if is_id or leaf in ("email", "phone_number"):
                identity_fields.append(field)
            if is_collection and numeric and not is_id:
                if s.complete:
                    for op, base in (("sum", 3.2), ("min", 1.4), ("max", 1.4)):
                        add("aggregate_rows", f"{op.title()} {target}", base + weight,
                            ref=s.ref, op=op, field=field)
                for val in numbers:
                    for op, symbol in (("gt", ">"), ("lt", "<"), ("ge", ">="), ("le", "<="), ("eq", "=")):
                        add("filter_rows", f"Keep {target} {symbol} {val:g}", 1 + weight,
                            ref=s.ref, field=field, op=op, value=int(val) if val.is_integer() and all(type(v) is int for v in vals) else val)
            if not is_collection:
                continue
            # Projecting the only column of an already distinct derived table adds no information.
            simple = all(v is None or isinstance(v, (str, int, float, list)) for v in vals)
            if simple and not (s.source == "program:project_unique" and len(props) == 1):
                add("project_unique", f"Distinct {target}", 1.8 + weight, refs=[s.ref], field=field)
            observed = dict.fromkeys(v for v in vals if type(v) is bool or isinstance(v, str) and 0 < len(v) <= 120)
            for v in observed:
                score = 1 + weight + (3 if isinstance(v, str) and v.casefold() in text.casefold() else 0)
                add("filter_rows", f"Keep {target} = {str(v)[:85]}", score, ref=s.ref, field=field, op="eq", value=v)
        if not s.rows:
            continue
        for other, other_keys in previous_keys:
            if s.ref.split(".")[0] == other.ref.split(".")[0]:
                continue
            for left in identity_fields:
                for right in other_keys:
                    if not same_key(left, right, s.source.split("__")[0], other.source.split("__")[0]):
                        continue
                    for kept, lk, matched, rk in ((s, left, other, right), (other, right, s, left)):
                        add("match_records", f"Keep {kept.ref} {kept.source} where {lk} matches {matched.ref}.{rk}",
                            3 + recent, ref=kept.ref, left=lk, other=matched.ref, right=rk)
                        if (s.complete and other.complete and s.source != other.source
                                and s.ref in collection and other.ref in collection):
                            try:
                                keys = identity_keys(s.rows, left) + identity_keys(other.rows, right)
                            except ValueError:
                                continue
                            if len({type(value) for value in keys}) <= 1:
                                add("match_records",
                                    f"Keep {kept.ref} {kept.source} where {lk} is absent from {matched.ref}.{rk}",
                                    6 + recent, ref=kept.ref, left=lk, other=matched.ref, right=rk, exclude=True)
        previous_keys.append((s, identity_fields))
    return sorted(choices.values(), key=lambda c: -c.score), table


def short(value, limit=68):
    text = value if isinstance(value, str) else key(value)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def record_name(row):
    name = " ".join(str(row[k]) for k in ("first_name", "last_name") if row.get(k))
    return name or next((str(row[k]) for k in ("name", "title", "file_path", "path") if row.get(k)), "")


def with_result(choice, table, text, clock):
    args = choice.data
    try:
        result = apply_program(args, table, text, clock)
    except (TypeError, ValueError):
        return None
    ref = args.get("ref") or next(iter(args.get("refs", [])), None)
    source = table.get(ref)
    if isinstance(result, list):
        if source and source.source.startswith("program:") and result == source.rows:
            return None
        sample = result[0] if result else None
        if isinstance(sample, dict):
            sample = record_name(sample) or dict(list(sample.items())[:2])
        preview = f"{len(result)} records" + (f", e.g. {short(sample, 55)}" if result else "")
    else:
        preview = short(result)
    refs = args.get("refs", [ref]) + ([args["other"]] if "other" in args else [])
    scopes_used = []
    for r in refs:
        if r in table:
            s = table[r]
            detail = s.description.rsplit(" | ", 1)[-1]
            count = f"{r}: {len(s.rows)} rows" + ("" if s.complete else ", partial")
            scopes_used.append(count + (f" {short(detail, 95)}" if detail and detail != "[{}]" else ""))
    scope = " [" + "; ".join(scopes_used) + "]" if scopes_used else ""
    return Choice("program", f"{choice.label} → {preview}{scope}", args, choice.score)


def binding_options(tool, text, clock, observations, enabled):
    plans = bindings(tool, text, clock, observations, enabled, include_optional_targets=True)
    by_args = {key(p.data[0]): p for p in plans}
    schema = tool["parameters"]
    for obs in observations:
        if obs.source != "program:aggregate_rows" or type(obs.data) not in (int, float):
            continue
        for param, prop in schema["properties"].items():
            if param in MANAGED or param.endswith("_id") or prop.get("type") not in ("number", "integer"):
                continue
            if not accepts(prop, obs.data):
                continue
            # Bind a computed scalar even if this value is the last missing required argument.
            required = [p for p in schema.get("required", []) if p != param]
            partial = {**tool, "parameters": {**schema, "required": required}}
            seeds = bindings(partial, text, clock, observations, enabled, include_optional_targets=True)
            for seed in seeds:
                batch, sources, programs = seed.data
                if len(batch) != 1:
                    continue
                args = {**batch[0], param: obs.data}
                try:
                    check_args(tool, args)
                except ValueError:
                    continue
                if not has_update(tool, args):
                    continue
                src = {**sources, obs.ref: {"value_for": param}}
                by_args.setdefault(key([args]), Choice("binding", obs.ref, ([args], src, programs), seed.score + 1))
    add_numeric_bounds(tool, text, plans, by_args)
    return sorted(by_args.values(), key=lambda c: -c.score)


def add_numeric_bounds(tool, text, plans, by_args):
    # Extract a literal, then expose both possible roles from the public schema.
    # Quoted object names can contain unrelated digits.
    plain = re.sub(r"""\"[^\"\n]*\"|“[^”\n]*”|'[^'\n]*'""", " ", text)
    numbers = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.]|,\d)", plain)
    if len(numbers) != 1 or not plans:
        return
    raw = numbers[0]
    value = float(raw) if "." in raw else int(raw)
    schema = tool["parameters"]
    required = set(schema.get("required", ()))
    props = schema["properties"]
    usable = {p for p, spec in props.items() if p not in required and p not in MANAGED
              and spec.get("type") in ("number", "integer") and accepts(spec, value)}
    for lower in sorted(usable):
        if not lower.startswith("min_") or "max_" + lower[4:] not in usable:
            continue
        upper = "max_" + lower[4:]
        # Default, lower and upper stay visible together when a bound is plausible.
        seeds = [p for p in plans if len(p.data[0]) == 1 and p.data[0][0].keys().isdisjoint((lower, upper))]
        for plan in seeds[:3]:
            batch, sources, programs = plan.data
            for field in (lower, upper):
                args = {**batch[0], field: value}
                try:
                    check_args(tool, args)
                except ValueError:
                    continue
                by_args.setdefault(key([args]), Choice("binding", f"{plan.label}; {field}={raw}",
                                                     ([args], sources, programs), plan.score))


def binding_preview(plan, table, only=None):
    batch, sources, _ = plan.data
    args = batch[0]
    parts = []
    for param, value in args.items():
        if only is not None and param not in only:
            continue
        label = short(value, 65)
        for ref, origin in sources.items():
            path = origin.get("fields", {}).get(param)
            if ref in table and "row" in origin and path:
                row = table[ref].rows[origin["row"]]
                name = record_name(row)
                if name and name != value and get(row, path) == value:
                    label = f"{short(name, 46)} ({label})"
                    break
            if origin.get("value_for") == param:
                label += f" from {ref}"
        parts.append(f"{param.replace('_', ' ')}={label}")
    effect = ", ".join(parts) or ("official defaults" if only is None else "omit optional values")
    if len(batch) > 1:
        scope = next((f"{r} {s['scope']}" for r, s in sources.items() if "scope" in s), "")
        effect = f"{len(batch)} calls on {scope}, first {effect}"
    return effect


def differing_parameters(plans):
    counts = Counter((p, key(v)) for plan in plans for p, v in plan.data[0][0].items())
    return {p for (p, _), n in counts.items() if n != len(plans)}
