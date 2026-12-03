"""Construct executable alternatives from current public evidence and API schemas."""

import re
from dataclasses import dataclass

from jev_harness.retrieval import terms
from jev_harness.schema_tools import MANAGED, accepts, check_args, field_for, has_update, key, literal_plans
from programs import (
    aggregate_rows,
    calendar_window,
    fields,
    filter_rows,
    get,
    match_records,
    money_mentions,
    project_unique,
)


@dataclass
class Choice:
    kind: str
    label: str
    data: object
    score: float = 0


@dataclass
class Scope:
    ref: str
    source: str
    rows: list
    complete: bool
    description: str = ""


def scopes(observations):
    result = {}
    for obs in observations:
        description = getattr(obs, "scope", "")
        if isinstance(obs.data, list) and all(isinstance(r, dict) for r in obs.data):
            result[obs.ref] = Scope(obs.ref, obs.source, obs.data, obs.complete, description)
        elif isinstance(obs.data, dict):
            result[obs.ref] = Scope(obs.ref, obs.source, [obs.data], obs.complete, description)
            for name, items in fields(obs.data):
                if isinstance(items, list) and items and all(isinstance(i, dict) for i in items):
                    ref = obs.ref + "." + name
                    result[ref] = Scope(ref, obs.source, items, obs.complete, description)
    return result


def same_key(a, b, app_a, app_b):
    x, y = a.split(".")[-1], b.split(".")[-1]
    if x == y and x in ("email", "phone_number"):
        return True
    return app_a == app_b and x == y and x.endswith("_id")


def program_choices(text, clock, observations, enabled):
    table = scopes(observations)
    result = []
    words = terms(text)
    low = text.casefold()

    def offer(name, label, score, **args):
        if name in enabled:
            result.append(Choice("program", label, dict(name=name, **args), score))

    if calendar_window(text, clock):
        offer(
            "calendar_window",
            "Resolve the requested calendar interval from the task date",
            3,
            ref="instruction",
        )
    if money_mentions(text):
        offer(
            "money_mentions",
            "Extract currency mentions with their quoted context from the active requirement",
            4,
            ref="instruction",
        )
    recent = list(table.values())[-12:]
    for i, s in enumerate(recent):
        if s.source.startswith("program:") and not s.rows:
            continue
        # Scalar API receipts represent one object. Counting those rarely answers a collection question.
        collection = (
            isinstance(next((o.data for o in observations if o.ref == s.ref), None), list) or "." in s.ref
        )
        sample = s.rows[0] if s.rows else {}
        props = dict(fields(sample))
        recency = i / 100
        source_name = s.ref + " " + s.source
        if collection and s.complete and re.search(r"how many|number of|count|total", low):
            offer(
                "aggregate_rows",
                f"Count all {len(s.rows)} records in {source_name}",
                6 + recency,
                ref=s.ref,
                op="count",
                field="",
            )
        for name, v in props.items():
            rel = len(words & terms(name))
            label = f"{s.ref}.{name} ({s.source})"
            if type(v) in (int, float) and collection and s.complete and not name.endswith("_id"):
                if re.search(r"how much|how many|in total|total|sum|cost|duration", low):
                    offer(
                        "aggregate_rows",
                        "Sum " + label + " across this entire scope",
                        5 + 2 * rel + recency,
                        ref=s.ref,
                        op="sum",
                        field=name,
                    )
                for op, pattern in [
                    ("max", r"highest|most|largest|longest|top|greatest"),
                    ("min", r"lowest|least|smallest|shortest|fewest"),
                ]:
                    if re.search(pattern, low):
                        offer(
                            "aggregate_rows",
                            f"Select rows with {op} {label}",
                            6 + 2 * rel + recency,
                            ref=s.ref,
                            op=op,
                            field=name,
                        )
            if isinstance(v, bool) and (rel or "not" in words):
                for val in (True, False):
                    offer(
                        "filter_rows",
                        f"Keep rows where {label} is {val}",
                        5 + rel + recency,
                        ref=s.ref,
                        field=name,
                        op="eq",
                        value=val,
                    )
            if type(v) in (int, float) and not name.endswith("_id") and rel:
                for match in re.finditer(
                    r"(over|above|more than|at least|under|less than|at most)\s+(\d+(?:\.\d+)?)", low
                ):
                    op = {
                        "over": "gt",
                        "above": "gt",
                        "more than": "gt",
                        "at least": "ge",
                        "under": "lt",
                        "less than": "lt",
                        "at most": "le",
                    }[match[1]]
                    offer(
                        "filter_rows",
                        f"Keep rows where {label} is {match[0]}",
                        8 + rel + recency,
                        ref=s.ref,
                        field=name,
                        op=op,
                        value=float(match[2]),
                    )
            if isinstance(v, str) and (
                name.endswith(("name", "title", "genre", "status", "type", "relationship"))
            ):
                matches = {
                    get(r, name)
                    for r in s.rows
                    if isinstance(get(r, name), str)
                    and len(get(r, name)) < 100
                    and get(r, name).strip()
                    and get(r, name).casefold() in low
                }
                for val in sorted(matches):
                    offer(
                        "filter_rows",
                        f"Keep {source_name} where {name} equals {val!r}",
                        8 + recency,
                        ref=s.ref,
                        field=name,
                        op="eq",
                        value=val,
                    )
            if (
                collection
                and (name.endswith(("_id", "_ids")) or (rel and isinstance(v, str)))
                and (rel or re.search(r"unique|distinct|across|each|all", low))
            ):
                related = [
                    t.ref
                    for t in recent
                    if t.complete
                    and t.rows
                    and t.source.split("__")[0] == s.source.split("__")[0]
                    and get(t.rows[0], name) is not None
                    and not t.source.startswith("program:")
                ]
                refs = [s.ref]
                offer(
                    "project_unique",
                    f"Extract distinct {label} values from {len(s.rows)} rows",
                    4 + rel + recency,
                    refs=refs,
                    field=name,
                )
                if len(related) > 1 and related[0] == s.ref:
                    offer(
                        "project_unique",
                        f"Combine distinct {name} from " + ", ".join(related),
                        6 + rel,
                        refs=related,
                        field=name,
                    )
            if (
                isinstance(v, str)
                and name.split(".")[-1] in ("message", "content", "text", "body", "description")
                and any(money_mentions(str(get(r, name) or "")) for r in s.rows)
            ):
                offer(
                    "money_mentions",
                    f"Extract amounts and original sentences from {label}",
                    8 + recency,
                    ref=s.ref,
                    field=name,
                )
        if s.source.startswith("program:") or not s.rows:
            continue
        for other in recent[:i]:
            if not other.rows or other.ref.split(".")[0] == s.ref.split(".")[0]:
                continue
            for left in props:
                for right, _ in fields(other.rows[0]):
                    if same_key(left, right, s.source.split("__")[0], other.source.split("__")[0]):
                        offer(
                            "match_records",
                            f"Keep {source_name} whose {left} matches {other.ref}.{right}",
                            5 + recency,
                            ref=s.ref,
                            left=left,
                            other=other.ref,
                            right=right,
                        )
    return sorted(result, key=lambda c: -c.score), table


def apply_program(args, table, text, clock):
    name = args["name"]
    ref = args.get("ref")
    field = args.get("field", "")
    if name == "calendar_window":
        return calendar_window(text, clock)
    if name == "money_mentions":
        texts = (
            [("instruction", text)]
            if ref == "instruction"
            else [(f"{ref}[{i}].{field}", str(get(r, field) or "")) for i, r in enumerate(table[ref].rows)]
        )
        return [
            dict(source=source, **mention) for source, body in texts for mention in money_mentions(body)
        ]
    if name == "project_unique":
        values = project_unique([table[r].rows for r in args["refs"]], field)
        out = field.split(".")[-1]
        out = out[:-1] if out.endswith("_ids") else out
        return [{out: v} for v in values]
    rows = table[ref].rows
    if name == "aggregate_rows":
        if not table[ref].complete:
            raise ValueError("Aggregate needs the full selected scope")
        return aggregate_rows(rows, field, args["op"])
    if name == "filter_rows":
        return filter_rows(rows, field, args["op"], args["value"])
    if name == "match_records":
        other = table[args["other"]]
        exclude = args.get("exclude", False)
        if exclude and not (table[ref].complete and other.complete):
            raise ValueError("Absence needs both complete scopes")
        return match_records(rows, args["left"], other.rows, args["right"], exclude=exclude)
    raise ValueError("Unknown program")


def bindings(tool, text, clock, observations, enabled, *, include_optional_targets=False):
    schema = tool["parameters"]
    props = schema["properties"]
    req = set(schema.get("required", [])) - MANAGED
    row_params = req | ({"description", "message"} & props.keys())
    if include_optional_targets:
        row_params |= {p for p in props if p.endswith(("_id", "_email", "_phone_number"))}
    options = {}
    keywords = terms(text)
    low = text.casefold()
    table = scopes(observations)
    copies = re.findall(r'"([^"\n]+)"|“([^”\n]+)”', text)
    quotes = [a or b for a, b in copies]
    is_compress = tool["name"] == "file_system__compress_directory"
    archive_templates = {}
    if is_compress:
        import posixpath

        if re.search(r"\b(each|every|all)\b", low):
            for path in quotes:
                folder, filename = posixpath.split(path)
                if path.startswith(("/", "~/")) and re.fullmatch(r"<[^<>/]+>\.(tar|zip)", filename, re.I):
                    archive_templates[path] = (folder, posixpath.splitext(filename)[1])

    def add(batch, origin, score, src, programs=()):
        if not batch:
            return
        try:
            for a in batch:
                check_args(tool, a)
                if is_compress:
                    dest = a.get("compressed_file_path")
                    if isinstance(dest, str) and (
                        posixpath.splitext(dest)[1].casefold() not in (".tar", ".zip") or dest in archive_templates
                    ):
                        return
                if not has_update(tool, a):
                    return
        except (ValueError, TypeError):
            return
        signature = key(batch)
        sample = key(batch[0])[:210]
        c = Choice(
            "binding",
            f"{origin} | {len(batch)} call(s), first {sample}",
            (batch, src, list(programs)),
            score,
        )
        if signature not in options or options[signature].score < c.score:
            options[signature] = c

    base = literal_plans(tool, text)[:35]
    base = base or [{}]
    shared = {}
    progs = []
    window = calendar_window(text, clock) if "calendar_window" in enabled else None
    for k, p in props.items():
        if window and k.startswith(("min_", "max_")) and ("date" in k or k.endswith("_at")):
            shared[k] = window["start" if k.startswith("min_") else "end"]
            progs = ["calendar_window"]
        if k == "private" and re.search(r"\b(privately|private|publicly|public)\b", low):
            shared[k] = "privat" in low
        if k == "direction" and not re.search(r"sent (?:or|and) received", low):
            for v in ("sent", "received"):
                if re.search(r"\b" + v + r"\b", low):
                    shared[k] = v
        if k == "relationship":
            for m in re.finditer(
                r"\b(roommate|coworker|parent|sibling|friend|brother|sister|wife|husband|son|daughter)s?\b",
                low,
            ):
                if accepts(p, m[1]):
                    shared[k] = m[1]
    literals = money_mentions(text) if "money_mentions" in enabled else []
    if "amount" in props and len(literals) == 1:
        shared["amount"] = literals[0]["amount"]
        progs = progs + ["money_mentions"]
    for b in base:
        if tool["name"] == "file_system__show_directory":
            root = b.get("directory_path")
            if (
                isinstance(root, str)
                and root.startswith(("/", "~/"))
                and b.get("substring") == root
                and quotes.count(root) == 1
                and not re.search(r"\b(?:substring|filter\w*|contain\w*|match\w*|search\w*)\b|\b(?:starts?|ends?|begins?) with\b", low)
            ):
                # A directory scope is not also an implicit substring filter.
                b = {k: v for k, v in b.items() if k != "substring"}
        add(
            [{**b, **shared}],
            "Task text and public schema",
            4 + len(shared) + len(b) * 0.1,
            {"instruction": {"arguments": list(b | shared)}},
            progs,
        )
        if b != shared:
            add(
                [b],
                "Literal or official default",
                1 + len(b) * 0.1,
                {"instruction": {"arguments": list(b)}},
            )
    if archive_templates:
        def matches_path(path, literal):
            literal = posixpath.normpath(literal)
            return path == literal or (literal.startswith("~/") and path.endswith(literal[1:]))

        source_roots = [p for p in quotes if p.startswith(("/", "~/")) and p not in archive_templates]
        for obs in reversed(list(observations)):
            if obs.source != "file_system__show_directory" or not obs.complete or not isinstance(obs.data, list):
                continue
            groups = {}
            for value in obs.data:
                if not isinstance(value, str) or not value.startswith(("/", "~/")) or not value.endswith("/"):
                    continue
                path = posixpath.normpath(value)
                parent, name = posixpath.split(path)
                if name:
                    groups.setdefault(parent, {})[path] = value
            for template, (folder, suffix) in archive_templates.items():
                ancestors = set()
                dest = posixpath.normpath(folder)
                while dest and dest not in ancestors:
                    ancestors.add(dest)
                    dest = posixpath.dirname(dest)
                for parent, rows in groups.items():
                    if not any(matches_path(parent, root) for root in [folder, *source_roots]):
                        continue
                    batch = [
                        {"directory_path": value, "compressed_file_path": posixpath.join(folder, posixpath.basename(path) + suffix)}
                        for path, value in rows.items()
                        if not any(matches_path(path, ancestor) for ancestor in ancestors)
                    ]
                    add(
                        batch,
                        f"{obs.ref}: observed child directories of {parent} → {template}",
                        11,
                        {obs.ref: {"fields": {"directory_path": "value"}, "scope": f"observed children of {parent}"},
                         "instruction": {"arguments": ["compressed_file_path"]}},
                    )
    for ref, s in reversed(list(table.items())):
        if not s.rows:
            continue
        per_row = []
        label_by_args = {}
        src_fields = {}
        for i, row in enumerate(s.rows):
            bound = dict(shared)
            origins = {}
            for p in sorted(row_params):
                if include_optional_targets and p.endswith("_id") and "__" in s.source:
                    if s.source.split("__")[0] != tool["name"].split("__")[0]:
                        continue
                path = field_for(p, props[p], row, s.source)
                if (
                    not path
                    and p.endswith("email")
                    and accepts(props[p], row.get("email"))
                    and isinstance(row.get("email"), str)
                ):
                    path = "email"
                if path:
                    bound[p] = get(row, path)
                    origins[p] = path
            if not origins:
                continue
            possible = [(bound, origins)]
            for p in sorted(row_params):
                if p in bound:
                    continue
                vals = []
                if p in ("description", "message", "body", "title", "name"):
                    vals = [(q, "instruction quote") for q in quotes]
                elif p == "amount":
                    for rr, ss in table.items():
                        if ss.source == "program:money_mentions":
                            vals.extend((r["amount"], rr) for r in ss.rows if "amount" in r)
                if vals:
                    possible = [({**a, p: v}, {**o, p: src}) for a, o in possible for v, src in vals[:5]][
                        :20
                    ]
            # Related identity fields always come from the same selected row.
            evidence = " ".join(
                str(v)[:85]
                for k, v in fields(row)
                if isinstance(v, str) and k.endswith(("name", "title", "email", "text"))
            )
            relevance = len(keywords & terms(evidence[:400]))
            src_fields.update(origins)
            for a, o in possible:
                if req - a.keys():
                    continue
                desc = evidence[:72] or key({k: row[k] for k in row if k.endswith("_id")})[:60]
                add(
                    [a],
                    f"{ref}[{i}] {desc}",
                    5 + 2 * relevance + (1 if len(s.rows) == 1 else 0),
                    {ref: {"row": i, "fields": o}},
                    progs,
                )
                if len(possible) == 1:
                    sig = key(a)
                    if sig not in label_by_args:
                        per_row.append(a)
                        label_by_args[sig] = i
        if (
            len(per_row) > 1
            and len(label_by_args) > 0
            and s.complete
            and re.search(r"\b(all|each|every|both|anyone|everyone)\b", low)
        ):
            add(
                per_row,
                f"Every matching row in {ref} {s.source}",
                8,
                {ref: {"fields": src_fields, "scope": "all observed rows"}},
                progs,
            )
    return sorted(options.values(), key=lambda c: -c.score)
