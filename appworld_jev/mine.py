"""Induce a small capability catalogue from public events in archived Native-tool ReAct runs."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PROGRAMS = {
    "money_mentions": (
        "Extract currency amounts with the original text and span.",
        "text",
        "money mentions",
    ),
    "calendar_window": (
        "Resolve a relative date interval against the task clock.",
        "text, clock",
        "start and end dates",
    ),
    "match_records": (
        "Match two observed record sets by equal identity fields.",
        "rows, keys, reference rows",
        "matched rows",
    ),
    "filter_rows": (
        "Select rows by equality, range, or a Boolean field.",
        "rows, field, comparison, value",
        "selected rows",
    ),
    "project_unique": (
        "Project a field or list field and deduplicate in input order.",
        "record collections, field",
        "unique values",
    ),
    "aggregate_rows": (
        "Count records, sum a numeric field, or select its extreme.",
        "complete rows, field, operation",
        "number or winning records",
    ),
}

SKILLS = {
    "scope": "Compare the requested source, date window, direction and entire population before aggregating or applying an action to every row. A shortlist, single page or subset may answer a different question.",
    "binding": "Choose the record representing the requested person or object. Keep its related fields together. Distinguish quoted amounts, limits, totals, IDs and quantities using the original sentence and field meaning.",
    "progress": "Use the active requirement and successful effects. A lookup supplies evidence. A completed write satisfies only its matching target and scope. Advance to the next requirement after its predecessor is fulfilled.",
    "handoff": "If a prerequisite is missing, choose a read that can supply it. Browse other capabilities when needed. Request one generated action or argument binding when the available operations cannot express the next step.",
}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def mine(archive):
    witnesses = defaultdict(Counter)
    examples = defaultdict(list)
    ids = []
    skills = defaultdict(set)
    for path in sorted(archive.glob("*/attempt_1/trace.jsonl")):
        task_id = path.parent.parent.name
        ids.append(task_id)
        prior_values = set()

        def witness(kind, line, detail, task_id=task_id):
            witnesses[kind][task_id] += 1
            if len(examples[kind]) < 12 and all(x["task_id"] != task_id for x in examples[kind]):
                examples[kind].append({"task_id": task_id, "line": line, "pattern": detail})

        with path.open(encoding="utf8") as stream:
            for line, raw in enumerate(stream, 1):
                event = json.loads(raw)
                tag = event["event"]
                if tag == "native_observation":
                    data = event.get("value")
                    rows = data if isinstance(data, list) else [data]
                    for row in rows:
                        if isinstance(row, dict):
                            for field, value in row.items():
                                if field.endswith(("_id", "email", "phone_number")) and isinstance(
                                    value, (str, int)
                                ):
                                    prior_values.add((field, value))
                                if isinstance(value, str) and re.search(r"\$\s*\d", value):
                                    witness(
                                        "money_mentions", line, "currency in public text field " + field
                                    )
                    if event["source"] == "calculation":
                        scope = event.get("scope", "")
                        op = re.search(r'"op"\s*:\s*"(\w+)"', scope)
                        if op and op[1] in ("project", "distinct"):
                            witness("project_unique", line, op[1])
                        if op and op[1] in ("count", "sum", "argmax", "argmin", "mean"):
                            witness("aggregate_rows", line, op[1])
                            skills["scope"].add(task_id)
                        if '"where"' in scope:
                            witness("filter_rows", line, "field predicate on observed rows")
                elif tag == "native_operation":
                    for args in event.get("arguments", []):
                        if any(
                            k.startswith(("min_", "max_")) and ("date" in k or k.endswith("_at"))
                            for k in args
                        ):
                            witness("calendar_window", line, "date range on " + event["tool"])
                        if any(
                            k.startswith(("min_", "max_")) or isinstance(v, bool) for k, v in args.items()
                        ):
                            witness("filter_rows", line, "range or flag on " + event["tool"])
                        for field, value in args.items():
                            if isinstance(value, (str, int)) and any(
                                v == value
                                and (k == field or (k.endswith("email") and field.endswith("email")))
                                for k, v in prior_values
                            ):
                                witness("match_records", line, "public identity reused: " + field)
                                skills["binding"].add(task_id)
                elif tag == "native_effect":
                    skills["progress"].add(task_id)
                elif tag in ("native_feedback", "native_discovery"):
                    skills["handoff"].add(task_id)
    if not ids or set(witnesses) != set(PROGRAMS):
        raise ValueError("Missing archival evidence for " + str(set(PROGRAMS) - set(witnesses)))
    catalog = {
        k: {"description": v[0], "inputs": v[1], "output": v[2]}
        for k, v in PROGRAMS.items()
        if witnesses[k]
    }
    evidence = {
        k: {"events": sum(v.values()), "tasks": len(v), "examples": examples[k]}
        for k, v in witnesses.items()
    }
    return (
        ids,
        {"programs": catalog, "skills": {k: s for k, s in SKILLS.items() if skills[k]}},
        {"programs": evidence, "skill_source_tasks": {k: sorted(v) for k, v in skills.items()}},
    )


def draw(population, source_ids, seed, count):
    used = {t.rsplit("_", 1)[0] for t in source_ids}
    groups = defaultdict(list)
    for task in sorted(population):
        scene = task.rsplit("_", 1)[0]
        if scene not in used:
            groups[scene].append(task)
    rng = random.Random(seed)
    return [rng.choice(groups[s]) for s in rng.sample(sorted(groups), count)], len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--public-inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    ids, catalog, evidence = mine(args.archive)
    population = json.loads(args.public_inputs.read_text(encoding="utf-8-sig"))["splits"]["test_normal"]
    sample, n = draw(population, ids, args.seed, 10)
    write(args.out / "catalog.json", catalog)
    write(
        args.out / "mining.json",
        {"source": "archived Native-tool ReAct Dev, public events only", "source_tasks": ids, **evidence},
    )
    write(
        args.out / "sample.json",
        {"split": "test_normal", "seed": args.seed, "eligible_scenarios": n, "tasks": sample},
    )
    print(
        f"{len(ids)} source traces; {len(catalog['programs'])} programs; {len(catalog['skills'])} skills; sampled {len(sample)} of {n} eligible scenarios"
    )


if __name__ == "__main__":
    main()
