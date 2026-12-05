"""Training evidence for choosing the next repair, including outcomes after local acceptance."""

import json
import re
from collections import Counter, defaultdict

from optimizer_tools import evidence_page


def carry_categories(previous_reviews, previous_groups, reviews):
    """Keep the earlier grouping only for the same reviewed findings on the same recording."""
    unchanged = set()
    for task, review in reviews.items():
        previous = previous_reviews.get(task)
        if previous is None or not all(key in previous and previous[key] == review.get(key)
                                       for key in ("folder", "seed", "version")):
            continue
        earlier = {finding["id"]: finding for finding in previous["findings"]}
        unchanged.update(finding["id"] for finding in review["findings"] if earlier.get(finding["id"]) == finding)
    return [{**group, "members": members} for group in previous_groups
            if (members := [key for key in group["members"] if key in unchanged])]


def record_review(batch, phase, task, row, review):
    return {"case": f"{batch}/{phase}/{task}", "batch": batch, "phase": phase, "task": task,
            "instruction": row["instruction"], "version": review.get("version", row["version"]),
            "seed": row["seed"], "folder": review.get("folder", row["folder"]),
            "delivery": review.get("delivery"), "findings": review["findings"]}


def search_reviews(request, history, start, count):
    """Look up earlier diagnoses, including unselected ones, without consulting other splits."""
    cases = [r for r in history.values() if request.get("batch", r["batch"]) == r["batch"]
             and request.get("case", r["case"]) == r["case"]]
    terms = set(re.findall(r"\w+", str(request.get("query", "")).casefold()))
    matches = []
    for case in cases:
        for f in case["findings"]:
            row = {k: case[k] for k in ("case", "task", "version", "seed", "instruction", "selection", "delivery",
                                        "official_after", "after_version", "local_repairs", "failed_trials")
                   if k in case}
            row["finding"] = f
            words = set(re.findall(r"\w+", json.dumps(row, ensure_ascii=False).casefold()))
            hits = len(terms & words)
            if not terms or hits:
                matches.append((hits, row))
    matches.sort(key=lambda pair: -pair[0])
    content = "\n".join(json.dumps(row, ensure_ascii=False) for _, row in matches[start-1:start-1+count])
    return evidence_page(request, content, matches=len(matches),
                         more_lines=start+count if start+count <= len(matches) else None)


def previous_repairs(phases, batch):
    per_task = defaultdict(list)
    for stage in phases:
        if stage["batch"] == batch and stage["phase"].startswith("repair"):
            for task in stage.get("targets", ()):
                per_task[task].append({"phase": stage["phase"], "category": stage["focus"],
                                       "outcome": stage["outcome"], "version": stage["version"],
                                       **stage.get("repair_outcomes", {}).get(task, {})})
    return dict(per_task)


def repair_outcomes(decision, verification, current, findings, *, trial=None):
    """Keep the local proof separate from what the same task actually delivered."""
    if decision["outcome"] != "accepted" or not (decision.get("focus") or {}).get("targets"):
        return {}
    answers = {}
    for task in decision["focus"]["targets"]:
        row = current[task]
        case = verification.get("target_results", {}).get(f"{task}@{row['seed']}", {}).get("draft", {})
        proved = []
        for key in decision["focus"]["members"]:
            f = findings[key]
            if f["task"] == task:
                result = verification.get("finding_verdicts", {}).get(key, {})
                proof = {"expected": f["expected"], "parent_lines": [f["start"], f["end"]],
                         **{k: result[k] for k in ("verdict", "witness_line") if k in result}}
                observed = result.get("observed") or {}
                output = observed.get("output") if isinstance(observed, dict) else None
                if isinstance(output, dict):
                    proof["result_receipt"] = {k: output[k] for k in ("line", "ref", "source", "complete") if k in output}
                    proof["recorded_uses_sample"] = [{k: use[k] for k in ("line", "tool", "program") if k in use}
                                                     for use in output.get("observed_uses", ())]
                if trial:
                    proof["read"] = {"index": "verification", "trial": trial, "section": "finding_verdicts", "entry": key}
                proved.append(proof)
        evidence = {k: v for k, v in case.get("trace", {}).items() if k in (
            "confirmed_writes_by_tool", "submission", "actual_submission", "last_data_operation", "last_feedback", "execution_error")}
        answers[task] = {"official_after": row["success"], "seed": row["seed"], "selected_steps": proved,
                         "observed_after": evidence, "official_checks": case.get("official_checks", {})}
    return answers


def repair_selection(reviews, rows, previous, history, catalogue, components):
    coverage, operations, families = {}, defaultdict(list), defaultdict(list)

    def add(operation, case, task, finding, current):
        if isinstance(operation, str) and operation.strip():
            key = " ".join(operation.casefold().split())
            operations[key].append((task.rsplit("_", 1)[0], case, finding, current))

    for task, review in reviews.items():
        past = [p for p in previous.get(task, ()) if p.get("seed", rows[task]["seed"]) == rows[task]["seed"]]
        status = ("locally_repaired_still_failed" if any(p["outcome"] == "accepted" for p in past)
                  else "previously_deferred" if past else "not_selected_in_this_batch")
        coverage[task] = {"selection": status, "previous_attempts": past, "current_findings": [
            f["id"] for f in review["findings"]]}
        if review.get("delivery"):
            coverage[task]["delivery"] = review["delivery"]
        else:
            coverage[task]["delivery"] = {"required": rows[task]["instruction"],
                                          "remaining": "No delivery assessment in the archived review."}
        for f in review["findings"]:
            add(f.get("operation"), None, task, f["id"], True)
            families[f.get("error_family", "unknown")].append(
                {"id": f["id"], "site": f.get("failure_site", "unknown")})
    for r in history.values():
        if r["task"] not in reviews:
            for f in r["findings"]:
                add(f.get("operation"), r["case"], r["task"], f["id"], False)

    shared = {}
    for name, examples in operations.items():
        scenarios = {v[0] for v in examples}
        if len(scenarios) > 1 and any(v[3] for v in examples):
            shared[name] = {"scenarios": len(scenarios), "current_findings": [v[2] for v in examples if v[3]],
                            "earlier_cases": sorted({v[1] for v in examples if not v[3]})}
    # Reviews are independent. Similar wording retrieves comparison material without declaring equivalent operations.
    stopwords = {"a", "an", "the", "of", "to", "and", "or", "by", "from", "for", "in", "on", "with", "is", "that"}
    terms = {name: set(re.findall(r"\w+", name)) - stopwords for name in operations}
    frequency = Counter(term for words in terms.values() for term in words)
    related = {}
    for name, examples in operations.items():
        current = [v for v in examples if v[3]]
        if not current:
            continue
        proposals = []
        for other, words in terms.items():
            common = words & terms[name]
            if other == name or len(common) < 2:
                continue
            peers = [v for v in operations[other] if any(c[0] != v[0] for c in current)]
            if peers:
                weight = sum(1 / frequency[t] for t in sorted(common)) / len(terms[name] | words)
                proposals.append((weight, other, peers))
        if proposals:
            related[name] = [{"compare": other, "current_findings": [v[2] for v in peers if v[3]],
                              "earlier_cases": sorted({v[1] for v in peers if not v[3]})}
                             for _, other, peers in sorted(proposals, key=lambda p: (-p[0], p[1]))[:2]]
    unfinished = {}
    for r in history.values():
        if r["task"] in rows or r.get("official_after") is not False:
            continue
        scenario = r["task"].rsplit("_", 1)[0]
        group = unfinished.setdefault(scenario, {"example_instruction": r["instruction"], "cases": []})
        group["cases"].append({"case": r["case"], "last_selection": r.get("selection")})
    return {"current_failures": coverage, "fixed_error_families": dict(families),
            "shared_operations": shared, "related_wording": related,
            "earlier_unfinished": unfinished,
            "earlier_training_cases": len(history), "history_read": {"index": "repair_history", "start": 1, "lines": 8},
            "available_programs": catalogue.get("programs", {}), "available_skills": catalogue.get("skills", {}),
            "declared_components_in_accepted_patches": dict(Counter(components))}
