"""One offline generation over public ReAct histories. The online controller loads only the result."""

import argparse
import json
import sys
from pathlib import Path

from mine import write
from optimizer_tools import ARCHIVE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive-root", type=Path, default=ARCHIVE)
    p.add_argument("--node", default="node04")
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.archive_root / "deployment/src"))
    from jev_harness.runtime import parse_json
    from jev_harness.transport import Worker

    load = lambda name: json.loads((args.out / name).read_text(encoding="utf8"))
    archive = args.archive_root / "runs/dev_react"
    mining = load("mining.json")
    catalog = load("catalog.json")
    snippets = []
    ids = list({t.rsplit("_", 1)[0]: t for t in sorted(mining["source_tasks"], reverse=True)}.values())
    for task in ids:
        events = [
            json.loads(line) for line in (archive / task / "attempt_1/trace.jsonl").open(encoding="utf8")
        ]
        actions = [e["tool"] for e in events if e["event"] == "native_operation"]
        snippets.append(
            {
                "instruction": events[0]["instruction"],
                "operations": actions[:10],
                "feedback": [e["reason"][:160] for e in events if e["event"] == "native_feedback"][:2],
            }
        )
    prompt = (
        "Abstract common decision rules across the domains in these public agent trajectories. The SAME four hints will be displayed for files, music, notes, contacts and financial tasks. Write each using only general concepts such as requirement, object, field, evidence, action, scope, actual receipt. "
        "scope = check completeness, source, ranges and distinct versus repeated objects before aggregation or batching. binding = choose object roles and field sources, preserving row identity. progress = relate observed outcomes to outstanding requirements and dependencies. handoff = choose among an evidence read, browsing other candidates, or one local generated value/action. "
        "Do not give domain-specific advice about recipients, groups, money, accounts, files, songs, communications, or any single workflow. Return precisely four short English strings in one JSON object keyed scope,binding,progress,handoff. Each should give a usable decision instruction, under 45 words. No examples."
    )
    evidence = {
        "abstracted_program_witnesses": {
            k: {"events": v["events"], "tasks": v["tasks"]} for k, v in mining["programs"].items()
        },
        "public_traces": snippets,
    }
    cfg = json.loads((args.archive_root / "deployment/connections.json").read_text(encoding="utf-8-sig"))[
        "model_nodes"
    ][args.node]
    cfg["args"] += ["--attach-port", str(args.port)]
    model = Worker(cfg, args.out / "offline_model.stderr.log")
    try:
        info = model.request("info")
        response = model.request(
            "generate",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(evidence)},
            ],
            max_tokens=550,
            thinking=False,
            seed=20261128,
        )
    finally:
        model.close()
    skills = parse_json(response["text"])
    if set(skills) != set(catalog["skills"]) or not all(
        isinstance(s, str) and s.strip() for s in skills.values()
    ):
        raise ValueError("Offline response did not supply the four skill roles")
    catalog["skills"] = skills
    write(
        args.out / "offline_skills.json",
        {"model": info["profile"]["model"], "source_tasks": ids, "prompt": prompt, "response": response},
    )
    write(args.out / "catalog.json", catalog)
    print("Induced", len(skills), "skills from", len(snippets), "Dev trace excerpts")


if __name__ == "__main__":
    main()
