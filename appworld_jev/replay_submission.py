"""Replay observed public operations to isolate the effect of the final answer on official scoring."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mine import write
from optimizer_tools import ARCHIVE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--archive-root", type=Path, default=ARCHIVE)
    args = p.parse_args()
    sys.path.insert(0, str(args.archive_root / "deployment/src"))
    from jev_harness.native_assembly import NativeGeneration
    from jev_harness.schema_tools import FINISH
    from jev_harness.transport import Worker

    cfg = json.loads((args.archive_root / "deployment/connections.json").read_text(encoding="utf-8-sig"))

    def replay(item):
        task, omit = item
        source = args.out / "jev" / task / "trace.jsonl"
        records = [json.loads(line) for line in source.open(encoding="utf8")]
        ops = [r for r in records if r["event"] == "native_operation"]
        if not ops or ops[-1]["tool"] != FINISH:
            raise ValueError("Requires a completed trace")

        class Replay(NativeGeneration):
            def execute_task(self, library):
                self.initialize_native({})
                for op in ops:
                    batch = op["arguments"]
                    if omit and op["tool"] == FINISH:
                        batch = [{k: v for k, v in a.items() if k != "answer"} for a in batch]
                    self.perform(op["tool"], batch, op["scope"], op.get("sources"))

        variant = "omit_answer" if omit else "as_recorded"
        folder = args.out / "submission_replay" / task / variant
        env = Worker(cfg["environment"], folder / "environment.stderr.log")
        try:
            r = Replay(None, env).run(
                task,
                trace_path=folder / "trace.jsonl",
                seed=records[0]["seed"],
                label="receipt_diagnostic_" + variant,
            )
        finally:
            env.close()
        if r["error"]:
            raise RuntimeError(r["error"])
        return {
            "task": task,
            "variant": variant,
            "official_success": r["success"],
            "model_calls": r["model_calls"],
            "failed_requirements": [f["requirement"] for f in r["failures"]],
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay, [(task, omit) for task in args.tasks for omit in (False, True)]))
    write(args.out / "submission_replay" / "results.json", results)
    print([(r["task"], r["variant"], r["official_success"]) for r in results])


if __name__ == "__main__":
    main()
