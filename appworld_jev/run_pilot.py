"""Run the sampled tasks against independent official AppWorld environments."""

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from queue import Empty, Queue

from active_version import DEFAULT_RETURNS, DEFAULT_VERSION
from adaptive_choice import AdaptiveChoice
from mine import write
from optimizer_tools import ARCHIVE


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def timed_backend(backend):
    class TimedBackend(AdaptiveChoice, backend):
        def execute_task(self, library):
            # Pure-Python candidate/feedback loops may never reach a model or API deadline check.
            add = self.trace.add

            def add_with_time_check(tag, **values):
                self.check_time()
                return add(tag, **values)

            self.trace.add = add_with_time_check
            try:
                return super().execute_task(library)
            finally:
                self.trace.add = add

    return TimedBackend


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, default=ARCHIVE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=["react", "jev", "semantic"], required=True)
    p.add_argument("--public-inputs", type=Path, help="AppWorld public docs bundle for the semantic arm")
    p.add_argument("--node", default="node04")
    p.add_argument("--seed", type=int, default=20261119, help="task and generation seed for this run")
    p.add_argument("--version-dir", type=Path, help=f"online component source (new semantic runs use {DEFAULT_VERSION.name})")
    p.add_argument("--step-review-threshold", type=float)
    p.add_argument("--step-review-thinking-budget", type=int, default=256)
    replay_args = p.add_mutually_exclusive_group()
    replay_args.add_argument("--replay-index", type=Path, help="successful training retention references, keyed by task id")
    replay_args.add_argument("--trial-replay-index", type=Path, help="scored training references for a draft or refresh")
    p.add_argument(
        "--ports", required=True, help="comma-separated live official service ports on the selected node"
    )
    p.add_argument("--only", nargs="*", help="optional subset of the original sample to resume")
    args = p.parse_args()
    arm = args.out / args.arm
    settings_file = arm / "settings.json"
    previous = load(settings_file) if settings_file.is_file() else None
    if previous is not None and previous["model_seed"] != args.seed:
        p.error("choose a new output directory for a different seed")
    if args.arm == "semantic" and args.version_dir is None:
        if previous is None:
            args.version_dir = DEFAULT_VERSION
        elif previous.get("version_dir"):
            args.version_dir = Path(previous["version_dir"])
    sys.path.insert(0, str(args.archive_root / "deployment/src"))
    from jev_harness.native_assembly import NativeGeneration
    from jev_harness.transport import Worker, WorkerError, WorkerUnavailable
    if args.version_dir:
        sys.path.insert(0, str(args.version_dir.resolve()))
    replay_index = args.trial_replay_index or args.replay_index
    references = load(replay_index) if replay_index else {}
    from optimizer_replay import ModelUsage, OfficialScore, PrefixModel

    arm.mkdir(parents=True, exist_ok=True)
    try:
        if args.arm == "semantic":
            from semantic_harness import SemanticReceiptHarness as Backend
            from semantic_choices import return_catalog
        elif args.arm == "jev":
            from harness import ReceiptHarness as Backend
        else:
            Backend = NativeGeneration
    except Exception as exc:
        if not args.version_dir:
            raise
        write(arm / "candidate_error.json", {"error": f"Loading the edited components: {type(exc).__name__}: {exc}"})
        sys.exit(3)
    if args.version_dir:
        Backend = timed_backend(Backend)
    cfg = load(args.archive_root / "deployment/connections.json")
    settings = load(args.archive_root / "configuration.json")["execution"]
    settings = {
        k: settings[k]
        for k in (
            "max_calls",
            "output_budget",
            "generation_tokens",
            "api_budget",
            "timeout_seconds",
            "thinking_budget",
            "generation_thinking",
            "history_chars",
        )
    }
    if args.step_review_threshold is not None:
        settings.update(step_review_threshold=args.step_review_threshold,
                        step_review_thinking_budget=args.step_review_thinking_budget)
    sample = load(args.out / "sample.json")["tasks"]
    catalog_path = args.out / "catalog.json"
    if args.arm == "semantic" and args.version_dir and not catalog_path.is_file():
        catalog_path = args.version_dir / "catalog.json"
    catalogue = load(catalog_path) if args.arm != "react" else {}
    if args.arm == "semantic":
        returns = args.out / "public_returns.json"
        if args.public_inputs:
            write(returns, return_catalog(load(args.public_inputs)["docs"]))
        elif not returns.is_file() and args.version_dir and args.version_dir.resolve() == DEFAULT_VERSION:
            returns = DEFAULT_RETURNS
        if not returns.exists():
            p.error("provide --public-inputs to build the public return-field index")
        catalogue["public_returns"] = load(returns)
    jobs = Queue()
    for task in sample:
        if (args.only is None or task in args.only) and not (arm / task / "result.json").exists():
            jobs.put(task)
    if not jobs.qsize():
        return
    ports = list(dict.fromkeys(int(s) for s in args.ports.split(",")))[: jobs.qsize()]
    write(
        settings_file,
        {
            "backend": Backend.__name__,
            "model": "autotrust/JEV-27B",
            "model_seed": args.seed,
            "version_dir": str(args.version_dir.resolve()) if args.version_dir else None,
            "settings": settings,
            "official_node": args.node,
            "service_ports": ports,
        },
    )

    def lane(port):
        model_cfg = deepcopy(cfg["model_nodes"][args.node])
        model_cfg["args"] += ["--attach-port", str(port)]
        model = Worker(model_cfg, arm / f"model_{port}.stderr.log")
        try:
            info = model.request("info")
            print(f"{args.arm} attached {port} {info['profile']['model']}", flush=True)
            while True:
                try:
                    task = jobs.get_nowait()
                except Empty:
                    break
                folder = arm / task
                folder.mkdir(exist_ok=True)
                env = Worker(cfg["environment"], folder / "environment.stderr.log")
                print(f"{args.arm} start {task}", flush=True)
                try:
                    replay = None
                    if task in references:
                        reference = Path(references[task])
                        trace_file = reference / "trace.jsonl"
                        old = load(reference / "result.json") if (reference / "result.json").is_file() else {}
                        expected = dict(settings)
                        expected["max_model_calls"] = expected.pop("max_calls")
                        eligible = type(old.get("success")) is bool if args.trial_replay_index else old.get("success") is True
                        if (trace_file.is_file() and eligible and old.get("task_id") == task
                                and old.get("seed") == args.seed and old.get("execution_settings") == expected
                                and old.get("execution_model") == info["profile"]["model"]):
                            replay = PrefixModel(model, trace_file)
                    usage = ModelUsage(replay or model) if args.version_dir else None
                    official = OfficialScore(env) if args.version_dir else None
                    executor = Backend(usage or replay or model, official or env, **settings)
                    if replay:
                        replay.executor = executor
                    label = {"react": "receipt_pilot_react", "jev": "receipt_pilot_jev_general",
                             "semantic": "receipt_pilot_semantic"}[args.arm]
                    record = executor.run(
                        task,
                        library=catalogue,
                        trace_path=folder / "trace.jsonl",
                        seed=args.seed,
                        label=label,
                    )
                    record["execution_model"] = info["profile"]["model"]
                    if official:
                        if type(official.success) is not bool:
                            raise ValueError("Candidate did not obtain an official AppWorld score")
                        record["campaign_evaluation"] = {"success": official.success, "total_tokens": usage.tokens,
                                                         "jev_choices": usage.decisions, "open_calls": usage.generations}
                        record["success"] = official.success
                    if replay:
                        record["retention_replay"] = replay.summary()
                    write(folder / "result.json", record)
                    print(
                        f"{args.arm} end {task} success={record['success']} open={record['open_calls']} api={record['api_calls']}",
                        flush=True,
                    )
                except (WorkerUnavailable, WorkerError, OSError) as ex:
                    write(folder / "infrastructure.json", {"error": str(ex), "time": time.time()})
                    print(f"{args.arm} infrastructure {task} {type(ex).__name__}", flush=True)
                except Exception as exc:
                    if not args.version_dir:
                        raise
                    return f"Executing {task}: {type(exc).__name__}: {exc}"
                finally:
                    try:
                        env.close()
                    except (OSError, RuntimeError):
                        pass
        finally:
            try:
                model.close()
            except (OSError, RuntimeError):
                pass

    candidate_errors = []
    with ThreadPoolExecutor(len(ports)) as pool:
        futures = [pool.submit(lane, v) for v in ports]
        for f in futures:
            try:
                error = f.result()
                if error:
                    candidate_errors.append(error)
            except (WorkerUnavailable, WorkerError, OSError):
                traceback.print_exc()
    if candidate_errors:
        write(arm / "candidate_error.json", {"error": "\n".join(candidate_errors)})
        sys.exit(3)
    results = [load(arm / t / "result.json") for t in sample if (arm / t / "result.json").is_file()]
    write(
        arm / "aggregate.json",
        {
            "evaluated": len(results),
            "passed": sum(r["success"] for r in results),
            "tasks": [r["task_id"] for r in results],
        },
    )
    if len(results) != len(sample):
        write(arm / "incomplete.json", {"missing": sorted(set(sample) - {r["task_id"] for r in results})})
        sys.exit(2)


if __name__ == "__main__":
    main()
