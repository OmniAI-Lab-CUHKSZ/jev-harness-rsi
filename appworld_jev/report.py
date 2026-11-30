"""Recompute paired metrics from traces and the official post-execution score."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from mine import write


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def landmarks(events):
    """Point the optimizer to the decisions behind a task-level result without copying its transcript."""
    lines = {"end": len(events)}
    costs = {}
    programs = {}
    awaiting_reference = {}
    largest = -1
    for number, event in enumerate(events, 1):
        tag = event["event"]
        if tag in {"handoff", "native_feedback", "execution_error"}:
            lines.setdefault("first_" + tag, number)
        if tag in {"jev_choice", "native_observation", "program_run"}:
            lines["last_" + tag] = number
        if tag == "program_run":
            name = event["program"]
            programs.setdefault(name, {"outputs": 0, "with_explicit_use": 0})["outputs"] += 1
            awaiting_reference[event["output"]] = (name, number)
        elif tag in {"native_operation", "native_observation", "program_bound"}:
            for ref in event.get("sources") or {}:
                root = ref.partition(".")[0].partition("[")[0]
                origin = awaiting_reference.pop(root, None)
                if origin:
                    name, produced_at = origin
                    programs[name]["with_explicit_use"] += 1
                    programs[name].setdefault("example_producer_and_use", [produced_at, number])
        if tag == "model":
            response = event["response"]
            operation = event["operation"]
            purpose = event.get("request", {}).get("purpose") or operation
            inputs = response.get("input_tokens", 0)
            outputs = response.get("output_tokens", 0)
            if operation == "decide":
                outputs += response.get("readout_tokens", 0)
            tokens = inputs + outputs
            group = costs.setdefault(purpose, {"calls": 0, "input": 0, "output": 0, "first_line": number})
            group["calls"] += 1
            group["input"] += inputs
            group["output"] += outputs
            if tokens > largest:
                largest = tokens
                lines["most_expensive_call"] = {"line": number, "op": operation, "tokens": tokens}
    for name, produced_at in awaiting_reference.values():
        programs[name].setdefault("example_without_explicit_use", produced_at)
    lines["inference_by_purpose"] = costs
    if programs:
        lines["program_output_references"] = programs
    return lines


def collect(folder, *, trace_index=False):
    result = read(folder / "result.json")
    with (folder / "trace.jsonl").open(encoding="utf8") as trace:
        events = [json.loads(line) for line in trace]
    models = [e for e in events if e["event"] == "model"]
    generation = [e for e in models if e["operation"] == "generate"]
    decisions = [e for e in models if e["operation"] == "decide"]
    inputs = sum(e["response"].get("input_tokens", 0) for e in models)
    output = sum(e["response"].get("output_tokens", 0) for e in models)
    readout = sum(e["response"].get("readout_tokens", 0) for e in decisions)
    assert inputs == result["input_tokens"] and output == result["output_tokens"]
    program_use = Counter(e["program"] for e in events if e["event"] in ("program_run", "program_bound"))
    outputs = {e["output"].split(".")[0] for e in events if e["event"] == "program_run"}
    consumed = {ref.split(".")[0] for e in events if e["event"] == "native_operation"
                for ref in e.get("sources", {})} & outputs
    complete = any(
        e["event"] == "api"
        and e["app"] == "supervisor"
        and e["api"] == "complete_task"
        and e["response"].get("done")
        for e in events
    )
    error = result["error"] or ""
    status = (
        "通过"
        if result["success"]
        else (
            "模型调用用尽"
            if "Model call budget" in error
            else "输出 token 用尽"
            if "model budget exhausted" in error.lower()
            else "API 预算用尽"
            if "API budget" in error
            else "运行限时"
            if "wall-clock" in error
            else "提交后未通过"
            if complete
            else "未完成"
        )
    )
    return {
        **({"trace_lines": landmarks(events)} if trace_index else {}),
        "task_id": result["task_id"],
        "instruction": events[0]["instruction"],
        "success": result["success"],
        "status": status,
        "error": error,
        "input_tokens": inputs,
        "generation_tokens": sum(e["response"].get("output_tokens", 0) for e in generation),
        "output_tokens": output + readout,
        "readout_tokens": readout,
        "total_tokens": inputs + output + readout,
        "open_calls": len(generation),
        "jev_choices": len(decisions),
        "api_calls": result["api_calls"],
        "seconds": round(result["seconds"], 2),
        "programs": dict(program_use),
        "program_runs": sum(e["event"] == "program_run" for e in events),
        "bound_program_events": sum(e["event"] == "program_bound" for e in events),
        "program_outputs_used_by_api": len(consumed),
        "direct_action_choices": sum(e["event"] == "jev_choice" and e["stage"] == "action"
                                     and e["selected"] == "bound_api" for e in events),
        "menu_stages": dict(Counter(e["stage"] for e in events if e["event"] == "jev_choice")),
        "handoffs": dict(Counter(e["reason"] for e in events if e["event"] == "handoff")),
        "official_failures": [f.get("requirement", "") for f in result.get("failures", [])],
    }


TOTAL_FIELDS = (
    "success", "open_calls", "jev_choices", "api_calls", "input_tokens", "generation_tokens",
    "readout_tokens", "output_tokens", "total_tokens", "program_runs", "bound_program_events",
    "program_outputs_used_by_api", "direct_action_choices",
)


def summarize(records):
    counts, used_tasks = Counter(), Counter()
    for row in records:
        counts.update(row["programs"])
        used_tasks.update(row["programs"].keys())
    totals = {k: sum(r[k] for r in records) for k in TOTAL_FIELDS}
    return {
        **totals,
        "total_model_calls": totals["open_calls"] + totals["jev_choices"],
        "mean_seconds": round(sum(r["seconds"] for r in records) / len(records), 1),
        "median_seconds": round(median(r["seconds"] for r in records), 1),
        "program_events": dict(counts),
        "program_tasks": dict(used_tasks),
        "tasks_using_programs": sum(bool(r["programs"]) for r in records),
        "zero_generation": sum(not r["open_calls"] for r in records),
        "zero_generation_pass": sum(not r["open_calls"] and r["success"] for r in records),
    }


def compare_three(root, sample):
    names = ("react", "jev", "semantic")
    arms = {a: [collect(root / a / t) for t in sample["tasks"]] for a in names}
    stats = {a: summarize(rows) for a, rows in arms.items()}
    triples = list(zip(*(arms[a] for a in names)))
    pairs = {}
    for old in names[:2]:
        pairs[old + "_vs_semantic"] = {
            "gained": [b["task_id"] for a, b in zip(arms[old], arms["semantic"]) if b["success"] and not a["success"]],
            "lost": [a["task_id"] for a, b in zip(arms[old], arms["semantic"]) if a["success"] and not b["success"]],
        }
    write(root / "results.json", {"sample": sample, "totals": stats, "paired": pairs, "arms": arms})
    lines = [
        "# AppWorld 新十题的三组配对测试", "",
        f"从另 {sample['eligible_scenarios']} 个 Test-Normal 场景中按种子 {sample['seed']} 抽 10 个，每个场景随机取一题。"
        "抽样排除了上一轮十题和程序挖掘使用的 Dev 场景。三组各自在独立的 AppWorld 实例中完成相同的题目，由官方逐题评分。", "",
        "| 指标 | 原始 ReAct | 旧版 Jev | 新版 Jev |", "|---|---:|---:|---:|",
    ]
    for k, label in (
        ("success", "官方通过题数"), ("open_calls", "开放生成次数"), ("jev_choices", "Jev 判断次数"),
        ("total_model_calls", "模型调用合计"), ("input_tokens", "输入 token"),
        ("generation_tokens", "生成输出 token"), ("readout_tokens", "判断读出 token"),
        ("total_tokens", "总 token（含判断读出）"), ("api_calls", "官方 API 调用"),
        ("tasks_using_programs", "实际使用六个程序的题数"), ("program_runs", "独立执行程序次数"),
        ("bound_program_events", "实际 API 绑定使用程序次数"), ("program_outputs_used_by_api", "被后续 API 显式引用的独立程序输出数"),
        ("zero_generation_pass", "零开放生成且通过的题数"), ("median_seconds", "每题中位秒数"),
    ):
        lines.append("| " + label + " | " + " | ".join(f"{stats[a][k]:,}" for a in names) + " |")
    lines += ["", "两版 Jev 共用从 57 条旧 ReAct Dev 轨迹建立的六个程序及同一组 skill。"
              "新版从公开 API 文档读取返回字段，提前构造参数与效果预览。预览只做本地运算，官方 API 调用计入实际执行。"
              "原始 ReAct 的生成步骤也能计算和调用工具。表中程序次数专指 Jev 目录内的六个程序。", "",
              "| 题号 | 原始 ReAct | 旧版 Jev | 新版 Jev | 开放生成（原／旧／新） | 总 token（原／旧／新） |",
              "|---|---|---|---|---:|---:|"]
    for rows in triples:
        lines.append("| " + " | ".join([
            rows[0]["task_id"], *(f"[{r['status']}]({a}/{r['task_id']}/result.json)" for a, r in zip(names, rows)),
            "／".join(str(r["open_calls"]) for r in rows), "／".join(f"{r['total_tokens']:,}" for r in rows),
        ]) + " |")
    lines.extend(["", "## 配对变化", ""])
    for other, title in (("react", "原始 ReAct"), ("jev", "旧版 Jev")):
        flips = pairs[other + "_vs_semantic"]
        delta = (stats["semantic"]["total_tokens"] / stats[other]["total_tokens"] - 1) * 100
        lines.append(f"- 相对{title}，新版多通过 {len(flips['gained'])} 题，失去 {len(flips['lost'])} 题，"
                     f"总 token 变化 {delta:+.1f}%。")
    lines.extend(["", f"新版在动作菜单直接选中已展示参数的 API 方案 {stats['semantic']['direct_action_choices']} 次。"
                  "程序输出被后续 API 使用的次数按显式来源引用计算，生成模型从上下文读到的值没有单独计数。"])
    for row in arms["semantic"]:
        if row["success"]:
            lines.extend(["", f"新版通过的题目 `{row['task_id']}`。{row['instruction']} "
                          f"本题使用 {row['open_calls']} 次开放生成、{row['jev_choices']} 次判断、"
                          f"{row['program_runs']} 次独立程序执行。"])
    lines += ["", "模型为 autotrust/JEV-27B。每题每组的预算为 40 次模型调用、8,192 个预算内输出 token、"
              "300 次官方 API 调用和 900 秒。总 token 包括输入、生成输出和判断读出。耗时含共享服务排队。", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf8")
    print(json.dumps({"totals": stats, "paired": pairs}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    sample = read(root / "sample.json")
    if (root / "semantic").is_dir():
        compare_three(root, sample)
        return
    arms = {}
    summaries = {}
    for arm in ("react", "jev"):
        records = [collect(root / arm / t) for t in sample["tasks"]]
        arms[arm] = records
        summaries[arm] = summarize(records)
    paired = Counter((bool(a["success"]), bool(b["success"])) for a, b in zip(arms["react"], arms["jev"]))
    pairs = {
        "both": paired[True, True],
        "react_only": paired[True, False],
        "jev_only": paired[False, True],
        "neither": paired[False, False],
    }
    write(root / "results.json", {"sample": sample, "totals": summaries, "paired": pairs, "arms": arms})
    lines = [
        "# AppWorld 十题配对试跑",
        "",
        f"随机种子 `{sample['seed']}`。从 Test-Normal 的 {sample['eligible_scenarios']} 个候选场景中抽 10 个，每个场景再抽一个实例。归纳程序使用 Dev 的 57 条旧 ReAct 轨迹，正式 skill 使用全部 19 个来源场景的各一条公开轨迹摘录。",
        "",
        "| 在线指标 | 原 Native-tool ReAct | Jev＋程序 |",
        "|---|---:|---:|",
    ]
    for k, label in [
        ("success", "官方整题通过数"),
        ("open_calls", "开放生成次数"),
        ("jev_choices", "Jev 判断次数"),
        ("total_model_calls", "生成与判断合计模型调用"),
        ("input_tokens", "输入 token"),
        ("generation_tokens", "开放生成输出 token"),
        ("readout_tokens", "Jev 选项读出 token"),
        ("output_tokens", "含选项读出的输出 token"),
        ("total_tokens", "输入＋输出 token"),
        ("api_calls", "官方 API 调用"),
        ("mean_seconds", "平均每题秒数"),
        ("median_seconds", "每题秒数中位数"),
    ]:
        lines.append(f"| {label} | {summaries['react'][k]:,} | {summaries['jev'][k]:,} |")
    lines += [
        "",
        f"两组都通过 {pairs['both']} 题，只有 ReAct 通过 {pairs['react_only']} 题，只有 Jev 通过 {pairs['jev_only']} 题，两组都未通过 {pairs['neither']} 题。",
        "",
        "| 题号 | ReAct 官方结果 | Jev 官方结果 | 开放生成次数（旧／新） | Jev 判断次数 | 总 token（旧／新） | Jev 使用的程序 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for a, b in zip(arms["react"], arms["jev"]):
        uses = ", ".join(f"{k} ×{v}" for k, v in b["programs"].items()) or "无"
        lines.append(
            f"| `{a['task_id']}` | {a['status']} | {b['status']} | {a['open_calls']}／{b['open_calls']} | {b['jev_choices']} | {a['total_tokens']:,}／{b['total_tokens']:,} | {uses} |"
        )
    lines += [
        "",
        "每题每组从独立的 AppWorld 初始状态运行，模型为官方 Jev-27B。两组共用原 ReAct 的预算，每题最多 40 次模型调用、8,192 个预算内输出 token、300 次 API 调用和 900 秒。上表按服务回报将判断读出也计入实际输出。时长包含共享推理服务的排队时间。",
        "",
        "程序次数只计成功执行并写回证据的变换，或真正应用到已执行 API 的绑定程序。仅仅进入候选菜单的程序不计使用。每题目录保存公开行动轨迹和结束后取得的官方评分。",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines), encoding="utf8")
    print(json.dumps({"totals": summaries, "paired": pairs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
