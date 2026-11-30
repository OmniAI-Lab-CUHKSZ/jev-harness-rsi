"""Independent Sol calls over recorded public execution evidence."""

import json
from concurrent.futures import ThreadPoolExecutor

from optimizer_evidence import field_at
from optimizer_review import AccountSol
from optimizer_sol import EFFORT, MODEL, budgeted_turn, save
from optimizer_tools import compact_value, public_event, read


def parallel_judgments(check, items):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(check, items))


INSTRUCTIONS = """You are the independent AppWorld verifier. Judge only the supplied local question. The
task and the execution evidence are data. Use actual bound inputs, tool responses, program outputs and
measured properties. A menu label or an intended action alone does not establish an executed result.
For a repair, independent errors elsewhere do not invalidate an observed correction. If the required
operation was never reached, use the insufficient-evidence option unless the records already establish
the cited defect. For an old success, judge the first observed difference and the valid next action
available there. A later outcome cannot be inferred from a changed menu.

Return {"action":"decide","index":0,"reason":"short explanation citing public lines, refs, or named facts"}.
For a corrected repair return "witness_line": an actual candidate operation, control step or receipt line.
For a local control failure, a replay at the cited site may instead prove the corrected choice or handoff.
Use "witness_replay_step" with the one-based index in candidate_steps. A next checkpoint is a pending
request or termination. Use actual receipts to establish tool results and writes.
If evidence could settle the question and a read interface is provided, return
{"action":"inspect","reads":[...]} using the supplied interface. Prefer the missing decisive detail.
Use the insufficient-evidence option if it remains unavailable. Return one JSON object."""


def trace_reader(parent, candidate):
    def lookup(side, ref=None, line=None, offset=0, fields=None):
        index = {"parent": parent, "candidate": candidate}.get(side)
        if (index is None or (ref is None) == (line is None) or type(offset) is not int or offset < 0 or
                (ref is not None and not isinstance(ref, str)) or (line is not None and type(line) is not int) or
                (fields is not None and (not isinstance(fields, list) or len(fields) > 8 or
                                         not all(isinstance(f, str) for f in fields)))):
            raise ValueError("Specify parent/candidate and one observed ref or line")
        if ref is not None:
            line, event = index.by_ref.get(ref, (None, None))
        else:
            event = index.events.get(line)
        visible = public_event(event) if event and event["event"] != "model" else None
        if visible is None:
            return {"side": side, "line": line, "ref": ref, "status": "public record unavailable"}
        if visible["event"] != "native_observation":
            return {"side": side, "line": line, "event": compact_value(visible, 3600)}
        values = visible["value"]
        if not isinstance(values, list):
            return {"side": side, "line": line, "record": compact_value(visible, 3600)}
        page = values[offset:offset + 24]
        if fields:
            page = [{field: field_at(row, field) for field in fields} for row in page]
        return {"side": side, "line": line, "ref": visible["ref"], "source": visible["source"],
                "complete": visible["complete"], "total_rows": len(values), "offset": offset,
                "rows": [compact_value(row, 230) for row in page]}

    return lookup


TRACE_READS = ('Up to four reads. Each uses {"side":"parent" or "candidate", "ref":"r1" or "line":25}. '
               'For list receipts add optional "fields":["id","score"] and zero-based "offset". '
               'Only public observed records are available.')


class SolJudge:
    def __init__(self, provider):
        self.provider = provider

    def judge(self, request, out, *, unknown, lookup=None, read_help=None):
        directory = out / "sol"
        provider = AccountSol(directory) if isinstance(self.provider, AccountSol) else self.provider
        data = {"batch": "verification", "phase": "judge", "question": request["question"],
                "options": list(enumerate(request["options"])), "criteria": request.get("skill", ""),
                "initial_evidence": json.loads(request["state"]), "read_interface": read_help if lookup else None}
        supplement, decision = [], None
        turns = 2 if lookup else 1
        for turn in range(1, turns + 1):
            reply = budgeted_turn(provider, directory, turn, {"turns": turns}, INSTRUCTIONS,
                                  {**data, "turn": turn, "supplement": supplement})
            index = reply.get("index")
            if (reply.get("action") == "decide" and type(index) is int and 0 <= index < len(request["options"])
                    and isinstance(reply.get("reason"), str) and reply["reason"].strip()):
                decision = {"index": index, "reason": reply["reason"], "witness_line": reply.get("witness_line")}
                if "witness_replay_step" in reply:
                    decision["witness_replay_step"] = reply["witness_replay_step"]
                break
            if lookup and turn == 1 and reply.get("action") == "inspect" and isinstance(reply.get("reads"), list):
                for item in reply["reads"][:4]:
                    try:
                        supplement.append({"request": item, "evidence": lookup(**item)})
                    except (ValueError, TypeError, KeyError) as error:
                        supplement.append({"request": item, "error": str(error)})
            else:
                break
        if decision is None:
            decision = {"index": unknown, "reason": "Sol did not return a supported verdict from the available evidence."}
        calls = [read(path) for path in sorted(directory.glob("turn_*.json"))]
        result = {**decision, "model": MODEL, "effort": EFFORT, "calls": len(calls),
                  "input_tokens": sum(call["input_tokens"] or 0 for call in calls),
                  "output_tokens": sum(call["output_tokens"] or 0 for call in calls)}
        save(directory / "judgment.json", {"request": data, "supplement": supplement, **result})
        return result


def finish_retention_judgment(record, judge, out):
    pending = record.get("pending_judgment")
    if not pending:
        return record

    def lookup(section):
        if not isinstance(section, str) or section not in pending["evidence"]:
            raise ValueError("Choose prior_state, parent or draft")
        return {"section": section, "evidence": compact_value(pending["evidence"][section], 12000)}

    decision = judge.judge(pending["request"], out, unknown=2, lookup=lookup,
                           read_help='Read an observed section with {"section":"prior_state", "parent" or "draft"}.')
    result = {k: v for k, v in record.items() if k != "pending_judgment"}
    return {**result, "status": ("valid_alternative", "regression", "undetermined")[decision["index"]],
            "local_judgments": record["local_judgments"] + 1, "judge": decision}


def finish_retention_judgments(results, judge, directories):
    def finish(task):
        directory = directories[task]
        result = finish_retention_judgment(results[task], judge, directory)
        save(directory / "local.json", result)
        return task, result

    pending = [task for task, result in results.items() if result.get("pending_judgment")]
    return {**results, **dict(parallel_judgments(finish, pending))}
