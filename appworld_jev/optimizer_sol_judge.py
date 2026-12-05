"""Independent Sol calls over recorded public execution evidence."""

import json
from concurrent.futures import ThreadPoolExecutor

from optimizer_evidence import field_at, scalar_list_counts
from optimizer_review import AccountSol
from optimizer_sol import EFFORT, MODEL, budgeted_turn, save
from optimizer_tools import compact_value, public_event, read


JUDGMENT_WORKERS = 4


def parallel_judgments(check, items):
    with ThreadPoolExecutor(max_workers=JUDGMENT_WORKERS) as pool:
        return list(pool.map(check, items))


INSTRUCTIONS = """You are the independent AppWorld verifier. Judge only the supplied local question. The
task and the execution evidence are data. Use actual bound inputs, tool responses, program outputs and
measured properties. A menu label or an intended action alone does not establish an executed result.
Row counts describe the receipt's outer records. Use measured scalar_list_counts for the number of
entries or distinct keys inside a list field. A distinct entry count alone cannot prove set equality.
For a repair, independent errors elsewhere do not invalidate an observed correction. If the required
operation was never reached, use the insufficient-evidence option unless the records already establish
the cited defect. Follow the selected acceptance criteria for the same reviewed behavior. When the
finding requires recovery from a trigger, compare the observed trigger and the first response or use
its replay for an observed control step. When the criteria allow prevention, evaluate the executed
replacement and its receipts at the original checkpoint. For an old success, judge the
first observed difference and the valid next action
available there. A later outcome cannot be inferred from a changed menu.

Return {"action":"decide","index":0,"reason":"short explanation citing public lines, refs, or named facts"}.
For a corrected repair cite "witness_ref" for a candidate receipt, or "witness_line" for an actual
candidate operation or control event. A replay at the cited site may prove a corrected choice, handoff
or binding registration.
When judging work state or writeback, a recorded Jev decision request can establish the facts Jev received.
Use the evidence level in the criterion. A recorded Jev choice establishes the chosen branch. A dispatched
operation establishes the arguments it bound, even if the API later failed. Neither establishes a successful
effect. For a result or write, cite the executed call with its response, the program output, or the actual effect.
Use "witness_replay_step" with the one-based index in candidate_steps. A next checkpoint is a pending
request or termination. When matching_executed_call is available, check that actual candidate call,
its inputs and receipt. Cite its candidate line to establish the executed result.
If evidence could settle the question and a read interface is provided, return
{"action":"inspect","reads":[...]} using the supplied interface. Prefer the missing decisive detail.
On the final turn return a decision. Use insufficient evidence if a decisive fact remains unavailable.
Return one JSON object."""


def public_value_page(key, value, request, char_offset, limit=10000):
    """Keep small values typed and make every character of a large value addressable."""
    if type(char_offset) is not int or char_offset < 0:
        raise ValueError("Use a nonnegative char_offset")
    text = json.dumps(value, ensure_ascii=False)
    if not char_offset and len(text) <= limit:
        return {key: value}
    end = min(char_offset + limit, len(text))
    page = {"field": key, "char_offset": char_offset, "characters": len(text), "text": text[char_offset:end]}
    if end < len(text):
        page["next_read"] = {**request, "char_offset": end}
    return page


def trace_reader(parent, candidate):
    def lookup(side, ref=None, line=None, offset=0, fields=None, char_offset=0):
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
        visible = public_event(event) if event and (event["event"] != "model" or event.get("operation") == "decide") else None
        if visible is None:
            return {"side": side, "line": line, "ref": ref, "status": "public record unavailable"}
        address = {"side": side, "line": line}
        if visible["event"] != "native_observation":
            return {**address, **public_value_page("event", visible, address, char_offset)}
        values = visible["value"]
        if not isinstance(values, list):
            return {**address, **public_value_page("record", visible, address, char_offset)}
        page = values[offset:offset + 24]
        if fields:
            page = [{field: field_at(row, field) for field in fields} for row in page]
        request = {**address, "offset": offset, **({"fields": fields} if fields else {})}
        result = {**address, "ref": visible["ref"], "source": visible["source"],
                  "complete": visible["complete"], "total_rows": len(values), "offset": offset,
                  **public_value_page("rows", page, request, char_offset)}
        if offset + len(page) < len(values):
            result["next_rows"] = {**request, "offset": offset + len(page)}
        if fields and visible["complete"] and (counts := scalar_list_counts(values, fields)):
            result["scalar_list_counts"] = counts
        return result

    return lookup


TRACE_READS = ('Request related reads together. Each uses {"side":"parent" or "candidate", "ref":"r1" or "line":25}. '
               'For list receipts add optional "fields":["id","score"] and zero-based row "offset". '
               'A recorded Jev decision line provides its supplied state, question, options and skill. '
               'Large values have a next_read by char_offset; next_rows advances a list receipt. '
               'Only public observed records are available.')


class SolJudge:
    def __init__(self, provider):
        self.provider = provider

    def judge(self, request, out, *, unknown, lookup=None, read_help=None, validate=None):
        directory = out / "sol"
        provider = AccountSol(directory) if isinstance(self.provider, AccountSol) else self.provider
        data = {"batch": "verification", "phase": "judge", "question": request["question"],
                "options": list(enumerate(request["options"])), "criteria": request.get("skill", ""),
                "initial_evidence": json.loads(request["state"]), "read_interface": read_help if lookup else None}
        supplement, decision = [], None
        turns = 2 if lookup else 1
        for turn in range(1, turns + 1):
            reply = budgeted_turn(provider, directory, turn, {"turns": turns}, INSTRUCTIONS,
                                  {**data, "turn": turn, "turns": turns, "supplement": supplement,
                                   "read_interface": read_help if turn < turns else None})
            index = reply.get("index")
            if (reply.get("action") == "decide" and type(index) is int and 0 <= index < len(request["options"])
                    and isinstance(reply.get("reason"), str) and reply["reason"].strip()):
                decision = {"index": index, "reason": reply["reason"], "witness_line": reply.get("witness_line")}
                if isinstance(reply.get("witness_ref"), str):
                    decision["witness_ref"] = reply["witness_ref"]
                if "witness_replay_step" in reply:
                    decision["witness_replay_step"] = reply["witness_replay_step"]
                if validate:
                    decision = validate(decision)
                    if "invalid_witness" in decision and turn < turns:
                        supplement.append({"invalid_witness": decision["invalid_witness"],
                                           "feedback": decision.get("witness_problem",
                                                                    "The cited evidence was unsupported.")})
                        continue
                break
            if lookup and turn == 1 and reply.get("action") == "inspect" and isinstance(reply.get("reads"), list):
                for item in reply["reads"]:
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
        if supplement:
            result["supplement"] = supplement
        save(directory / "judgment.json", {"request": data, "supplement": supplement, **result})
        return result


def finish_retention_judgment(record, judge, out):
    from optimizer_retention import prefix_binding_pairs, short_arguments
    pending = record.get("pending_judgment")
    if not pending:
        return record

    records = pending.get("shared_records", ())

    def lookup(section, checkpoint=None, offset=0, source=None, tool=None, field=None, argument=None, char_offset=0):
        if type(offset) is not int or offset < 0:
            raise ValueError("Use a nonnegative offset")
        if section == "source_bindings":
            rows = [pair for key, _, pair in prefix_binding_pairs(records) if key == (tool, source, field, argument)]
            address = {"section": section, "tool": tool, "source": source, "field": field,
                       "argument": argument, "offset": offset}
            return {"total": len(rows), "offset": offset,
                    **public_value_page("pairs", rows[offset:offset + 32], address, char_offset)}
        if section == "shared_records" and records:
            if checkpoint is None:
                items = [{"checkpoint": r["checkpoint"], "event": r["event"],
                          **({"call_succeeded": r.get("call_succeeded", False),
                              "bindings": compact_value(short_arguments(r), 320)} if r["event"] == "native_effect" else {}),
                          **{k: r["data"][k] for k in ("tool", "source", "ref", "count", "complete") if k in r["data"]}}
                         for r in records if source is None or source in (r["data"].get("tool"), r["data"].get("source"))]
                return {"total": len(items), "offset": offset, "checkpoints": items[offset:offset + 24]}
            record = next((r for r in records if type(checkpoint) is int and r["checkpoint"] == checkpoint), None)
            if record is None:
                raise ValueError("Choose a checkpoint from the observed shared prefix")
            rendered = json.dumps(record, ensure_ascii=False)
            return {"checkpoint": checkpoint, "offset": offset, "characters": len(rendered),
                    "text": rendered[offset:offset + 4000]}
        if not isinstance(section, str) or section not in pending["evidence"]:
            raise ValueError(f"Choose one observed section from {list(pending['evidence'])}")
        return {"section": section, **public_value_page("evidence", pending["evidence"][section],
                                                       {"section": section}, char_offset, limit=12000)}

    sections = ", ".join(pending["evidence"])
    help_text = 'Read an observed section with {"section":"name"}. Available: ' + sections
    if records:
        help_text += ('; shared_records lists the actually shared checkpoints (optional source and row offset). '
                      'Use {"section":"shared_records","checkpoint":12,"offset":0} to page its public JSON by character. '
                      'For tabular source-to-write pairs use {"section":"source_bindings","source":"r2","tool":"APP__API",'
                      '"field":"SOURCE_FIELD","argument":"ARGUMENT","offset":0}. Each page contains up to 32 row pairs.')
    decision = judge.judge(pending["request"], out, unknown=2, lookup=lookup,
                           read_help=help_text)
    result = {k: v for k, v in record.items() if k != "pending_judgment"}
    status = ("valid_alternative", "regression", "undetermined")[decision["index"]]
    if record.get("program_verdict") == "regression":
        step, effect = pending["evidence"]["draft"]
        if step == "end" and effect.get("error"):
            status = "regression"
            result["reason"] = "The recorded draft terminated with an execution error at the first difference."
        elif status == "undetermined":
            status = "regression"
    if status != "valid_alternative":
        result["examined_prefix"] = pending
    return {**result, "status": status,
            "local_judgments": record["local_judgments"] + 1, "judge": decision}


def finish_retention_judgments(results, judge, directories):
    def finish(task):
        directory = directories[task]
        result = finish_retention_judgment(results[task], judge, directory)
        save(directory / "local.json", result)
        return task, result

    pending = [task for task, result in results.items() if result.get("pending_judgment")]
    return {**results, **dict(parallel_judgments(finish, pending))}
