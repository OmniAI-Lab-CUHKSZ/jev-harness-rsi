"""Jev chooses grounded operations; the archived Native ReAct executor performs them."""

import json
import re

from choices import Choice, apply_program, bindings, program_choices, scopes
from jev_harness.native_assembly import NativeGeneration
from jev_harness.retrieval import terms
from jev_harness.runtime import Uncovered
from jev_harness.schema_tools import FINISH, MANAGED, is_read, key, ranked_tools
from programs import fields
from state import SKILL_TEXT_LIMIT, WorkState


class ReceiptHarness(NativeGeneration):
    def facts(self):
        state = super().facts()
        state["requirements"] = self.work.view()
        return state

    def skill_for(self, kind, options, base):
        catalog = getattr(self, "skills", {})
        if "rules" not in catalog:  # Preserve the prompts of historical catalogues.
            return base, None
        base = base[:2 * SKILL_TEXT_LIMIT + 1]
        rules = [(name, rule) for name, rule in catalog["rules"].items() if kind in rule["stages"]]
        if not rules:
            return base, None

        goal = self.work.current
        signals = set()
        if goal.last_error:
            signals.add("failed_step")
            if re.match(r"Execution failed\.\s*409\b", goal.last_error):
                signals.add("api_conflict")
        if kind == "binding" and sum(choice.kind not in {"more", "gap"} for choice in options) > 1:
            signals.add("multiple_bindings")
        latest = next((obs for obs in reversed(self.observed) if obs.ref in goal.evidence), None)
        if latest is not None:
            if not latest.complete:
                signals.add("partial_scope")
            data = latest.data
            if isinstance(data, list) and data and all(
                isinstance(group, list) and all(isinstance(row, dict) for row in group) for group in data
            ):
                signals.add("nested_records")

        matches = [(name, rule) for name, rule in rules if set(rule["signals"]) <= signals]
        if not matches:
            return base, None
        name, rule = min(matches, key=lambda item: (-len(set(item[1]["signals"])), item[0]))
        text = rule["text"][:SKILL_TEXT_LIMIT]
        return " ".join(part for part in (base, text) if part), name

    def ballot(self, question, options, skill, kind, allow_more=True, render=None):
        if not options:
            return None
        page = 0
        while True:
            n = 12
            visible = options[page : page + n]
            if render:
                visible = [item for candidate in visible if (item := render(candidate)) is not None]
                if not visible and page + n < len(options):
                    page += n
                    continue
            if allow_more and page + n < len(options):
                visible = visible + [Choice("more", "Show other relevant options", None)]
            visible = visible + [
                Choice("gap", "None fits. Use one local ReAct step to fill the gap.", None)
            ]
            labels = [x.label[:390] for x in visible]
            facts = self.facts()
            prompt, rule = self.skill_for(kind, visible, skill)
            result = self._model(
                "decide",
                state=json.dumps(facts, ensure_ascii=False),
                question=question,
                options=labels,
                skill=prompt,
                thinking="off",
            )
            index = result["index"]
            if not isinstance(index, int) or not 0 <= index < len(visible):
                raise ValueError("Invalid Jev choice index")
            choice = visible[index]
            self.trace.add(
                "jev_choice",
                stage=kind,
                goal=self.work.active,
                page_start=page,
                labels=labels,
                program_options=[
                    {"index": i, "arguments": item.data}
                    for i, item in enumerate(visible) if item.kind == "program"
                ],
                index=index,
                selected=choice.kind,
                label=choice.label,
                option_count=len(visible),
                **({"skill_rule": rule} if rule else {}),
            )
            if choice.kind == "more":
                page += n
                continue
            return None if choice.kind == "gap" else choice

    def local(self, endpoint, reason):
        self.trace.add("handoff", goal=self.work.active, tool=endpoint, reason=reason)
        return self.local_action(endpoint)

    def answers(self):
        text = self.work.current.text
        words = terms(text)
        options = {}

        def add(value, label, ref, score):
            if value is None or (isinstance(value, str) and not value.strip()):
                return
            k = key(value)
            if len(k) > 2400:
                return
            item = Choice("answer", f"{label}: {k[:180]}", (value, ref), score)
            if k not in options or score > options[k].score:
                options[k] = item

        for i, obs in enumerate(self.observed):
            if isinstance(obs.data, (str, int, float, bool)):
                add(obs.data, obs.ref + " " + obs.scope[:115], obs.ref, 8 + i / 100)
            elif isinstance(obs.data, dict) or (isinstance(obs.data, list) and len(obs.data) == 1):
                row = obs.data if isinstance(obs.data, dict) else obs.data[0]
                for k, v in fields(row):
                    if isinstance(v, (str, int, float, bool)):
                        add(v, obs.ref + "." + k, obs.ref, 2 + len(words & terms(k)) * 2 + i / 100)
            if (
                isinstance(obs.data, list)
                and obs.data
                and obs.complete
                and re.search("comma.separated", text, re.IGNORECASE)
            ):
                for k, _ in fields(obs.data[0]):
                    vals = [dict(fields(r)).get(k) for r in obs.data]
                    if all(isinstance(x, str) and len(x) < 120 for x in vals):
                        add(
                            ", ".join(vals),
                            f"{obs.ref} comma-separated {k}",
                            obs.ref,
                            6 + len(words & terms(k)),
                        )
        return sorted(options.values(), key=lambda c: -c.score)

    def delegated(self):
        text = self.work.current.text
        if not re.search(
            r"as per|do (?:as|them|what)|asked me|their (?:message|request)|its tasks|their instruction",
            text,
            re.IGNORECASE,
        ):
            return []
        result = []
        for scope in list(scopes(self.observed).values())[-5:]:
            for i, row in enumerate(scope.rows):
                for field in ("message", "body", "content", "title", "description"):
                    value = row.get(field)
                    ref = f"{scope.ref}[{i}].{field}"
                    if (
                        isinstance(value, str)
                        and len(value.strip()) >= 8
                        and not any(g.source == ref for g in self.work.goals)
                    ):
                        result.append(
                            Choice("adopt", f"Adopt requirement from {ref}: {value[:160]}", (value, ref))
                        )
        return result

    def choose_action(self):
        goal = self.work.current
        text = goal.text
        names = ranked_tools(self.tools, text, self.observed, query=self.lookup)
        external = []
        for name in names:
            params = self.tools[name]["parameters"]
            optional = set(params["properties"]) - MANAGED
            if not optional and (name, key({})) in self.last_read:
                continue
            if self.declined.get((self.work.active, name)) == len(self.observed):
                continue
            external.append(
                Choice("api", name.replace("__", ".") + " — " + self.tools[name]["description"][:120], name)
            )
        programs, table = program_choices(
            text, self.context["task"]["datetime"], self.observed, self.capabilities
        )
        programs = [p for p in programs if (self.work.active, key(p.data)) not in self.used]
        control = self.control_choices()
        delegated = self.delegated()
        # Reserve room for program and control alternatives even when hundreds of endpoints exist.
        menu = (
            control[:2]
            + programs[:3]
            + external[:6]
            + delegated[:1]
            + programs[3:6]
            + external[6:12]
            + control[2:]
            + delegated[1:]
            + programs[6:]
            + external[12:]
        )
        selected = self.ballot(
            "Which operation best advances the current outstanding requirement now?",
            menu,
            self.skills["progress"] + " " + self.skills["handoff"],
            "action",
        )
        return selected, table

    def control_choices(self):
        goal = self.work.current
        control = []
        remaining = [i for i, g in enumerate(self.work.goals) if not g.done and i != self.work.active]
        if goal.evidence and remaining:
            control.append(
                Choice(
                    "close_goal",
                    "Mark the current requirement fulfilled by its receipts and advance to the next requirement",
                    None,
                )
            )
        for i in remaining:
            g = self.work.goals[i]
            if g.after is None or self.work.goals[g.after].done:
                control.append(
                    Choice("focus", "Work on another outstanding requirement: " + g.text[:160], i)
                )
        if self.observed and not remaining:
            control.append(
                Choice(
                    "finish",
                    "Submit the final answer or finish the requested changes using the recorded evidence",
                    None,
                )
            )
        return control

    def finish_action(self):
        # For a mutation, the official default completion has no answer argument.
        answers = self.answers()
        query = bool(
            re.match(
                r"\s*(how|what|who|when|which|give me|name the|is |are )", self.instruction, re.IGNORECASE
            )
        )
        none = Choice("answer", "Finish the requested changes with no textual answer", (None, None), 0)
        if not query and self.receipts:
            answers = [none] + answers
        else:
            answers.append(none)
        pick = self.ballot(
            "Which supported result should be submitted to the user?",
            answers,
            self.skills["scope"],
            "answer",
        )
        if pick is None:
            return self.local(FINISH, "answer absent from candidate menu")
        value, ref = pick.data
        return (
            FINISH,
            [{} if value is None else {"answer": value}],
            pick.label,
            ({ref: {"answer": True}} if ref else {}),
        )

    def bind_api(self, name):
        plans = bindings(
            self.tools[name],
            self.work.current.text,
            self.context["task"]["datetime"],
            self.observed,
            self.capabilities,
        )
        plans = [
            p
            for p in plans
            if not (is_read(name) and all((name, key(a)) in self.last_read for a in p.data[0]))
        ]
        plans = [p for p in plans if not self.duplicate(name, p.data[0])]
        if len(plans) == 1 and not (set(self.tools[name]["parameters"]["properties"]) - MANAGED):
            pick = plans[0]
        else:
            pick = self.ballot(
                "Which objects, parameter values and scope should this operation use?",
                plans,
                self.skills["binding"] + " " + self.skills["scope"],
                "binding",
            )
        if pick is None:
            self.declined[(self.work.active, name)] = len(self.observed)
            return self.local(
                name, "no supported binding" if not plans else "Jev requested a local binding"
            )
        batch, sources, used = pick.data
        return name, batch, pick.label, sources, used

    def duplicate(self, name, batch):
        if is_read(name) or name == FINISH or name.split("__")[-1].startswith(("next_", "previous_")):
            return False
        return bool(batch) and all((self.work.active, name, key(a)) in self.work.effects for a in batch)

    def perform_tracked(self, op):
        name, batch, label, sources, *used = op
        if self.duplicate(name, batch):
            raise Uncovered("This exact effect already succeeded for this requirement. Use its receipt.")
        if (
            not is_read(name)
            and name != FINISH
            and not name.split("__")[-1].startswith(("next_", "previous_"))
            and (name, key(batch)) not in self.partial
        ):
            batch = [a for a in batch if (self.work.active, name, key(a)) not in self.work.effects]
        if name == FINISH and any(
            not g.done for i, g in enumerate(self.work.goals) if i != self.work.active
        ):
            raise Uncovered("Another requirement is still pending. Advance or select it before finishing.")
        before = len(self.receipts)
        start = len(self.trace.events)
        try:
            self.perform(name, batch, label, sources)
        finally:
            for e in self.trace.events[start:]:
                if e["event"] == "native_effect" and name != FINISH:
                    self.work.effects.add((self.work.active, name, key(batch[e["batch_index"]])))
            for i in range(before, len(self.receipts)):
                self.work.record(f"effect[{i}] {name}")
        for program in used[0] if used else []:
            self.trace.add(
                "program_bound", program=program, tool=name, goal=self.work.active, sources=sources
            )
        if is_read(name) and self.observed:
            self.work.record(self.observed[-1].ref)
        if not is_read(name) and name != FINISH:
            self.trace.add("work_state", requirements=self.work.view())
        self.work.current.last_error = ""

    def execute_task(self, library):
        self.initialize_native({})
        self.capabilities = library["programs"]
        self.skills = library["skills"]
        self.work = WorkState(self.instruction)
        self.used = set()
        self.declined = {}
        self.trace.add("work_state", requirements=self.work.view())
        while not self.done:
            try:
                pick, table = self.choose_action()
                if pick is None:
                    op = self.local(None, "Jev requested an uncovered action")
                elif pick.kind == "program":
                    args = pick.data
                    self.used.add((self.work.active, key(args)))
                    result = apply_program(
                        args, table, self.work.current.text, self.context["task"]["datetime"]
                    )
                    refs = args.get("refs", [args.get("ref")]) + (
                        [args["other"]] if "other" in args else []
                    )
                    sources = {r: {"input": True} for r in refs if r}
                    complete = all(table[r].complete for r in refs if r in table)
                    self.observe(
                        "program:" + args["name"], result, pick.label, complete=complete, sources=sources
                    )
                    self.trace.add(
                        "program_run",
                        program=args["name"],
                        arguments=args,
                        output=self.observed[-1].ref,
                        goal=self.work.active,
                    )
                    self.work.record(self.observed[-1].ref)
                    self.work.current.last_error = ""
                    continue
                elif pick.kind == "adopt":
                    self.work.add(*pick.data)
                    self.trace.add("work_state", requirements=self.work.view())
                    continue
                elif pick.kind == "focus":
                    self.work.active = pick.data
                    continue
                elif pick.kind == "close_goal":
                    self.work.close_current()
                    self.trace.add("work_state", requirements=self.work.view())
                    continue
                elif pick.kind == "finish":
                    op = self.finish_action()
                elif pick.kind == "bound_api":
                    name, plan = pick.data
                    batch, sources, used = plan.data
                    op = name, batch, pick.label, sources, used
                elif pick.kind == "local_api":
                    op = self.local(pick.data, "generate the selected tool's missing binding")
                else:
                    op = self.bind_api(pick.data)
                if op:
                    self.perform_tracked(op)
            except (ValueError, TypeError, Uncovered) as exc:
                self.notices.append(str(exc)[:350])
                self.trace.add("native_feedback", reason=self.notices[-1])
                self.work.current.last_error = self.notices[-1]

    def summarize(self, *args):
        result = super().summarize(*args)
        events = self.trace.events
        result["protocol"] = "receipt_jev_pilot"
        result["native_ballots"] = sum(e["event"] == "jev_choice" for e in events)
        result["program_use"] = {
            p: sum(e["event"] in ("program_run", "program_bound") and e.get("program") == p for e in events)
            for p in self.capabilities
        }
        result["handoffs"] = sum(e["event"] == "handoff" for e in events)
        return result
