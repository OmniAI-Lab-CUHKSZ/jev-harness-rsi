"""Jev compares grounded outcomes and can browse data sources or operations by role."""

from collections import Counter, defaultdict
import re

from choices import Choice
from harness import ReceiptHarness
from jev_harness.retrieval import terms
from jev_harness.schema_tools import MANAGED, is_read, key, ranked_tools
from programs import calendar_window, money_mentions
from semantic_choices import binding_options, binding_preview, differing_parameters, record_name, short, typed_programs, with_result


def family(choice):
    args = choice.data
    return args.get("op") if args["name"] == "aggregate_rows" else args["name"]


FAMILY_NAMES = {
    "sum": "Sum a numeric field",
    "count": "Count records in a collection",
    "min": "Select records with the smallest field value",
    "max": "Select records with the largest field value",
    "project_unique": "Collect distinct field values",
    "filter_rows": "Keep rows satisfying a comparison",
    "match_records": "Keep records matching identities in a second collection",
    "calendar_window": "Resolve dates against the task clock",
    "money_mentions": "Extract amounts and their quoted source",
}


class SemanticReceiptHarness(ReceiptHarness):
    def execute_task(self, library):
        self.returns = library["public_returns"]
        self.return_hints = {name: " ".join(doc["fields"]) for name, doc in self.returns.items()}
        super().execute_task(library)

    def summarize(self, *args):
        result = super().summarize(*args)
        result["protocol"] = "receipt_jev_semantic"
        return result

    def plans_for(self, name):
        if name not in self.plan_cache:
            plans = binding_options(self.tools[name], self.work.current.text, self.context["task"]["datetime"],
                                    self.observed, self.capabilities)
            self.plan_cache[name] = [
                p for p in plans if not self.duplicate(name, p.data[0])
                and not (is_read(name) and all((name, key(a)) in self.last_read for a in p.data[0]))
            ]
        return self.plan_cache[name]

    def returns_label(self, name):
        doc = self.returns.get(name, {})
        fields = doc.get("fields", [])
        requested = terms(self.work.current.text + " " + self.lookup)
        relevant = sorted(fields, key=lambda f: -len(terms(f) & requested))
        detail = ", ".join(relevant[:5])
        return f"{doc.get('kind', 'data')}" + (f" with {detail}" if detail else "")

    def operation_option(self, name, table, *, expand=False):
        tool = self.tools[name]
        desc = tool["description"].split(". ")[0].rstrip(".")
        title = f"{name.replace('__', '.')} — {short(desc, 75)}"
        doc = self.returns.get(name, {})
        read = is_read(name) or doc.get("method") == "GET"
        result = f" → {self.returns_label(name)}" if read else ""
        plans = self.plans_for(name)
        if not plans:
            params = [p for p in tool["parameters"].get("required", []) if p not in MANAGED]
            needs = ", ".join(params) or "new arguments"
            return Choice("local_api", f"{title}{result}. Supply {needs} using a local ReAct step", name)
        first = plans[0]
        if len(plans) == 1 or (not expand and first.score > plans[1].score):
            label = f"{title} | {binding_preview(first, table)}{result}"
            return Choice("bound_api", label, (name, first))
        changes = differing_parameters(plans)
        common = set(first.data[0][0]) - changes
        shared = binding_preview(first, table, common) if common else ""
        examples = list(dict.fromkeys(binding_preview(p, table, changes) for p in plans[:12]))[:3]
        varying = ", ".join(sorted(changes)) or "scope"
        label = f"{title} | {shared + ' | ' if shared else ''}choose {varying}: {' / '.join(short(x, 65) for x in examples)}{result}"
        return Choice("variants", label, name)

    def select_binding(self, name, table):
        plans = self.plans_for(name)
        changes = differing_parameters(plans)
        common = set(plans[0].data[0][0]) - changes
        shared = binding_preview(plans[0], table, common) if common else ""
        question = f"Which binding should {name.replace('__', '.')} use?"
        if shared:
            question += " All options use " + shared
        def render(plan):
            return Choice("bound_api", binding_preview(plan, table, changes or None), (name, plan))
        chosen = self.ballot(question, plans, self.skills["binding"], "binding", render=render)
        return chosen or Choice("local_api", "Fill the missing binding", name)

    def family_label(self, name):
        if name in FAMILY_NAMES:
            return FAMILY_NAMES[name]
        entry = self.capabilities.get(name, {}) if isinstance(self.capabilities, dict) else {}
        description = entry.get("description") if isinstance(entry, dict) else None
        return short(description or name.replace("_", " "), 88)

    def program_menu(self, programs, preview):
        choices = programs
        for key_fn, question, stage in (
            (family, "What result is needed from the available data?", "program_family"),
            (lambda p: p.data.get("ref") or ", ".join(p.data.get("refs", [])),
             "Which source has the required scope?", "program_source"),
            (lambda p: p.data.get("field") or p.data.get("left", ""),
             "Which field should the operation use?", "program_field"),
        ):
            if len(choices) <= 12:
                break
            groups = defaultdict(list)
            for c in choices:
                groups[key_fn(c)].append(c)
            if len(groups) < 2:
                continue
            options = []
            for k, group in groups.items():
                name = self.family_label(k) if stage == "program_family" else k
                options.append(Choice("group", f"{name} — e.g. {short(group[0].label, 88)}", group))
            group = self.ballot(question, options, self.skills["scope"], stage)
            if not group:
                return None
            choices = group.data
        return self.ballot("Which computed result advances the requirement?", choices,
                           self.skills["scope"], "program_result", render=preview)

    def browse_tools(self, names, table, reads):
        by_app = defaultdict(list)
        for n in names:
            read = is_read(n) or self.returns.get(n, {}).get("method") == "GET"
            if read == reads:
                by_app[n.split("__")[0]].append(n)
        if not by_app:
            return None
        if len(by_app) > 1:
            menus = []
            for app, apis in by_app.items():
                names_in_app = ", ".join(n.split("__")[1].replace("_", " ") for n in apis[:4])
                menus.append(Choice("app", f"{app} — {names_in_app}", apis))
            choice = self.ballot("Which app can supply the missing evidence?" if reads else
                                 "Which app can make the requested change?", menus, self.skills["progress"], "app")
            if not choice:
                return None
            apis = choice.data
        else:
            apis = next(iter(by_app.values()))
        options = [Choice("tool", n, n) for n in apis]
        return self.ballot("Which source and query should be read?" if reads else
                           "Which action has the intended effect?", options, self.skills["progress"], "tool",
                           render=lambda c: self.operation_option(c.data, table, expand=True))

    def rank_effects(self, names, text, clock):
        head = terms(" ".join(re.findall(r"[\w]+", text)[:7]))
        date_range = calendar_window(text, clock) if "calendar_window" in self.capabilities else None
        amounts = money_mentions(text) if "money_mentions" in self.capabilities else []
        def score(pair):
            rank, name = pair
            props = self.tools[name]["parameters"]["properties"]
            app, api = name.split("__")
            words = terms(api)
            weight = 10 / (1 + rank / 6) + 3 * len(head & words)
            if app.replace("_", "") in text.replace(" ", "").casefold():
                weight += 2
            if amounts and "amount" in props:
                weight += 4
            if date_range and any(p.startswith(("min_", "max_")) and
                                  ("date" in p or p.endswith("_at")) for p in props):
                weight += 4
            return -weight
        return [n for _, n in sorted(enumerate(names), key=score)]

    def grounded_order(self, names, text, table):
        """Rank the short list by which instruction values and named records would actually be used."""
        goal = terms(text)
        lower = text.casefold()
        def score(pair):
            rank, name = pair
            score = 8 / (1 + rank / 5)
            plans = self.plans_for(name)
            if not plans:
                return -(score - 3)
            batch, sources, _ = plans[0].data
            literal_matches = {str(v).casefold() for v in batch[0].values()
                               if type(v) in (str, int, float) and str(v).strip() and str(v).casefold() in lower}
            score += min(len(literal_matches), 4) * 1.5
            for ref, origin in sources.items():
                if ref in table and "row" in origin:
                    who = record_name(table[ref].rows[origin["row"]])
                    score += 3 * min(2, len(terms(who) & goal))
            return -score
        count = min(12, len(names))
        return [n for _, n in sorted(enumerate(names[:count]), key=score)] + names[count:]

    def choose_action(self):
        text = self.work.current.text
        clock = self.context["task"]["datetime"]
        programs, table = typed_programs(text, clock, self.observed, self.capabilities)
        programs = [c for c in programs if (self.work.active, key(c.data)) not in self.used]
        self.plan_cache = {}
        names = ranked_tools(self.tools, text, self.observed, hints=self.return_hints, query=self.lookup)
        names = self.rank_effects(names, text, clock)
        names = [n for n in names if not (
            not (set(self.tools[n]["parameters"]["properties"]) - MANAGED) and (n, key({})) in self.last_read)]
        names = self.grounded_order(names, text, table)
        def preview(c):
            return with_result(c, table, text, clock)

        # A few fully specified options on the first page; every remaining family and source is browsable.
        visible_programs, seen = [], set()
        numeric = next((c for c in programs if family(c) in ("sum", "count")), None)
        preferred = programs[:1] + ([numeric] if numeric else [])
        for c in preferred + programs:
            kind = family(c)
            if kind in seen:
                continue
            item = preview(c)
            if item:
                visible_programs.append(item)
                seen.add(kind)
            if len(visible_programs) == 3:
                break

        # Keep both evidence reads and actions accessible when their lexical ranks are close.
        top = list(dict.fromkeys(names[:3]
                                 + [n for n in names if is_read(n)][:2]
                                 + [n for n in names if not is_read(n)][:2]))
        top += [n for n in names if n not in top][:max(0, 5 - len(top))]
        # A write often names a required object whose identity a different read returns.
        needed = set()
        for n in top:
            if not is_read(n):
                needed.update(p for p in self.tools[n]["parameters"].get("required", [])
                              if p.endswith(("_id", "email", "phone_number")))
        live = {f for s in table.values() if s.rows for f in s.rows[0]}
        missing = needed - live
        provider = next((n for n in names if is_read(n) and
                         missing.intersection(self.returns.get(n, {}).get("fields", []))), None)
        if provider and provider not in top:
            top = top[:4] + [provider]
        tools = [self.operation_option(n, table) for n in top]
        navigation = [Choice("reads", "Find other evidence: choose an app and a read by the data it returns", None)]
        if programs:
            available = ", ".join(self.family_label(k) for k in dict.fromkeys(family(c) for c in programs))
            navigation.append(Choice("programs", "Other computations on the current receipts: " + available, None))
        navigation.append(Choice("writes", "Choose another official action or another binding for a change", None))
        control = self.control_choices()
        menu = tools[:2] + visible_programs + tools[2:] + control[:1] + navigation + control[1:] + self.delegated()
        self.trace.add("semantic_menu", goal=self.work.active, requirement=text, programs=len(programs),
                       program_families=dict(Counter(family(p) for p in programs)),
                       visible_programs=[p.data for p in visible_programs], sources=len(names))
        choice = self.ballot("Which proposed result or action best advances the outstanding requirement now?",
                             menu, self.skills["progress"] + " " + self.skills["handoff"], "action")
        if choice and choice.kind == "programs":
            choice = self.program_menu(programs, preview)
        elif choice and choice.kind in ("reads", "writes"):
            choice = self.browse_tools(names, table, choice.kind == "reads")
        if choice and choice.kind == "variants":
            choice = self.select_binding(choice.data, table)
        return choice, table
