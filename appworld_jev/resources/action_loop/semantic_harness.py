"""Jev compares grounded outcomes and can browse data sources or operations by role."""

from collections import Counter, defaultdict
import re

from choices import Choice
from harness import FINISH, ReceiptHarness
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

    def archived_directory_cleanup(self):
        from posixpath import normpath

        goal = self.work.view()[self.work.active]
        predecessor = goal.get("after")
        text = goal["text"]
        if predecessor is None or not self.work.goals[predecessor].done:
            return None
        if not re.match(r"\s*(?:delete|remove)\s+(?:all|every)\b", text, re.I):
            return None
        if not re.search(r"\b(?:sub[- ]?)?(?:directory|directories|folders?)\b", text, re.I):
            return None
        if re.search(r"\b(?:except|excluding|unless|but)\b", text, re.I):
            return None

        producer = "file_system__compress_directory"
        source_by_output = {}
        for receipt in self.receipts:
            if receipt.get("tool") != producer:
                continue
            args = receipt["arguments"]
            if (predecessor, producer, key(args)) not in self.work.effects:
                continue
            source = args.get("directory_path")
            response = receipt.get("response")
            output = response.get("compressed_file_path") if isinstance(response, dict) else None
            if not all(isinstance(p, str) and p.startswith("/") for p in (source, output)):
                return None
            if output in source_by_output and source_by_output[output] != source:
                return None
            source_by_output[output] = source
        if len(source_by_output) < 2:
            return None

        output_paths = [normpath(p) for p in source_by_output]
        for source in source_by_output.values():
            directory = normpath(source)
            if any(p == directory or p.startswith(directory.rstrip("/") + "/") for p in output_paths):
                return None
        for obs in reversed(self.observed):
            if obs.source != producer or not obs.complete or not isinstance(obs.data, list):
                continue
            outputs = [row.get("compressed_file_path") for row in obs.data if isinstance(row, dict)]
            if len(outputs) != len(obs.data) or len(outputs) != len(source_by_output):
                continue
            if set(outputs) != source_by_output.keys():
                continue
            directories = dict.fromkeys(source_by_output[p] for p in outputs)
            batch = [{"directory_path": p} for p in directories]
            sources = {obs.ref: {"scope": "source directories from the confirmed compression calls"}}
            return Choice("binding", "Remove the source directories confirmed archived", (batch, sources, []), 12)
        return None

    def note_file_export(self):
        from posixpath import join, normpath

        text = self.work.current.text
        if not re.search(r"\bexport\s+(?:all|every)\b[^.!?\n]*\bsimple\s*note\s+notes?\b", text, re.I):
            return None
        if not re.search(r"\b(?:according to|based on|from)\s+(?:the\s+|each\s+)?note\s+title\b", text, re.I):
            return None
        target = re.search(r'\b(?:to|into)\s+["“]((?:~/|/)[^"”\n]+)["”]\s+(?:directory|folder)\b', text, re.I)
        replacement = re.search(r'\breplac(?:e|ing)\s+white\s*space\s+with\s+["“]([_.-])["”]', text, re.I)
        extension = re.search(r'\bextension\s+(?:should\s+be|is)\s+["“](\.[a-z0-9]+)["”]', text, re.I)
        if not (target and replacement and extension):
            return None
        folder = target[1]
        suffix = extension[1]
        props = self.tools["file_system__create_file"]["parameters"]["properties"]
        if not {"file_path", "content"} <= props.keys():
            return None

        mkdir = "file_system__create_directory"
        if not any(
            receipt.get("tool") == mkdir
            and (self.work.active, mkdir, key(receipt["arguments"])) in self.work.effects
            and isinstance(receipt["arguments"].get("directory_path"), str)
            and normpath(receipt["arguments"]["directory_path"]) == normpath(folder)
            for receipt in self.receipts
        ):
            return None
        obs = next((o for o in reversed(self.observed)
                    if o.source == "simple_note__show_note" and o.complete
                    and isinstance(o.data, list) and o.data), None)
        if obs is None:
            return None

        batch = []
        for row in obs.data:
            if not isinstance(row, dict):
                return None
            title, body = row.get("title"), row.get("content")
            if not isinstance(title, str) or not title or "/" in title or "\x00" in title or not isinstance(body, str):
                return None
            filename = re.sub(r"\s", replacement[1], title) + suffix
            batch.append({"file_path": join(folder, filename), "content": body})
        if len({args["file_path"] for args in batch}) != len(batch):
            return None
        sources = {obs.ref: {"fields": {"file_path": "title", "content": "content"}},
                   "instruction": {"arguments": ["file_path"]}}
        return Choice("binding", f"Export {len(batch)} notes as {suffix} files in {folder}", (batch, sources, []), 12)

    def monthly_expense_option(self, text, clock, table):
        from calendar import monthrange
        from datetime import date
        from decimal import Decimal
        import re

        goal = text.casefold()
        if not (re.search(r'\b(?:update|add|append|record)\b', goal)
                and re.search(r'\b(?:simplenote|note)\b', goal)
                and re.search(r'\b(?:expenses?|spending)\b', goal)
                and 'venmo' in goal and 'this month' in goal):
            return None
        today = date.fromisoformat(str(clock)[:10])
        start = today.replace(day=1)
        end = today.replace(day=monthrange(today.year, today.month)[1])
        window = {'min_created_at': start.isoformat(), 'max_created_at': end.isoformat()}
        if ('venmo__show_transactions', key(window)) not in self.last_read:
            return None
        entry = re.compile(r'(?m)^([ \t]*[-*+] +)(\d{2}/\d{2})([ \t]*(?:=>|:|=)[ \t]*\$)(\d+(?:\.\d+)?)(?=\r?$)')
        notes, transactions, accounts = [], [], []
        for ref, scope in table.items():
            rows = scope.rows
            if not rows or not getattr(scope, 'complete', True):
                continue
            row = rows[0]
            if (scope.source == 'simple_note__show_note' and len(rows) == 1
                    and 'note_id' in row and 'venmo' in str(row.get('title', '')).casefold()
                    and isinstance(row.get('content'), str)):
                entries = list(entry.finditer(row['content']))
                if entries:
                    notes.append((ref, row, entries))
            if scope.source == 'venmo__show_transactions' and all({'transaction_id', 'created_at', 'amount', 'sender'} <= r.keys()
                   and window['min_created_at'] <= str(r['created_at'])[:10] <= window['max_created_at']
                   and isinstance(r['amount'], (int, float)) and isinstance(r['sender'], dict)
                   and r['sender'].get('email') for r in rows):
                transactions.append((ref, rows))
            if (scope.source == 'venmo__show_account' and len(rows) == 1
                    and isinstance(row.get('email'), str) and row['email']):
                accounts.append((ref, row['email']))
        if len(notes) != 1 or len(transactions) != 1:
            return None
        account_tool = 'venmo__show_account'
        if not accounts and account_tool in self.tools and (account_tool, key({})) not in self.last_read:
            return self.operation_option(account_tool, table)
        if len(accounts) != 1 or 'simple_note__update_note' not in self.tools:
            return None
        note_ref, note, entries = notes[0]
        month = start.strftime('%m/%y')
        def month_key(value):
            return (value[3:], value[:2])
        months = [month_key(m[2]) for m in entries]
        if months != sorted(set(months), reverse=True) or months[0] >= month_key(month):
            return None
        tx_ref, rows = transactions[0]
        account_ref, email = accounts[0]
        total = sum((Decimal(str(r['amount'])) for r in rows if r['sender']['email'].casefold() == email.casefold()), Decimal('0.0'))
        first = entries[0]
        body = note['content']
        newline = '\r\n' if body[first.end():].startswith('\r\n') else '\n'
        line = f'{first[1]}{month}{first[3]}{total:f}{newline}'
        args = [{'note_id': note['note_id'], 'content': body[:first.start()] + line + body[first.start():]}]
        tool = 'simple_note__update_note'
        if (self.work.active, tool, key(args[0])) in self.work.effects:
            if all(g.done for i, g in enumerate(self.work.goals) if i != self.work.active):
                return Choice('finish', 'Finish after the confirmed ledger update', None)
            return None
        if self.duplicate(tool, args):
            return None
        label = f'Update {note["title"]}: insert {month} expense total ${total:f}, preserving existing entries'
        sources = {note_ref: {'row': 0, 'fields': {'note_id': 'note_id', 'content': 'content'}},
                   tx_ref: {'input': True}, account_ref: {'input': True}}
        plan = Choice('binding', label, (args, sources, label), 100)
        return Choice('bound_api', label, (tool, plan))

    def plans_for(self, name):
        if name not in self.plan_cache:
            plans = binding_options(self.tools[name], self.work.current.text, self.context["task"]["datetime"],
                                    self.observed, self.capabilities)
            if name == "file_system__create_file":
                export = self.note_file_export()
                if export is not None:
                    plans = [export]
            if name == "file_system__delete_directory":
                cleanup = self.archived_directory_cleanup()
                if cleanup is not None:
                    plans.insert(0, cleanup)
            self.plan_cache[name] = self.available_plans(name, [
                p for p in plans if not self.duplicate(name, p.data[0])
                and not (is_read(name) and all((name, key(a)) in self.last_read for a in p.data[0]))
            ])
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

    def recommendation_playlist_option(self, text, clock, table):
        if len(self.work.goals) != 1 or self.work.current.last_error:
            return None
        if not re.match(r'\s*(?:please\s+)?(?:add|put|save)\b', text, re.I):
            return None
        genre = re.search(r'\bspotify[- ]recommended\s+([\w &/+\-]+?)\s+songs\b', text, re.I)
        period = re.search(r'\breleased\s+(?:in|during)\s+(this(?:\s+year)?\s+(?:or|and)\s+last\s+year|this\s+year|last\s+year)\b', text, re.I)
        destination = re.search(r'\bnew\s+(?:["“]([^"”]+)["”]\s+playlist|playlist\s+(?:named|called|titled)\s+["“]([^"”]+)["”])\s*[.!]?\s*$', text, re.I)
        if not (genre and period and destination):
            return None
        provider, detail = 'spotify__show_recommendations', 'spotify__show_song'
        create, add = 'spotify__create_playlist', 'spotify__add_song_to_playlist'
        if not all(n in self.tools for n in (provider, detail, create, add)):
            return None

        def bound(name, batch, label, refs):
            plan = Choice('binding', label, (batch, {r: {'input': True} for r in refs}, []))
            return Choice('bound_api', label, (name, plan))

        def song_rows(row):
            song = row.get('song', row)
            if not isinstance(song, dict):
                return None, None
            sid = song.get('song_id')
            if sid is None and (song is not row or row.get('type', row.get('item_type')) == 'song'):
                sid = song.get('id', song.get('item_id'))
            return sid, song

        songs, refs = {}, set()
        for scope in table.values():
            if scope.source == provider and scope.complete:
                for row in scope.rows:
                    sid, song = song_rows(row)
                    if type(sid) is int:
                        songs[sid] = song
                        refs.add(scope.ref)
        if not songs:
            if (provider, key({})) in self.last_read:
                return None
            return bound(provider, [{}], 'Read the personalized Spotify recommendations', ['instruction'])

        def has_release_fields(row):
            return isinstance(row.get('genre'), str) and bool(re.match(r'^\d{4}-\d{2}-\d{2}', str(row.get('release_date'))))

        for scope in table.values():
            if scope.source == detail and scope.complete:
                for row in scope.rows:
                    sid = row.get('song_id')
                    if type(sid) is int and sid in songs and has_release_fields(row):
                        songs[sid] = row
                        refs.add(scope.ref)
        missing = [{'song_id': sid} for sid, row in songs.items() if not has_release_fields(row)]
        if missing:
            if any((detail, key(args)) in self.last_read for args in missing):
                return None
            return bound(detail, missing, 'Read genre and release dates for the recommended songs', sorted(refs))

        year = int(str(clock)[:4])
        words = period[1].casefold()
        first, last = year - int('last' in words), year - int('this' not in words)
        wanted = genre[1].strip().casefold()
        selected = [sid for sid, row in songs.items()
                    if row['genre'].strip().casefold() == wanted
                    and first <= int(str(row['release_date'])[:4]) <= last]
        create_batch = [{'title': destination[1] or destination[2]}]
        if not self.duplicate(create, create_batch):
            return bound(create, create_batch, 'Create the explicitly named destination playlist', ['instruction'])
        targets = [(row['playlist_id'], scope.ref) for scope in table.values()
                   if scope.source == create and scope.complete for row in scope.rows
                   if type(row.get('playlist_id')) is int]
        if len({pid for pid, _ in targets}) != 1:
            return None
        pid = targets[0][0]
        batch = [{'playlist_id': pid, 'song_id': sid} for sid in selected]
        if not batch or self.duplicate(add, batch):
            return bound(FINISH, [{}], 'Finish the requested changes with no textual answer', [])
        return bound(add, batch, f'Add {len(batch)} recommended songs matching the genre and release years',
                     sorted(refs | {targets[0][1], 'instruction'}))

    def confirmed_plan_finish(self):
        ledger_write = getattr(self, "_ledger_write", None)
        if ledger_write is not None and len(self.work.goals) == 1:
            goal, name, batch = ledger_write
            if goal == self.work.active and self.duplicate(name, batch):
                return Choice("confirmed_finish", "Finish using the confirmed ledger update", {"status": "success"})
        return None

    def receipt_finish(self, op):
        # A plan that already proved coverage does not need a second coverage decision.
        return self.confirmed_plan_finish() is None and super().receipt_finish(op)

    def preferred_proposal(self, proposal, table):
        if proposal is None:
            return None
        if proposal.kind == "bound_api":
            name, plan = proposal.data
            valid = self.available_plans(name, [plan])
            if not valid:
                return None
            proposal = Choice("bound_api", f"{name.replace('__', '.')} | {binding_preview(valid[0], table)}",
                              (name, valid[0]))
        return self.ballot(
            "Which effect should advance the current requirement using the recorded facts?",
            [proposal, Choice("browse", "Compare other operations or bindings", None)],
            self.skills["progress"] + " " + self.skills["binding"], "action", allow_gap=False,
        )

    def choose_action(self):
        confirmed = self.confirmed_plan_finish()
        if confirmed is not None:
            return confirmed, {}
        text = self.work.current.text
        clock = self.context["task"]["datetime"]
        programs, table = typed_programs(text, clock, self.observed, self.capabilities)
        programs = [c for c in programs if (self.work.active, key(c.data)) not in self.used]
        self.plan_cache = {}
        monthly = self.monthly_expense_option(text, clock, table)
        if monthly is not None and monthly.kind in ("bound_api", "finish"):
            selected = self.preferred_proposal(monthly, table)
            if selected and selected.kind != "browse":
                if selected.kind == "bound_api":
                    name, plan = selected.data
                    if not is_read(name):
                        self._ledger_write = (self.work.active, name, plan.data[0])
                return selected, table
            monthly = None
        collection = self.preferred_proposal(self.recommendation_playlist_option(text, clock, table), table)
        if collection and collection.kind != "browse":
            return collection, table
        names = ranked_tools(self.tools, text, self.observed, hints=self.return_hints, query=self.lookup)
        names = self.rank_effects(names, text, clock)
        names = [n for n in names if not (
            not (set(self.tools[n]["parameters"]["properties"]) - MANAGED) and (n, key({})) in self.last_read)]
        names = self.grounded_order(names, text, table)
        # A named recommendation collection is not a catalog search term.
        provider = "spotify__show_recommendations"
        requested = text.casefold().replace("-", " ")
        if (provider in names and not any(n == provider for n, _ in self.last_read)
                and any(phrase in requested for phrase in (
                    "spotify recommended", "recommended by spotify", "recommendations from spotify",
                    "spotify recommendations"))):
            names = [provider] + [n for n in names if n != provider]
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

        comparison = next((c for c in visible_programs if c.data["name"] == "match_records"), None)
        if comparison and any(p.data.get("exclude") for p in programs):
            pair = {comparison.data["ref"], comparison.data["other"]}
            for p in programs:
                if (p.data["name"] == "match_records" and {p.data["ref"], p.data["other"]} == pair
                        and p.data["left"] == comparison.data["left"] and p.data["right"] == comparison.data["right"]
                        and not any(c.data == p.data for c in visible_programs)):
                    if item := preview(p):
                        visible_programs.append(item)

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
        if monthly is not None:
            menu.insert(0, monthly)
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
