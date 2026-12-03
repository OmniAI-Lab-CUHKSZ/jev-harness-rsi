"""Outstanding requirements, actual receipts, and references into observed data."""

import re
from dataclasses import dataclass, field


SKILL_TEXT_LIMIT = 240
SKILL_SIGNALS = frozenset({"failed_step", "api_conflict", "partial_scope", "nested_records", "multiple_bindings"})


@dataclass
class Goal:
    text: str
    source: str
    after: int | None = None
    done: bool = False
    evidence: list = field(default_factory=list)
    last_error: str = ""
    last_operation: dict = field(default_factory=dict)
    selected_writes: dict = field(default_factory=dict)
    completion: tuple | None = None


def clauses(text):
    # Split only explicit sequencing, outside quoted message bodies. Leave uncertain prose intact.
    quoted = [m.span() for m in re.finditer(r'"[^"\n]*"|“[^”\n]*”', text)]
    cuts = [
        m
        for m in re.finditer(r"\b(?:and\s+then|then)\s*[, ]\s*", text, re.IGNORECASE)
        if not any(a <= m.start() < b for a, b in quoted)
    ]
    result = []
    a = 0
    for m in cuts:
        if text[a : m.start()].strip(" ,.;\n"):
            result.append((a, text[a : m.start()].strip(" ,.;\n")))
        a = m.end()
    if text[a:].strip(" ,.;\n"):
        result.append((a, text[a:].strip(" ,.;\n")))
    return result


class WorkState:
    def __init__(self, instruction):
        self.goals = []
        self.active = 0
        self.effects = set()
        self.skipped = set()
        self.rejected = {}
        for offset, text in clauses(instruction):
            self.goals.append(
                Goal(text, f"instruction@{offset}", len(self.goals) - 1 if self.goals else None)
            )
        if not self.goals:
            self.goals.append(Goal(instruction, "instruction"))

    @property
    def current(self):
        return self.goals[self.active]

    def add(self, text, ref):
        if not any(g.source == ref and g.text == text for g in self.goals):
            self.goals.append(Goal(text, ref))
            self.active = len(self.goals) - 1

    def record(self, ref):
        if ref not in self.current.evidence:
            self.current.evidence.append(ref)

    def close_current(self):
        self.current.done = True
        for i, g in enumerate(self.goals):
            if not g.done and (g.after is None or self.goals[g.after].done):
                self.active = i
                break

    def unconfirmed(self, goal, number):
        counts = {}
        for name, candidates in goal.selected_writes.items():
            remaining = sum((number, name, args) not in self.effects for args in candidates)
            if remaining:
                counts[name] = remaining
        return counts

    def view(self):
        return [
            {
                "goal": i,
                "text": g.text[:550],
                "from": g.source,
                "after": g.after,
                "status": "done" if g.done else ("current" if i == self.active else "pending"),
                "evidence": g.evidence[-4:],
                **({"last_operation": g.last_operation} if g.last_operation else {}),
                **({"unconfirmed_writes": pending} if (pending := self.unconfirmed(g, i)) else {}),
                **({"awaiting_delivery": True} if g.completion and not g.completion[-1] and not g.done else {}),
            }
            for i, g in enumerate(self.goals)
        ]
