"""Budgeted Sol calls and edits to the five online component types."""

import ast
import json
import time
from difflib import SequenceMatcher
from pathlib import Path

from optimizer_tools import read
from state import SKILL_SIGNALS, SKILL_TEXT_LIMIT


MODEL = "gpt-6.2-sol"
EFFORT = "max"
LIMITS = {
    "repair": {"turns": 24},
    "efficiency": {"turns": 24},
}
FILES = ("state.py", "programs.py", "choices.py", "semantic_choices.py", "semantic_harness.py", "harness.py")
ROLES = {"state", "programs", "candidates", "skills", "executor"}
RESOURCES = FILES + ("catalog.programs", "catalog.skills")


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    # Readers on a Windows network mount can briefly deny replacement of the destination.
    for delay in (0.1, 0.3, 1.0, 3.0, None):
        try:
            tmp.replace(path)
            return
        except PermissionError as error:
            if delay is None or getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            time.sleep(delay)


class BudgetSpent(Exception):
    pass


def phase_kind(phase):
    return phase.partition("_")[0]


def phase_limits(phase, configured):
    values = {"turns": configured.get("turns", configured.get("calls", LIMITS[phase]["turns"]))}
    # Preserve explicitly configured and archived campaigns with additional allowances.
    values.update({key: configured[key] for key in ("reads", "probes", "drafts") if key in configured})
    for key, value in values.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid {phase} {key} allowance")
    if phase == "efficiency" and "min_saving_scenarios" in configured:
        minimum = configured["min_saving_scenarios"]
        if type(minimum) is not int or minimum < 1:
            raise ValueError("min_saving_scenarios must be a positive integer")
        values["min_saving_scenarios"] = minimum
    return values


class ResponsesSol:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(max_retries=0, timeout=600)

    def parameters(self, instructions, payload):
        return dict(model=MODEL, reasoning={"effort": EFFORT}, instructions=instructions,
                    input=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    text={"format": {"type": "json_object"}})

    def generate(self, request):
        response = self.client.responses.create(**request, store=False)
        if response.model != MODEL and not response.model.startswith(MODEL + "-"):
            raise RuntimeError("Unexpected Sol model " + response.model)
        usage = response.usage
        return response.output_text, getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)


def budgeted_turn(provider, directory, turn, limits, instructions, payload):
    """Charge a started Sol turn once, even when its reply is lost on interruption."""
    if turn > limits["turns"]:
        raise BudgetSpent("Sol turn allowance exhausted")
    file = directory / f"turn_{turn:02d}.json"
    if file.exists():
        record = read(file)
        if "fault" in record:
            raise RuntimeError(record["fault"])
        return record.get("reply", {"action": "invalid", "error": "Interrupted Sol turn already counted"})
    request = provider.parameters(instructions, payload)
    save(file, {"input_tokens": None, "output_tokens": None, "reserved": True})
    output, inputs, outputs = provider.generate(request)
    try:
        reply = json.loads(output)
        if not isinstance(reply, dict):
            raise ValueError("Expected a JSON object")
    except (TypeError, ValueError) as exc:
        reply = {"action": "invalid", "error": str(exc)}
    save(file, {"input_tokens": inputs, "output_tokens": outputs, "reserved": False, "reply": reply})
    return reply


def resource_text(version, resource):
    if resource not in RESOURCES:
        raise ValueError("Unknown online resource")
    if resource in FILES:
        return (version / resource).read_text(encoding="utf8")
    return json.dumps(read(version / "catalog.json")[resource.split(".")[1]], ensure_ascii=False, indent=2)


def line_roles(name, source):
    base = {"state.py": "state", "programs.py": "programs", "harness.py": "executor"}.get(name, "candidates")
    roles = [base] * len(source.splitlines())
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef):
            continue
        role = None
        if name == "choices.py" and node.name == "apply_program":
            role = "programs"
        if name == "harness.py":
            if node.name == "skill_for":
                role = "skills"
            elif node.name == "facts":
                role = "state"
            elif node.name in {"ballot", "answers", "delegated", "choose_action", "control_choices",
                               "finish_action", "bind_api"}:
                role = "candidates"
        if name == "semantic_harness.py" and node.name in {"execute_task", "summarize"}:
            role = "executor"
        if role:
            roles[node.lineno - 1:node.end_lineno] = [role] * (node.end_lineno - node.lineno + 1)
    return roles


def changed_roles(name, old, new):
    before, after = line_roles(name, old), line_roles(name, new)
    roles = set()
    for tag, i, j, k, m in SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False).get_opcodes():
        if tag != "equal":
            roles.update(before[i:j])
            roles.update(after[k:m])
    return roles


def validate_skill_rules(skills):
    for name in ("scope", "binding", "progress", "handoff"):
        if name in skills and (not isinstance(skills[name], str) or len(skills[name]) > SKILL_TEXT_LIMIT):
            raise ValueError(f"Keep the shared {name} skill within {SKILL_TEXT_LIMIT} characters. Use a scoped rule for new advice.")
    rules = skills["rules"]
    if not isinstance(rules, dict):
        raise ValueError("Skill rules must be an object keyed by rule name")
    for name, rule in rules.items():
        if not isinstance(rule, dict):
            raise ValueError(f"Skill rule {name} needs stages, signals and text")
        stages, signals, text = (rule.get(key) for key in ("stages", "signals", "text"))
        if not isinstance(stages, list) or not stages or not all(isinstance(stage, str) and stage for stage in stages):
            raise ValueError(f"Skill rule {name} needs a nonempty list of decision stages")
        if not isinstance(signals, list) or not signals or not all(isinstance(sig, str) and sig in SKILL_SIGNALS for sig in signals):
            raise ValueError(f"Skill rule {name} needs one or more of {', '.join(sorted(SKILL_SIGNALS))}")
        if not isinstance(text, str) or not text.strip() or len(text) > SKILL_TEXT_LIMIT:
            raise ValueError(f"Skill rule {name} needs text up to {SKILL_TEXT_LIMIT} characters")


def materialize(parent, destination, edits, declared, *, base=None):
    """Apply edits to the parent or a draft, then count the resulting patch against the parent."""
    if not isinstance(declared, list) or not declared or not set(declared) <= ROLES:
        raise ValueError("Declare the online components changed by this draft")
    base = parent if base is None else base
    changes = {}
    for edit in edits:
        name = edit["resource"]
        source = changes[name] if name in changes else resource_text(base, name)
        old, new = edit["old"], edit["new"]
        if not old or source.count(old) != 1:
            raise ValueError(f"Edit needs one unambiguous original excerpt in {name}")
        changes[name] = source.replace(old, new, 1)
    catalog = read(base / "catalog.json")
    for name, source in changes.items():
        if name.startswith("catalog."):
            value = json.loads(source)
            if not isinstance(value, dict):
                raise ValueError("Expected a catalogue object")
            section = name.split(".")[1]
            if section == "skills" and ("rules" in catalog[section] or "rules" in value):
                value.setdefault("rules", {})
                validate_skill_rules(value)
            catalog[section] = value
    original_catalog = read(parent / "catalog.json")
    inferred = {name for name in ("programs", "skills") if catalog.get(name) != original_catalog.get(name)}
    sources = {name: changes[name] if name in changes else resource_text(base, name) for name in FILES}
    for name, source in sources.items():
        if base == parent and name not in changes:
            continue
        before = resource_text(parent, name)
        if before != source:
            inferred.update(changed_roles(name, before, source))
    if not inferred:
        raise ValueError("Draft has no component changes relative to the category parent")
    roles = set(declared) | inferred
    if len(roles) > 3:
        raise ValueError("More than three components in this draft relative to the category parent: " + ", ".join(sorted(roles)))
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        (destination / name).write_text(source, encoding="utf8")
    save(destination / "catalog.json", catalog)
    return sorted(roles)
