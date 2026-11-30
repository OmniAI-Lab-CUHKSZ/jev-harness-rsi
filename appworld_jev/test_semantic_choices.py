import unittest
from types import SimpleNamespace
from unittest.mock import patch

from jev_harness.runtime import Trace
from jev_harness.schema_tools import Observation
from semantic_choices import binding_options, binding_preview, return_catalog, typed_programs, with_result
from semantic_harness import SemanticReceiptHarness
from choices import Choice
from state import WorkState


CLOCK = "2023-05-18"


class SemanticChoices(unittest.TestCase):
    def test_ballot_loads_one_rule_only_when_the_current_goal_has_matching_evidence(self):
        agent = object.__new__(SemanticReceiptHarness)
        agent.work = WorkState("Compare the owned records.")
        agent.skills = {"rules": {
            "default": {"stages": ["action"], "signals": ["nested_records"], "text": "Inspect the group keys."},
            "partial": {"stages": ["action"], "signals": ["nested_records", "partial_scope"],
                        "text": "Read the remaining groups before comparing."},
        }}
        agent.trace = Trace()
        agent.facts = lambda: {}
        requests = []
        def vote(operation, **request):
            requests.append(request)
            return {"index": 0}
        agent._model = vote
        menu = [Choice("tool", "Read", "demo__read")]
        for app in ("ratings", "orders"):
            agent.work.current.evidence.clear()
            agent.observed = [Observation("r1", app + "__list", [[{"id": 1}], []], "scope", False)]
            agent.ballot("What next?", menu, "Use the current goal.", "action")
            agent.work.record("r1")
            agent.ballot("What next?", menu, "Use the current goal.", "action")
            agent.ballot("Answer?", menu, "Use the current goal.", "answer")
        expected = ["Use the current goal.", "Use the current goal. Read the remaining groups before comparing.",
                    "Use the current goal."]
        self.assertEqual([req["skill"] for req in requests], expected * 2)
        self.assertEqual([e.get("skill_rule") for e in agent.trace.events], [None, "partial", None] * 2)

    def test_new_registered_program_is_visible_and_can_be_selected_from_the_normal_menu(self):
        agent = object.__new__(SemanticReceiptHarness)
        description = "Count the distinct values of the selected field."
        agent.capabilities = {"count_distinct": {"description": description}}
        agent.skills = dict.fromkeys(("scope", "progress", "handoff"), "")
        agent.work = WorkState("How many different titles are there?")
        agent.context = {"task": {"datetime": CLOCK}}
        agent.observed, agent.used = [], set()
        agent.tools, agent.return_hints, agent.returns, agent.lookup = {}, {}, {}, ""
        agent.trace = SimpleNamespace(add=lambda *args, **kwargs: None)
        candidate = Choice("program", "Count distinct titles", {"name": "count_distinct", "ref": "r1", "field": "title"})
        stages = []

        def choose(question, choices, skill, stage, **kwargs):
            stages.append(stage)
            if stage == "action":
                browse = next(option for option in choices if option.kind == "programs")
                self.assertIn(description, browse.label)
                return browse
            return next(option for option in choices if option.kind == "program")

        agent.ballot = choose
        with patch("semantic_harness.typed_programs", return_value=([candidate], {})), \
             patch("semantic_harness.with_result", return_value=candidate):
            selected, _ = agent.choose_action()
        self.assertEqual(selected.data, candidate.data)
        self.assertEqual(stages, ["action", "program_result"])

    def test_sum_without_trigger_and_partial_collection(self):
        obs = Observation("r1", "billing__show_expenses", [{"amount": 7}, {"amount": 12}], "sent this month")
        options, table = typed_programs("Update my ledger.", CLOCK, [obs], {"aggregate_rows"})
        pick = next(o for o in options if o.data.get("op") == "sum")
        self.assertIn("→ 19", with_result(pick, table, "", CLOCK).label)
        obs.complete = False
        self.assertEqual(typed_programs("Update my ledger.", CLOCK, [obs], {"aggregate_rows"})[0], [])

    def test_matching_retains_either_side_and_previews_rows(self):
        obs = [Observation("r1", "app__requests", [{"email": "a", "request_id": 4}], "requests"),
               Observation("r2", "contacts__people", [{"email": "a", "name": "Ana"}], "contacts")]
        options, table = typed_programs("Handle these.", CLOCK, obs, {"match_records"})
        self.assertEqual({(c.data["ref"], c.data["other"]) for c in options}, {("r1", "r2"), ("r2", "r1")})
        self.assertTrue(all("1 records" in with_result(c, table, "", CLOCK).label for c in options))

    def test_optional_target_has_an_executable_effect(self):
        tool = {"name": "media__play", "description": "Play media.", "parameters": {
            "properties": {"song_id": {"type": "integer"}}, "required": []}}
        obs = [Observation("r1", "media__songs", [{"song_id": 4, "title": "A song"}], "matched songs")]
        _, table = typed_programs("Play a song.", CLOCK, obs, {})
        plans = binding_options(tool, "Play a song.", CLOCK, obs, {})
        self.assertEqual(plans[0].data[0], [{"song_id": 4}])
        self.assertIn("A song (4)", binding_preview(plans[0], table))
        self.assertIn([{}], [p.data[0] for p in plans])

    def test_ambiguous_queries_are_visible_before_execution(self):
        tool = {"name": "people__search_users", "description": "Search users.", "parameters": {
            "properties": {"query": {"type": "string"}}, "required": []}}
        agent = object.__new__(SemanticReceiptHarness)
        agent.tools = {tool["name"]: tool}
        agent.returns = {tool["name"]: {"kind": "list", "fields": ["email"]}}
        from state import WorkState
        agent.work = WorkState('Request $28 from Melissa with note "For the movie tickets".')
        agent.lookup = ""
        plans = binding_options(tool, agent.work.current.text, CLOCK, [], {})
        agent.plans_for = lambda name: plans
        option = agent.operation_option(tool["name"], {})
        self.assertEqual(option.kind, "variants")
        self.assertIn("Melissa", option.label)
        self.assertIn("For the movie tickets", option.label)
        self.assertIn("email", option.label)

    def test_public_docs_index_and_scalar_reuse(self):
        docs = {"data/api_docs/standard/a.json": {"show": {"app_name": "a", "api_name": "show",
                "method": "GET", "response_schemas": {"success": [{"amount": 123}]}}}}
        self.assertEqual(return_catalog(docs), {"a__show": {"method": "GET", "kind": "list", "fields": ["amount"]}})
        obs = [Observation("r1", "program:aggregate_rows", 19, "sum of bills")]
        tool = {"name": "billing__set_amount", "description": "Set amount.", "parameters": {
            "properties": {"amount": {"type": "number"}}, "required": ["amount"]}}
        p = binding_options(tool, "Apply the amount.", CLOCK, obs, {})[0]
        self.assertEqual(p.data[0], [{"amount": 19}])
        self.assertEqual(p.data[1]["r1"]["value_for"], "amount")


if __name__ == "__main__":
    unittest.main()
