import unittest

from optimizer_local_checks import evaluate_checks, normalize_checks, observed_failure


def receipt(ref, source, records, complete=True):
    return {"event": "native_observation", "ref": ref, "source": source, "value": records, "complete": complete}


def selected(ref):
    return {"event": "program_run", "program": "aggregate_rows", "arguments": {"ref": ref}}


def coverage(expected, actual, **options):
    return {"coverage": {"expected": expected, "actual": actual, **options}}


def check(spec, trace, finding=None):
    events = list(enumerate(trace, 1))
    return evaluate_checks(normalize_checks([spec]), {}, {}, {}, events=events, finding=finding)[0]


class ReceiptCoverageTests(unittest.TestCase):
    paths = {"source": "files__list", "keys": [""]}
    dates = {"source": "files__details", "keys": ["path"], "fields": ["created_at"], "occurrence": "all"}

    def test_equal_counts_with_wrong_id_or_missing_date_fail(self):
        spec = coverage([self.paths], [self.dates])
        source = receipt("r1", "files__list", ["a", "b"])
        first = receipt("r2", "files__details", {"path": "a", "created_at": "2026-01-01"})
        second = receipt("r3", "files__details", [{"path": "b", "created_at": "2026-01-01"}])
        self.assertTrue(check(spec, [source, first, second])["passed"])
        for record, extra in (({"path": "c", "created_at": "2026-01-01"}, 1), ({"path": "b"}, 0)):
            with self.subTest(record=record):
                result = check(spec, [source, first, {**second, "value": [record]}])
                self.assertIs(result["passed"], False)
                self.assertEqual((result["missing_keys"], result["extra_keys"]), (1, extra))

    def test_empty_scope_needs_complete_observations_on_both_sides(self):
        spec = coverage([self.paths], [self.dates])
        source = receipt("r1", "files__list", [])
        result = receipt("r2", "files__details", [])
        self.assertTrue(check(spec, [source, result])["passed"])
        for trace in ([source], [source, {**result, "complete": False}], [{**source, "complete": False}, result]):
            self.assertIsNone(check(spec, trace)["passed"])

    def test_rejected_binding_only_anchors_coverage_for_that_tool(self):
        source = receipt("r1", "files__list", ["a", "b"])
        handoff = {"event": "handoff", "tool": "files__details"}
        generation = {"event": "model", "operation": "generate",
                      "response": {"text": '{"arguments":{"path":{"field":"path"}},"source":"r1"}'}}
        feedback = {"event": "native_feedback", "reason": "Binding did not resolve"}
        spec = coverage([self.paths], [self.dates], parent_at=4)
        finding = {"start": 4, "end": 4}
        result = check(spec, [source, handoff, generation, feedback], finding)
        self.assertTrue(observed_failure(finding, [result]))
        self.assertEqual(result["problems"][0]["rejection"], feedback["reason"])
        unrelated = {**handoff, "tool": "files__search"}
        self.assertIsNone(check(spec, [source, unrelated, generation, feedback], finding)["passed"])
        inspection = {**generation, "response": {"text": '{"inspect":{"source":"r1","field":"path"}}'}}
        self.assertIsNone(check(spec, [source, handoff, inspection, feedback], finding)["passed"])

    def test_check_follows_first_consumed_receipt_not_a_good_unused_result(self):
        spec = coverage([{"source": "library__list", "keys": ["id"]}],
                        [{"keys": ["id"], "used_by": "aggregate_rows"}])
        source = receipt("r1", "library__list", [{"id": "a"}, {"id": "b"}])
        wrong = receipt("r2", "program:match_records", [{"id": "a"}])
        right = receipt("r3", "program:match_records", [{"id": "a"}, {"id": "b"}])
        self.assertTrue(check(spec, [source, wrong, right, selected("r3")])["passed"])
        self.assertFalse(check(spec, [source, wrong, right, selected("r2"), selected("r3")])["passed"])
        self.assertIsNone(check(spec, [wrong, right, selected("r3"), source])["passed"])

    def test_consumer_arguments_align_a_sum_even_after_unrelated_count(self):
        source = receipt("r1", "billing__list", [{"id": 1, "date": "2026-01-01"},
                                                {"id": 2, "date": "2026-02-01"}])
        filtered = receipt("r2", "program:filter_rows", [source["value"][0]])
        spec = coverage([{"source": source["source"], "keys": ["id"], "where": {"date": {"lt": "2026-02-01"}}}],
                        [{"keys": ["id"], "used_by": {"args": {"op": "sum", "field": "amount"}}}], parent_at=3)
        count = {**selected("r1"), "arguments": {"ref": "r1", "op": "count"}}
        wrong_sum = {**selected("r1"), "arguments": {"ref": "r1", "op": "sum", "field": "amount"}}
        right_sum = {**wrong_sum, "program": "another_reducer", "arguments": {**wrong_sum["arguments"], "ref": "r2"}}
        finding = {"start": 3, "end": 3}
        before = check(spec, [source, count, wrong_sum], finding)
        self.assertTrue(observed_failure(finding, [before]))
        self.assertEqual(before["operation_line"], 3)
        self.assertTrue(check(spec, [source, count, filtered, right_sum])["passed"])
        self.assertIsNone(check(spec, [source, count, filtered, wrong_sum, right_sum])["passed"])

    def test_ordered_projection_rejects_a_swap_with_identical_members(self):
        source = receipt("r1", "music__list", [{"id": 1, "score": 30}, {"id": 2, "score": 20},
                                               {"id": 3, "score": 10}])
        ranked = receipt("r2", "program:rank", source["value"][:2])
        spec = coverage([{"source": source["source"], "keys": ["id", "score"],
                          "order": {"field": "score", "descending": True}, "limit": 2}],
                        [{"source": ranked["source"], "keys": ["id", "score"]}], relation="ordered_equal")
        self.assertTrue(check(spec, [source, ranked])["passed"])
        wrong = check(spec, [source, {**ranked, "value": list(reversed(ranked["value"]))}])
        self.assertFalse(wrong["passed"])
        self.assertEqual((wrong["missing_keys"], wrong["extra_keys"], wrong["first_different_position"]), (0, 0, 1))
        gap = {"event": "jev_choice", "stage": "program_result", "selected": "gap"}
        finding = {"start": 2, "end": 2}
        spec["coverage"]["parent_at"] = 2
        self.assertTrue(observed_failure(finding, [check(spec, [source, gap], finding)]))
        self.assertIsNone(check(spec, [source, {"event": "summary"}], finding)["passed"])

    def test_pair_projection_requires_every_membership_not_only_every_song(self):
        spec = coverage([{"source": "library__playlists", "keys": ["playlist", "songs"]}],
                        [{"source": "program:match_records", "keys": ["playlist", "id"], "fields": ["released"]}])
        source = receipt("r1", "library__playlists", [{"playlist": 1, "songs": [7]}, {"playlist": 2, "songs": [7]}])
        joined = [{"playlist": 1, "id": 7, "released": "2019"}, {"playlist": 2, "id": 7, "released": "2019"}]
        self.assertTrue(check(spec, [source, receipt("r2", "program:match_records", joined)])["passed"])
        result = check(spec, [source, receipt("r2", "program:match_records", [joined[0], joined[0]])])
        self.assertIs(result["passed"], False)
        self.assertEqual(result["missing_keys"], 1)
        metadata = coverage([{"source": "library__details", "keys": ["id", "released"]}],
                            [{"source": "program:match_records", "keys": ["id", "released"]}],
                            relation="nonempty_subset")
        dates = receipt("r3", "library__details", [{"id": 7, "released": "2019"}])
        wrong_date = receipt("r2", "program:match_records", [joined[0], {**joined[1], "released": "2024"}])
        self.assertFalse(check(metadata, [dates, wrong_date])["passed"])

    def test_parent_checks_old_error_at_cited_point_and_cannot_invent_an_anchor(self):
        spec = coverage([self.paths], [{"source": "program:project_unique", "keys": ["value"]}], parent_at=2)
        finding = {"start": 2, "end": 2}
        source = receipt("r1", "files__list", ["a"])
        failed = {"event": "native_feedback", "reason": "Unknown observation field"}
        result = receipt("r2", "program:project_unique", [{"value": "a"}])
        original = [source, failed, result]
        self.assertTrue(observed_failure(finding, [check(spec, original, finding)]))
        self.assertTrue(check(spec, original)["passed"])
        self.assertIsNone(check(spec, [source, {"event": "summary"}, result], finding)["passed"])
        self.assertIsNone(check(spec, original, {"start": 1, "end": 1})["passed"])
        self.assertFalse(observed_failure(finding, [check(spec, [source, result, failed], finding)]))
        later = {"coverage": {**spec["coverage"], "parent_at": 3}}
        attempt = receipt("r3", "inspection", "a", complete=False)
        witnessed = check(later, [source, failed, attempt], {"start": 2, "end": 3})
        self.assertIs(witnessed["passed"], False)
        self.assertEqual(witnessed["operation_line"], 2)
        self.assertIsNone(check(later, [source, failed, attempt], {"start": 3, "end": 3})["passed"])


if __name__ == "__main__":
    unittest.main()
