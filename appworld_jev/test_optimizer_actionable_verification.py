import ast

from optimizer_batch_verify import matching_projection
from optimizer_efficiency import direct_delegation, measure_finding
from optimizer_evidence import ExecutionEvidence
from optimizer_receipt_checks import check_coverage


def receipt(ref, source, value, **extra):
    return {"event": "native_observation", "ref": ref, "source": source, "value": value,
            "complete": True, **extra}


def test_operation_line_requires_an_executed_call_and_complete_receipt():
    start = {"event": "native_operation", "tool": "files__show"}
    call = {"event": "api", "app": "files", "api": "show", "arguments": {}, "response": {"value": "a"}}
    output = receipt("r1", "files__show", "a")
    assert ExecutionEvidence(enumerate([start, output], 1)).receipt_witness(1) is None
    assert ExecutionEvidence(enumerate([start, call], 1)).receipt_witness(1) is None
    assert ExecutionEvidence(enumerate([start, call, output], 1)).receipt_witness(1) == 3


def test_coverage_only_uses_receipts_available_before_observed_tool():
    listing = receipt("r1", "files__list", ["a", "b"])
    first = receipt("r2", "files__show", {"path": "a", "created_at": "2024-04-01"})
    second = receipt("r3", "files__show", {"path": "b", "created_at": "2024-04-02"})
    remove = {"event": "api", "app": "files", "api": "delete", "arguments": {"path": "a"}, "response": {"value": "ok"}}
    spec = {"expected": [{"source": "files__list", "keys": [""]}],
            "actual": [{"source": "files__show", "keys": ["path"], "fields": ["created_at"], "occurrence": "all"}],
            "relation": "covers", "before_tool": {"tool": "files__delete"}}
    late = check_coverage(spec, enumerate([listing, first, remove, second], 1))
    assert late["passed"] is False and late["missing_sample"] == [["b"]]
    assert check_coverage(spec, enumerate([listing, first, second, remove], 1))["passed"] is True
    assert check_coverage(spec, enumerate([listing, first, second], 1))["checkpoint_missing"] is True


def test_earlier_receipts_can_prove_missing_members_at_the_cited_later_boundary():
    first = receipt("r1", "files__show", {"path": "a", "created_at": "2024-04-01"})
    listing = receipt("r2", "files__list", ["a", "b"])
    attempt = {"event": "native_generated_binding", "tool": "files__delete"}
    spec = {"expected": [{"source": "files__list", "keys": [""]}],
            "actual": [{"source": "files__show", "keys": ["path"], "fields": ["created_at"], "occurrence": "all"}],
            "relation": "covers", "parent_at": 3}
    proof = check_coverage(spec, enumerate([first, listing, attempt], 1), {"start": 2, "end": 3})
    assert proof["passed"] is False and proof["matched_keys"] == 1 and proof["operation_line"] == 3


def test_missing_projection_ordinal_reuses_the_complete_same_input_proof():
    listing = receipt("r1", "files__list", ["a", "b"])
    output = receipt("r2", "program:project_unique", [{"path": ["a", "b"]}])
    run = {"event": "program_run", "program": "project_unique", "arguments": {"refs": ["r1"]}, "output": "r2"}
    spec = {"expected": [{"source": "files__list", "keys": [""]}],
            "actual": [{"source": "program:project_unique", "keys": ["path"], "occurrence": 2}],
            "relation": "unique_equal"}
    evidence = ExecutionEvidence(enumerate([listing, output, run], 1))
    absent = check_coverage(spec, (), evidence=evidence)
    assert absent["passed"] is None and absent["output_missing"]
    result = matching_projection([{"coverage": spec}], [absent], evidence, {}, {}, None)
    assert result[0:2] == ("program:project_unique", 1) and result[2][0]["observed_keys"] == 2
    wrong_input = {**run, "arguments": {"refs": ["unrelated"]}}
    evidence = ExecutionEvidence(enumerate([listing, output, wrong_input], 1))
    assert matching_projection([{"coverage": spec}], [absent], evidence, {}, {}, None) is None


def test_efficiency_feedback_distinguishes_correctness_alignment_and_cost():
    def episode(recipient, cost):
        return list(enumerate((
            {"event": "native_effect", "tool": "sms__send", "effect": {"recipient": recipient}},
            {"event": "model", "operation": "decide", "request": {"purpose": "finalize"},
             "response": {"input_tokens": cost, "output_tokens": 2}},
            {"event": "summary"}), 1))

    finding = {"after": 1, "through": 3, "kind": "saving"}
    parent = episode("a", 10)
    rejected = measure_finding(finding, parent, episode("b", 0), {}, False)
    assert rejected["status"] == "official_outcome_failed"
    unaligned = measure_finding(finding, parent, episode("b", 0), {}, True)
    assert unaligned["status"] == "endpoints_unmatched"
    costly = measure_finding(finding, parent, episode("a", 10), {}, True)
    assert costly["status"] == "matched_without_saving" and costly["cost"]["candidate"]["calls"][0]["line"] == 2
    assert measure_finding(finding, parent, episode("a", 2), {}, True)["verdict"] == "saved"


def test_identical_paid_work_relocated_outside_the_interval_is_still_charged():
    paid = {"event": "model", "operation": "decide", "request": {"purpose": "finish"},
            "response": {"input_tokens": 20, "output_tokens": 2}}
    mark = {"event": "native_effect", "tool": "files__write", "effect": {"path": "a"}}
    summary = {"event": "summary"}
    parent = list(enumerate([mark, paid, summary], 1))
    revised = list(enumerate([paid, mark, summary], 1))
    result = measure_finding({"after": 1, "through": 3, "kind": "saving"}, parent, revised, {}, True)
    assert result["status"] == "cost_relocated"
    assert result["candidate_tokens_with_relocated_calls"] == 22


def test_consolidation_allows_output_adaptation_but_detects_specialized_traversal():
    def wrapper(code):
        return ast.parse("def old(rows, key):\n    return " + code).body[0]

    assert direct_delegation(wrapper("common(rows)"), "common")
    assert direct_delegation(wrapper("[{'value': v, key: v} for v in common(rows)]"), "common")
    assert not direct_delegation(wrapper("[{'value': v} for v in common(rows) if v]"), "common")
    assert not direct_delegation(wrapper("project_elsewhere(rows)"), "common")
