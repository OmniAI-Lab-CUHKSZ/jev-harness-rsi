import unittest

from programs import (
    aggregate_rows,
    calendar_window,
    filter_rows,
    match_records,
    money_mentions,
    project_unique,
)
from state import WorkState


class EvidenceOperations(unittest.TestCase):
    def test_amount_keeps_each_occurrence_and_its_text(self):
        message = "Deposit $10, final total $1,054.25."
        hits = money_mentions(message)
        self.assertEqual([h["amount"] for h in hits], [10, 1054.25])
        self.assertEqual([message[s:e] for s, e in (h["span"] for h in hits)], ["$10", "$1,054.25"])

    def test_date_rollover_uses_world_clock(self):
        self.assertEqual(
            calendar_window("last month", "2023-01-12"), {"start": "2022-12-01", "end": "2022-12-31"}
        )

    def test_row_identity_and_aggregation(self):
        contacts = [{"contact_id": 1, "name": "Ann"}, {"contact_id": 2, "name": "Ann"}]
        self.assertEqual(
            match_records(contacts, "contact_id", [{"sender": {"contact_id": 2}}], "sender.contact_id"),
            [contacts[1]],
        )
        rows = [{"id": 1, "count": 2}, {"id": 2, "count": 2}, {"id": 3, "count": 1}]
        self.assertEqual(aggregate_rows(rows, "count", "max"), rows[:2])
        self.assertEqual(aggregate_rows(rows, "count", "sum"), 5)
        self.assertEqual(filter_rows(rows, "count", "gt", 1), rows[:2])
        self.assertEqual(project_unique([rows, rows], "id"), [1, 2, 3])

    def test_sequencing_respects_quoted_text(self):
        state = WorkState('Send "first and then second", and then call back.')
        self.assertEqual(len(state.goals), 2)
        self.assertEqual(state.goals[1].after, 0)
        state.record("sent receipt")
        state.close_current()
        self.assertEqual(state.active, 1)


if __name__ == "__main__":
    unittest.main()
