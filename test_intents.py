import unittest

from intents import split


class IntentSplit(unittest.TestCase):
    def test_normalization(self):
        rows = [
            {"instruction": msg, "intent": "refund"}
            for msg in ("Refund me!", "REFUND me", "  ")
        ]
        self.assertEqual(sum(map(len, split(rows).values())), 1)

    def test_repeatable_membership(self):
        rows = [{"instruction": f"Order {i}", "intent": "status"} for i in range(200)]
        forward = split(rows)
        backward = split(reversed(rows))
        self.assertEqual(sum(map(len, forward.values())), 200)
        for key, values in forward.items():
            self.assertTrue(values)
            self.assertEqual(set(values), set(backward[key]))
