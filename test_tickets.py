import unittest

from tickets import LABELS, prepare


class Tickets(unittest.TestCase):
    def test_split(self):
        data = prepare()
        a, b = ({r["prompt"] for r in data[k]} for k in ("train", "test"))
        self.assertFalse(a & b)
        self.assertEqual((len(a), len(b)), (18, 6))

    def test_preferences(self):
        for row in prepare()["train"]:
            self.assertNotEqual(row["chosen"], row["rejected"])
            for key in ("chosen", "rejected"):
                self.assertIn(row[key].strip(), LABELS)
