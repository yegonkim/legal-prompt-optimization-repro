import unittest

import numpy as np

from scripts.export_disjoint import citation, paired
from scripts.parcel_disjoint import SPLITS, partition


class DisjointTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=f"{i}-{j}", answer="Refuted",
                          question=f"Citation: {i}\n\nOpinion:\nOpinion {i}\n\nClaim: {j}")
                     for i in range(36) for j in range(40)]

    def test_reproducible_groups(self):
        records, summary = partition(self.rows)
        self.assertEqual((records, summary), partition(self.rows))
        seen = set()
        for split, (n, size) in SPLITS.items():
            group = [r for r in records if r["split"] == split]
            self.assertEqual(len(group), size)
            keys = set(map(citation, group))
            self.assertEqual(len(keys), n)
            self.assertTrue(keys.isdisjoint(seen))
            seen.update(keys)

    def test_duplicate_text_rejected(self):
        self.rows[0]["question"] = self.rows[0]["question"].replace("Opinion 0", "Opinion 1")
        with self.assertRaisesRegex(ValueError, "Duplicate opinion"):
            partition(self.rows)

    def test_exact_swap(self):
        correct = np.ones((3, 9))
        incorrect = correct.copy()
        incorrect[:, :3] = 0
        result = paired(correct, incorrect, np.ones((1, 3)))
        self.assertEqual(result["exact_p"], 2 / 8)
        self.assertEqual(result["difference"], 1)
