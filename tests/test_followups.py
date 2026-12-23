import unittest

from legal_prompt_optimization.pipeline.engine import actor_diagnostics
from scripts.npd_full import compare
from scripts.oracle_analysis import summarize


class Followups(unittest.TestCase):
    def test_feedback(self):
        def record(value):
            return {"valid": value is not None, "prediction": value}

        actors = list(map(record, [10, None, 10, 5]))
        info = actor_diagnostics(actors, record(8), 8, "numeric")
        self.assertEqual(info["actor_errors_in_order"], [2, None, 2, 3])
        self.assertEqual(info["distinct_valid_predictions"], 2)
        self.assertTrue(info["judge_better_than_all_actors"])
        info = actor_diagnostics(actors, record(None), 10, "classification")
        self.assertTrue(info["judge_worse_than_best_actor"])
        self.assertEqual(info["actor_errors_in_order"], [0, None, 0, 1])

    def test_oracle(self):
        stats = summarize([(1, [1, None, 2, 2], 2), (3, [1, 1, 1, 2], 3)])
        self.assertEqual(stats["missed"], 1)
        self.assertEqual(stats["recovered"], 1)
        self.assertEqual(stats["invalid_actors"], 1)
        stats = summarize([(1, [None]*4, 1), (1, [3]*4, 2)], numeric=True)
        self.assertEqual(stats["paired_n"], 1)
        self.assertEqual(stats["judge_better_than_best"], 1)

    def test_pairing(self):
        stats = compare([5, 100, 10], [6, None, 9], 5)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["mae"], 1)
        self.assertEqual(stats["paired_constant_mae"], 2.5)
        self.assertEqual(stats["difference"], -1.5)
