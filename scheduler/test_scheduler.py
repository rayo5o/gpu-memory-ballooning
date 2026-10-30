"""以小規模窮舉驗證準時數量，並檢查記憶體與搬移限制。"""

import itertools
import math
import random
import unittest

from scheduler import GPU, Model, Request, place_models, schedule_requests


def model(name, demand=1, weight=10, current=None, group=None):
    return Model(name, weight, demand, 1, 1, current, group)


def request(name, cost, deadline, arrival=0):
    return Request(name, "m", arrival, cost, 1, deadline - arrival)


class PlacementTests(unittest.TestCase):
    def test_descending_demand_and_deterministic_ties(self):
        p = place_models([model("low", 1), model("high", 10), model("mid", 5)], [GPU(0, 100), GPU(1, 100)])
        self.assertEqual(p.assignments, {"high": 0, "mid": 1, "low": 1})
        self.assertEqual(p.shared_kv_bytes, {0: 90, 1: 80})
        self.assertAlmostEqual(p.kvpr[1], 6 / 80)

    def test_threshold_is_strict_and_capacity_overrides_staying(self):
        models = [model("a", 10), model("b", 1, current=0)]
        stay = place_models(models, [GPU(0, 100), GPU(1, 100)], migration_threshold=10 / 90)
        self.assertEqual(stay.assignments["b"], 0)
        move = place_models(models, [GPU(0, 100), GPU(1, 100)])
        self.assertEqual(move.migrations, (("b", 0, 1),))
        forced = place_models([model("a", 10, 80), model("b", 1, 30, 0)],
                              [GPU(0, 100), GPU(1, 100)], migration_threshold=100)
        self.assertEqual(forced.assignments["b"], 1)

    def test_insufficient_capacity_and_input_not_mutated(self):
        g = GPU(0, 100, 10)
        p = place_models([model("full", weight=90)], [g])
        self.assertIn("full", p.unplaced)
        self.assertEqual(g.capacity_bytes, 100)

    def test_explicit_tp_shards_and_zero_rate(self):
        p = place_models([model("a", 0, group="tp"), model("b", 0, group="tp")],
                         [GPU(0, 100), GPU(1, 100)])
        self.assertNotEqual(p.assignments["a"], p.assignments["b"])
        self.assertEqual(p.kvpr, {0: 0, 1: 0})

    def test_projected_mode_is_explicit_extension(self):
        models = [model("one", weight=80)]
        gpus = [GPU(0, 100), GPU(1, 200)]
        self.assertEqual(place_models(models, gpus).assignments["one"], 0)
        self.assertEqual(place_models(models, gpus, score_mode="projected").assignments["one"], 1)

    def test_invalid_inputs(self):
        for value in [0, -1, math.inf, math.nan, True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                Model("m", 1, 1, 1, value)
        for gpus in [[], [GPU(0, 1), GPU(0, 2)]]:
            with self.assertRaises(ValueError):
                place_models([], gpus)
        with self.assertRaises(ValueError):
            place_models([model("a"), model("a")], [GPU(0, 100)])
        with self.assertRaises(ValueError):
            place_models([model("a", current=2)], [GPU(0, 100)])


class RequestTests(unittest.TestCase):
    def test_removes_earlier_long_job_not_just_new_job(self):
        jobs = [request("a", 6, 6), request("b", 2, 6), request("c", 2, 6)]
        p = schedule_requests(jobs, now_s=0)
        self.assertEqual([r.request_id for r in p.accepted], ["b", "c"])
        self.assertEqual([r.request_id for r in p.deferred], ["a"])
        self.assertEqual(p.predicted_finish_s, {"b": 2, "c": 4})

    def test_absolute_deadlines_busy_gpu_and_future_arrivals(self):
        jobs = [request("ready", 2, 12, 5), request("late", 3, 8, 1), request("future", 1, 20, 11)]
        p = schedule_requests(jobs, now_s=10, busy_until_s=11)
        self.assertEqual(p.accepted, ())
        self.assertEqual([r.request_id for r in p.future], ["future"])

    def test_deadline_boundary_zero_cost_and_empty(self):
        p = schedule_requests([request("a", 2, 2), request("b", 0, 2)], now_s=0)
        self.assertEqual(len(p.accepted), 2)
        self.assertEqual(schedule_requests([], now_s=0).accepted, ())

    def test_baselines_preserve_late_requests(self):
        jobs = [request("a", 6, 6), request("b", 2, 6), request("c", 2, 6)]
        for policy in ["fcfs", "edf", "spt"]:
            self.assertEqual(len(schedule_requests(jobs, now_s=0, policy=policy).accepted), 3)

    def test_cardinality_matches_exhaustive_subsets(self):
        rng = random.Random(14)
        for _ in range(100):
            jobs = [request(str(i), rng.randrange(0, 8), rng.randrange(1, 20)) for i in range(7)]
            start = rng.randrange(0, 4)
            best = 0
            for n in range(len(jobs) + 1):
                for subset in itertools.combinations(jobs, n):
                    clock = start
                    valid = True
                    for r in sorted(subset, key=lambda r: (r.deadline_s, r.request_id)):
                        clock += r.prefill_s
                        valid &= clock <= r.deadline_s
                    if valid:
                        best = max(best, n)
            p = schedule_requests(jobs, now_s=start)
            self.assertEqual(len(p.accepted), best)
            self.assertTrue(all(p.predicted_finish_s[r.request_id] <= r.deadline_s for r in p.accepted))

    def test_reject_bad_parameters(self):
        with self.assertRaises(ValueError):
            Request("r", "m", 0, 1, 0, 1)
        r = request("r", 1, 1)
        with self.assertRaises(ValueError):
            schedule_requests([r, r], now_s=0)
        with self.assertRaises(ValueError):
            schedule_requests([r], now_s=-1)


if __name__ == "__main__":
    unittest.main()
