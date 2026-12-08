"""Exact finite checks for the T2 thresholds and a single contingent inspection."""

from fractions import Fraction as F
from itertools import product
import unittest

from understanding_v2.bellman import bellman
from understanding_v2.upkeep import upkeep


class UpkeepTests(unittest.TestCase):
    def test_five_exceptions_eight_periods(self):
        result = upkeep(5, 8)
        self.assertEqual((result["patch_total"], result["split_total"]), (15, 12))
        self.assertEqual(result["optimal_actions"], ("split",))

    def test_first_strict_win_is_after_integer_tie(self):
        boundary = upkeep(4, 8)["k_boundary"]
        self.assertEqual(boundary, {"tie_at": 4, "split_when": "above",
                                    "first_strict_split_integer": 5})
        self.assertEqual(upkeep(4, 8)["optimal_actions"], ("patch", "split"))

    def test_noninteger_cutoff(self):
        boundary = upkeep(0, 2)["k_boundary"]
        self.assertEqual(boundary["tie_at"], 6)
        self.assertEqual(upkeep(0, 1)["k_boundary"]["tie_at"], F(34, 5))
        self.assertEqual(upkeep(0, 1)["k_boundary"]["first_strict_split_integer"], 7)

    def test_horizon_tie_and_both_sides(self):
        self.assertEqual(upkeep(3, 20)["horizon_boundary"], {"tie_at": 20, "split_when": "above"})
        self.assertEqual(upkeep(3, 19)["optimal_actions"], ("patch",))
        self.assertEqual(upkeep(3, 20)["optimal_actions"], ("patch", "split"))
        self.assertEqual(upkeep(3, 21)["optimal_actions"], ("split",))

    def test_zero_upkeep_editorial_threshold_only(self):
        result = upkeep(8, 100, 0)
        self.assertEqual(result["horizon_boundary"], {"tie_at": None, "split_when": "all_tied"})
        self.assertEqual(result["k_boundary"]["first_strict_split_integer"], 9)

    def test_maintenance_alone_reverses_choice(self):
        boundary = upkeep(0, 2, 1, patch_edit=0, split_edit=5, split_size=0)["k_boundary"]
        self.assertEqual(boundary, {"tie_at": F(5, 2), "split_when": "above",
                                    "first_strict_split_integer": 3})

    def test_equal_slopes_higher_split_cost(self):
        result = upkeep(30, 100, patch_edit=0, split_edit=1, split_size=0, split_growth=1)
        self.assertEqual(result["k_boundary"]["split_when"], "never")
        self.assertIsNone(result["k_boundary"]["first_strict_split_integer"])

    def test_reversed_exception_count_boundary(self):
        common = dict(horizon=1, beta=1, patch_base=4, patch_edit=0, patch_size=1,
                      split_edit=0, split_size=0, split_growth=3)
        self.assertEqual(upkeep(0, **common)["k_boundary"], {
            "tie_at": 2, "split_when": "below", "first_strict_split_integer": 0})
        self.assertEqual(upkeep(1, **common)["optimal_actions"], ("split",))
        self.assertEqual(upkeep(2, **common)["optimal_actions"], ("patch", "split"))
        self.assertEqual(upkeep(3, **common)["optimal_actions"], ("patch",))

    def test_reversed_horizon(self):
        result = upkeep(1, 4, 1, patch_base=4, patch_edit=0, patch_size=1,
                        split_edit=0, split_size=2)
        self.assertEqual(result["horizon_boundary"], {"tie_at": 4, "split_when": "below"})

    def test_only_zero_is_tied(self):
        result = upkeep(0, 2, 1, patch_edit=0, split_edit=0, split_size=0, split_growth=2)
        self.assertEqual(result["k_boundary"], {"tie_at": 0, "split_when": "never",
                                                "first_strict_split_integer": None})

    def test_no_nonnegative_break_even(self):
        result = upkeep(1, 2, 0, patch_base=4, split_edit=3)
        self.assertEqual(result["k_boundary"]["split_when"], "always")
        self.assertIsNone(result["k_boundary"]["tie_at"])

    def test_decimal_fraction_is_exact(self):
        result = upkeep(2, 0.3, "1/10")
        self.assertEqual(result["patch_total"], F(103, 50))

    def test_invalid_parameters(self):
        for args in ({"k": -1}, {"k": 1.5}, {"k": True}, {"horizon": "inf"},
                     {"beta": -1}, {"patch_size": -1}, {"split_edit": None},
                     {"split_growth": float("nan")}, {"patch_base": False}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                upkeep(**args)


class BellmanTests(unittest.TestCase):
    def test_short_horizon(self):
        report = bellman(2)
        self.assertEqual(report["optimal_cost"], F(15, 2))
        self.assertEqual(report["check_cost"], F(31, 4))
        self.assertEqual(report["optimal_actions"], ("patch",))

    def test_long_horizon(self):
        report = bellman(8)
        self.assertEqual(report["direct_costs"], {"keep": 40, "patch": 15, "split": 12})
        self.assertEqual(report["after_check"]["good"]["optimal_actions"], ("keep",))
        self.assertEqual(report["after_check"]["bad"]["optimal_actions"], ("split",))
        self.assertEqual(report["optimal_cost"], 10)
        self.assertEqual(report["optimal_actions"], ("check",))

    def test_tie_between_first_moves(self):
        report = bellman(8, check_fee=6)
        self.assertEqual(report["optimal_actions"], ("split", "check"))

    def test_tie_after_check(self):
        report = bellman(8, k=4)
        self.assertEqual(report["after_check"]["bad"]["optimal_actions"], ("patch", "split"))

    def test_zero_prior_branches_are_absent(self):
        for q, world, action in ((0, "good", "keep"), (1, "bad", "split")):
            report = bellman(8, q=q)
            self.assertEqual(set(report["after_check"]), {world})
            self.assertEqual(report["optimal_actions"], (action,))

    def test_zero_horizon(self):
        report = bellman(0, check_fee=0)
        self.assertEqual(report["optimal_cost"], 0)
        self.assertEqual(report["optimal_actions"], ("keep", "check"))

    def test_policy_enumeration_independent_of_solver(self):
        for k, horizon, q, fee in product(range(6), (0, 2, F(7, 3), 8),
                                         (F(0), F(1, 5), F(1, 2), F(1)), (0, F(1, 2), 4)):
            # Charge the chosen implementation separately in each hidden world.
            world_costs = [
                (0, k + F(horizon*k, 4), 8 + F(horizon, 2)),
                (2*horizon*k, k + F(horizon*k, 4), 8 + F(horizon, 2)),
            ]
            direct = [(1-q)*world_costs[0][act] + q*world_costs[1][act] for act in range(3)]
            conditional = [fee + (1-q)*world_costs[0][on_good] + q*world_costs[1][on_bad]
                           for on_good, on_bad in product(range(3), repeat=2)]
            report = bellman(horizon, k=k, q=q, check_fee=fee)
            self.assertEqual(report["check_cost"], min(conditional))
            self.assertEqual(report["optimal_cost"], min(direct + conditional))

    def test_invalid_probabilities_and_costs(self):
        for args in ({"q": "7/6"}, {"q": -0.1}, {"q": True}, {"check_fee": -1},
                     {"loss_per_exception": -2}, {"k": "5"}, {"horizon": False}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bellman(**args)


if __name__ == "__main__":
    unittest.main()
