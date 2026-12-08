"""Checks of single-reply decisions against explicit latent-world policies."""

import unittest
from fractions import Fraction as F
from itertools import product

from understanding_v2.confirm import confirm


def world_oracle(q, t, alpha, nu):
    """Enumerate accept/reject/test plans by their loss in each actual world."""
    costs = {"good": (0, 1, t), "bad": (1, 0, t)}
    direct = min((1 - q) * costs["good"][a] + q * costs["bad"][a] for a in range(3))
    contingent = []
    for yes, no in product(range(3), repeat=2):
        good = (1 - alpha) * costs["good"][yes] + alpha * costs["good"][no]
        bad = nu * costs["bad"][yes] + (1 - nu) * costs["bad"][no]
        contingent.append((1 - q) * good + q * bad)
    return direct, min(contingent)


class ConfirmationTests(unittest.TestCase):
    def test_selective_two_stage_paper_example(self):
        result = confirm()
        self.assertEqual(result["immediate_actions"], ("test",))
        self.assertEqual(result["free_ask_cost"], F(9, 50))
        self.assertEqual(result["paid_ask_cost"], F(19, 100))
        self.assertEqual(result["gross_value"], F(1, 50))
        self.assertEqual(result["break_even_price"], F(1, 50))
        self.assertEqual(result["paid_first_actions"], ("ask",))
        self.assertEqual(result["replies"]["yes"]["optimal_actions"], ("test",))
        self.assertEqual(result["replies"]["no"]["optimal_actions"], ("reject",))

    def test_exact_free_zero_interval_and_both_paid_ties(self):
        result = confirm()
        self.assertEqual(result["free_nu_star"], F(3, 5))
        self.assertEqual(result["free_zero_interval"], (F(3, 5), F(39, 40)))
        self.assertEqual(result["paid_normal_threshold"], F(1, 2))
        self.assertEqual(result["paid_break_even_nu"], [(F(1, 2), F(1, 2)), (F(1), F(1))])
        self.assertEqual(confirm(nu="1/2")["paid_first_actions"], ("test", "ask"))

    def test_zero_decision_value_and_informative_rows(self):
        result = confirm(nu="7/10")
        self.assertTrue(result["statistically_informative"])
        self.assertEqual(result["gross_value"], 0)
        self.assertEqual(result["paid_net_gain"], F(-1, 100))
        self.assertEqual(result["paid_option_value"], 0)
        self.assertEqual(result["replies"]["yes"]["posterior_bad"], F(7, 16))
        self.assertEqual(result["replies"]["no"]["posterior_bad"], F(3, 4))
        self.assertEqual(result["informative_zero_intervals"], [
            {"lo": F(3, 5), "hi": F(9, 10), "lo_inclusive": True, "hi_inclusive": False},
            {"lo": F(9, 10), "hi": F(39, 40), "lo_inclusive": False, "hi_inclusive": True},
        ])
        self.assertFalse(confirm(nu="9/10")["statistically_informative"])

    def test_inverted_reply_is_useful(self):
        result = confirm(nu=1)
        self.assertEqual(result["free_ask_cost"], F(19, 100))
        self.assertEqual(result["replies"]["no"]["optimal_actions"], ("accept",))
        self.assertEqual(result["paid_first_actions"], ("test", "ask"))

    def test_free_questions_tie_on_an_entire_closed_interval(self):
        result = confirm(s=0, nu="9/10")
        self.assertEqual(result["paid_break_even_nu"], [result["free_zero_interval"]])
        self.assertEqual(result["paid_first_actions"], ("test", "ask"))

    def test_costlier_than_any_reply_no_paid_break_even(self):
        result = confirm(s=10)
        self.assertIsNone(result["paid_normal_threshold"])
        self.assertEqual(result["paid_break_even_nu"], [])
        self.assertEqual(result["paid_nonbeneficial_interval"], (0, 1))

    def test_skewed_prior_compares_against_immediate_acceptance(self):
        result = confirm(q="1/20", nu="9/10")
        self.assertEqual(result["immediate_cost"], F(1, 20))
        self.assertEqual(result["immediate_actions"], ("accept",))
        self.assertEqual(result["gross_value"], 0)

    def test_known_prior_can_have_unequal_rows_but_no_information(self):
        for prior, act in ((0, "accept"), (1, "reject")):
            with self.subTest(prior=prior):
                result = confirm(q=prior, alpha=0, nu=0)
                self.assertTrue(result["channel_rows_differ"])
                self.assertFalse(result["statistically_informative"])
                self.assertEqual(result["informative_zero_intervals"], [])
                self.assertEqual(result["immediate_actions"], (act,))
                self.assertEqual(result["free_zero_interval"], (0, 1))

    def test_impossible_reply_has_no_posterior_or_recommendation(self):
        result = confirm(alpha=0, nu=1)
        self.assertEqual(result["replies"]["no"], {
            "probability": 0, "posterior_bad": None, "optimal_actions": (),
        })
        self.assertFalse(result["statistically_informative"])

    def test_free_test_can_make_every_reply_immaterial(self):
        result = confirm(t=0, s=0, nu=0)
        self.assertTrue(result["statistically_informative"])
        self.assertEqual(result["free_zero_interval"], (0, 1))
        self.assertEqual(result["paid_break_even_nu"], [(0, 1)])
        self.assertEqual(result["paid_first_actions"], ("test", "ask"))

    def test_negative_nonfinite_and_out_of_range_inputs(self):
        for key, value in (("q", True), ("q", -0.1), ("alpha", "5/4"), ("nu", 2),
                           ("t", -1), ("s", "-1/20"), ("t", "NaN"), ("s", "inf")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                confirm(**{key: value})

    def test_full_domain_against_world_enumeration(self):
        for q, alpha, t, s in product((F(0), F(1, 5), F(1, 2), F(1)),
                                     (F(0), F(1, 4), F(1)),
                                     (F(0), F(1, 5), F(1, 2), F(2)),
                                     (F(0), F(1, 10), F(3))):
            endpoints = confirm(q, t, s, alpha, F(0))
            free_lo, free_hi = endpoints["free_zero_interval"]
            paid_lo, paid_hi = endpoints["paid_nonbeneficial_interval"]
            points = sorted({F(0), F(1), free_lo, free_hi, paid_lo, paid_hi, 1 - alpha})
            probes = points + [(a+b)/2 for a, b in zip(points, points[1:])]
            for nu in probes:
                with self.subTest(q=q, t=t, s=s, alpha=alpha, nu=nu):
                    direct, free = world_oracle(q, t, alpha, nu)
                    result = confirm(q, t, s, alpha, nu)
                    self.assertEqual(result["immediate_cost"], direct)
                    self.assertEqual(result["free_ask_cost"], free)
                    self.assertEqual(result["paid_option_value"], max(0, direct-free-s))
                    self.assertEqual(direct == free, free_lo <= nu <= free_hi)
                    self.assertEqual(direct <= free+s, paid_lo <= nu <= paid_hi)
                    self.assertEqual(direct == free+s, any(
                        lo <= nu <= hi for lo, hi in endpoints["paid_break_even_nu"]))
