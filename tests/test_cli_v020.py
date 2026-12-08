"""Public command examples and exact JSON for the single-equation calculators."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import unittest

from understanding_v2.cli import main


def evaluate(*argv):
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        code = main(argv)
    if code != 0:
        raise RuntimeError(f"Command failed with exit code {code}")
    return json.loads(stdout.getvalue())


class SingleEquationCommands(unittest.TestCase):
    def test_upkeep_default_and_horizon_alias(self):
        data = evaluate("upkeep", "--exceptions", "5", "--H", "8")
        self.assertEqual((data["patch_total"], data["split_total"]), (15, 12))
        self.assertEqual(data["k_boundary"]["first_strict_split_integer"], 5)

    def test_custom_structure_changes_the_winner(self):
        data = evaluate("upkeep", "--split-edit", "100", "--patch-base", "1")
        self.assertEqual(data["optimal_actions"], ["patch"])

    def test_exact_confirmation_reports_policy_and_ties(self):
        data = evaluate("confirm", "--nu", "2/5", "--exact")
        self.assertEqual(data["gross_value"], "1/50")
        self.assertEqual(data["optimal_paid_cost"], "19/100")
        self.assertEqual(data["paid_break_even_nu"], [["1/2", "1/2"], [1, 1]])

    def test_confirmation_informative_zero_interval(self):
        data = evaluate("confirm", "--nu", "0.7")
        self.assertTrue(data["statistically_informative"])
        self.assertEqual(data["gross_value"], 0)
        self.assertEqual(data["free_zero_interval"], [0.6, 0.975])

    def test_bellman_short_and_long(self):
        short = evaluate("bellman", "--horizon", "2", "--exact")
        long = evaluate("bellman", "--horizon", "8", "--exact")
        self.assertEqual((short["optimal_actions"], short["optimal_cost"]), (["patch"], "15/2"))
        self.assertEqual((long["optimal_actions"], long["optimal_cost"]), (["check"], 10))
        self.assertEqual(long["after_check"]["bad"]["optimal_actions"], ["split"])

    def test_all_three_honor_bilingual_option(self):
        for name in ("upkeep", "confirm", "bellman"):
            with self.subTest(command=name):
                cn = evaluate("--lang", "cn", name)
                self.assertEqual(cn, evaluate(name, "--lang", "cn"))
                self.assertNotEqual(cn["explanation"], evaluate(name)["explanation"])

    def test_invalid_prices_and_probabilities_exit_cleanly(self):
        for args in (("upkeep", "--beta", "-1"), ("confirm", "--q", "1.01"),
                     ("bellman", "--check-fee", "NaN")):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                main(args)
            self.assertEqual(exc.exception.code, 2)
