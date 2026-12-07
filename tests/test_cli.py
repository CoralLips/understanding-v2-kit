"""Subprocess tests exercise the same entry point as the readme and console user."""

import json
import os
import subprocess
import sys
import unittest

from understanding_v2.cli import canonical_examples


def run_cli(*args, stdin=""):
    return subprocess.run(
        [sys.executable, "-B", "-m", "understanding_v2", *args],
        input=stdin.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=10,
        check=False,
    )


class TestCLI(unittest.TestCase):
    def output(self, *args, stdin=""):
        process = run_cli(*args, stdin=stdin)
        self.assertEqual(process.returncode, 0, process.stderr.decode("utf-8"))
        return json.loads(process.stdout.decode("utf-8"),
                          parse_constant=lambda c: self.fail("Non-JSON number: " + c))

    def test_help_lists_entry_points(self):
        r = run_cli("--help")
        self.assertEqual(r.returncode, 0)
        for name in ("diagnose", "analogy", "split", "rollback", "reproduce"):
            self.assertIn(name.encode(), r.stdout)

    def test_reproduction_is_independently_repeatable(self):
        first = run_cli("reproduce")
        self.assertEqual(first.returncode, 0, first.stderr)
        second = run_cli("reproduce")
        self.assertEqual(first.stdout, second.stdout)
        data = json.loads(first.stdout)
        self.assertEqual(data["passed"], len(data["examples"]))
        self.assertGreaterEqual(data["passed"], 20)
        self.assertEqual(data["examples"]["N2_increment_from_checks"], 2.5)
        self.assertEqual(data["examples"]["N2_selective_no_check"], 6)

    def test_same_canonical_examples_from_import(self):
        self.assertTrue(canonical_examples()["examples"]["L3_missing_direct_unreachable"])

    def test_diagnose_does_not_block_on_unpiped_user(self):
        self.assertIsNone(self.output("diagnose")["quadrant"])

    def test_chinese_lang_before_and_after_command(self):
        for args in (("--lang", "cn", "diagnose"), ("diagnose", "--lang", "cn")):
            data = self.output(*args, "--referents-aligned", "no", "--alignment-suffices", "yes")
            self.assertEqual(data["quadrant"], 3)
            self.assertIn("指", data["action"])

    def test_interview_consumes_only_unanswered_fields(self):
        answered = self.output("diagnose", "--interactive", "--already-executable", "no",
                               stdin="unknown\nyes\nno\nyes\n")
        self.assertEqual(answered["quadrant"], 4)

    def test_interview_has_clean_stdout_and_human_prompts_on_stderr(self):
        p = run_cli("diagnose", "--lang", "cn", "--interactive",
                    stdin="否\n不清楚\n是\n否\n是\n")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["quadrant"], 4)
        self.assertIn("原来的办法", p.stderr.decode("utf-8"))

    def test_partial_interview_eof_fails_promptly(self):
        p = run_cli("diagnose", "--interactive", stdin="no\n")
        self.assertEqual(p.returncode, 2)
        self.assertNotIn(b"Traceback", p.stderr)

    def test_analogy_represents_first_two_checks_and_selective_baseline(self):
        data = self.output("analogy")
        self.assertEqual(data["checks"], [0, 1])
        self.assertEqual(data["blind_utility"], -4.8)
        self.assertEqual(data["no_check_utility"], 6)
        self.assertEqual(data["optimal_utility"], 8.5)
        self.assertEqual(self.output("analogy", "--check-fee", "99")["checks"], [])

    def test_analogy_accepts_custom_families(self):
        data = self.output("analogy", "--calls", "3,5", "--bad", "0,0",
                           "--bridge-cost", "0", "--gain", "2", "--max-checks", "1")
        self.assertEqual(data["optimal_utility"], 16)
        self.assertEqual(data["checks"], [])

    def test_split_custom_horizon_and_tie(self):
        self.assertEqual(self.output("split", "--horizon", "20")["optimal"], ["patch", "split"])
        self.assertEqual(self.output("split", "--horizon", "32")["optimal"], ["split"])
        self.assertIsNone(self.output("split", "--residual", ".125")["patch_split_tie"])

    def test_rollback_custom_joint_and_static_options(self):
        base = self.output("rollback", "--horizon", "16", "--descendants", "4")
        self.assertEqual(base["joint"]["optimal_loss"], 6.6)
        self.assertEqual(base["paper_star"]["loss"], 1)
        self.assertEqual(base["paper_leaf_counterexample"]["checked"], [1])
        changed = self.output("rollback", "--descendants", "0", "--posterior", ".6",
                              "--deployment-loss", "10", "--repair-fee", "2", "--budget", "0")
        self.assertEqual(changed["replace"]["optimal"], ["replace"])
        self.assertEqual(changed["paper_star"]["checked"], [])

    def test_unreachable_routes_use_strict_json(self):
        data = self.output("routes", "--missing")
        self.assertIsNone(data["direct"])
        self.assertIn("direct", data["unreachable"])
        self.assertEqual(data["global_depth"], 2)

    def test_growth_overlap_is_not_a_whole_curve(self):
        data = self.output("growth", "--ports", "12", "--span", "4", "--readers", "2", "--shared-overlap", "4")
        self.assertAlmostEqual(data["gain"], 4 / 3)
        self.assertNotIn("optimal_spans", data)
        self.assertEqual(self.output("growth")["optimal_spans"], [4])

    def test_invalid_values_fail_cleanly(self):
        examples = [
            ("analogy", "--calls", "2", "--bad", "0,.5"),
            ("analogy", "--calls", "4,,5"),
            ("analogy", "--loss", "NaN"),
            ("split", "--horizon", "-1"),
            ("rollback", "--posterior", "1.1"),
            ("routes", "--width", "0"),
            ("growth", "--shared-overlap", "11"),
            ("diagnose", "--usable-bridge", "guess"),
        ]
        for args in examples:
            with self.subTest(args=args):
                result = run_cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(b"Traceback", result.stderr)
                self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
