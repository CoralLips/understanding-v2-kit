"""Independent small-problem oracles, boundaries, and public examples for Layer 1."""

import unittest
from itertools import combinations, product
from math import inf

from understanding_v2.layer1 import (
    Probe, Understanding, compare_routes, diagnose, minimum_grounding, parity_example,
)


def independent_by_depth(target_mask, query_masks):
    """Bottom-up feasibility, independent of the production minimax recursion.

    Start from all monochromatic world subsets and close one tree level at
    a time. Shared yes/no replies cannot be chosen with knowledge of the world.
    """
    full = 15
    feasible = {mask for mask in range(1, 16)
                if mask & target_mask in (0, mask)}
    for depth in range(4):
        if full in feasible:
            return depth
        prev = feasible
        feasible = prev | {
            mask for mask in range(1, 16)
            if any(mask & query in prev and mask & (full ^ query) in prev
                   for query in query_masks)
        }
    return inf


class TestStaticGrounding(unittest.TestCase):
    def test_all_four_world_menus_and_targets(self):
        worlds = (0, 1, 2, 3)
        # Up to swapping the answers, there are seven informative binary checks.
        masks = range(1, 8)
        counts = [0, 0, 0]
        for size in range(8):
            for chosen in combinations(masks, size):
                probes = [Probe(str(q), tuple((q >> i) & 1 for i in worlds))
                          for q in chosen]
                U = Understanding(worlds, probes)
                for truth in range(16):
                    target = [(truth >> i) & 1 for i in worlds]
                    plan = minimum_grounding(U, target)
                    self.assertEqual(plan.depth, independent_by_depth(truth, chosen))
                    if plan.depth < inf:
                        tree_runs = [plan.replay(w) for w in worlds]
                        self.assertEqual([p[0] for p in tree_runs], target)
                        self.assertEqual(max(p[1] for p in tree_runs), plan.depth)
                    pairs = [(i, j) for i, j in combinations(worlds, 2) if target[i] != target[j]]
                    fixed = min(
                        (n for n in range(size + 1)
                         for subset in combinations(chosen, n)
                         if all(any(((q >> i) ^ (q >> j)) & 1 for q in subset)
                                for i, j in pairs)),
                        default=inf,
                    )
                    counts[2 if plan.depth == inf else int(plan.depth < fixed)] += 1
        self.assertEqual(counts, [1734, 24, 290])

    def test_zero_cost_record_may_reveal_only_structure(self):
        U = Understanding(range(4), (), [("triangle",), ("triangle",), ("square",), ("square",)])
        self.assertEqual(minimum_grounding(U, [3, 3, 4, 4], 0).depth, 0)
        self.assertEqual(minimum_grounding(U, [0, 1, 0, 1]).depth, inf)

    def test_overlapping_supports_and_conditional_replay(self):
        U = Understanding(("a", "b", "c"), (), [("a",), ("a", "b"), ("b",)])
        plan = minimum_grounding(U, [1, 1, 0])
        self.assertEqual(plan.depth, inf)
        self.assertFalse(plan.within_budget)
        self.assertEqual(plan.replay("b", "a"), (1, 0))
        for world, record in (("c", "b"), ("b", "b"), ("b", "z"), ("z", "a")):
            with self.assertRaises(ValueError):
                plan.replay(world, record)
        with self.assertRaises(ValueError):
            plan.replay("b")

    def test_none_is_a_real_record_and_valid_target(self):
        U = Understanding(range(2), (), [(None,), ("b",)])
        self.assertEqual(minimum_grounding(U, [None, 17]).replay(0, None), (None, 0))

    def test_complete_table_can_be_action(self):
        U = Understanding(range(2), [Probe("orientation", (1, 0))])
        target = ((0, 1), (1, 0))
        self.assertEqual(minimum_grounding(U, target).replay(1), ((1, 0), 1))

    def test_columns_can_be_keyed_by_named_world(self):
        U = Understanding(("w1", "w2"), [Probe("read", {"w2": 1, "w1": 0})])
        plan = minimum_grounding(U, {"w2": "pick", "w1": "leave"}, G=1)
        self.assertTrue(plan.within_budget)
        self.assertEqual(plan.replay("w2"), ("pick", 1))

    def test_budget_is_not_an_oracle(self):
        U = Understanding((0, 1), [Probe("bit", (0, 1))])
        self.assertEqual(minimum_grounding(U, (0, 1), 0).depth, 1)
        self.assertFalse(minimum_grounding(U, (0, 1), 0).within_budget)
        for bad in (-1, 1.0, True, "1"):
            with self.assertRaises(ValueError):
                minimum_grounding(U, (0, 1), bad)

    def test_validation(self):
        constructors = [
            lambda: Understanding((), ()),
            lambda: Understanding((1, 1), ()),
            lambda: Understanding((0, 1), (Probe("q", (0,)),)),
            lambda: Understanding((0, 1), (Probe("q", (0, [])),)),
            lambda: Understanding((0, 1), (Probe("q", {0: 4}),)),
            lambda: Understanding((0, 1), (), [("x",), ()]),
            lambda: Understanding((0, 1), (), ["x", "y"]),
            lambda: Understanding((0, 1), (Probe("x", (1, 2)), Probe("x", (2, 1)))),
            lambda: Understanding((0, 1), (Probe("q", (0, 1), (("unknown", 0),)),)),
            lambda: Understanding((0, 1), (Probe("q", (0, 1), (("c", 0), ("c", 1))),),
                                  certificates={"c": (0, 1)}),
        ]
        for make in constructors:
            with self.subTest(make=make), self.assertRaises(ValueError):
                make()

    def test_adaptive_address_selects_needed_bit(self):
        worlds = tuple(product((0, 1), repeat=3))
        U = Understanding(worlds, [Probe(name, col) for name, col in zip("axy", zip(*worlds))])
        target = tuple(y if a else x for a, x, y in worlds)
        self.assertEqual(minimum_grounding(U, target).depth, 2)

    def test_identity_certificate_not_general_group_upper_bound(self):
        # Two disjoint swaps: knowing x=0 is enough on the identity branch.
        # A general task x AND y has a two-check worst case elsewhere.
        worlds = tuple(product((0, 1), repeat=2))
        U = Understanding(worlds, (Probe("x", (0, 0, 1, 1)), Probe("y", (0, 1, 0, 1))))
        plan = minimum_grounding(U, (0, 0, 0, 1))
        self.assertEqual(plan.replay((0, 0)), (0, 1))
        self.assertEqual(plan.depth, 2)


class TestRoutes(unittest.TestCase):
    def test_full_parity(self):
        route = parity_example()
        self.assertEqual((route.direct, route.via, route.global_depth), (4, 2, 2))
        self.assertEqual((route.first_stage, route.second_stage, route.ordered_depth), (1, 1, 2))

    def test_missing_port(self):
        route = parity_example(missing=True)
        self.assertEqual((route.direct, route.via, route.global_depth), (inf, 2, 2))

    def test_direct_tie_and_win(self):
        for width, expected in [(1, (1, 2, 1)), (2, (2, 2, 2))]:
            route = parity_example(width)
            self.assertEqual((route.direct, route.via, route.global_depth), expected)

    def test_no_probe_or_bridge(self):
        U = Understanding((0, 1), (), certificates={"M": (0, 1)})
        route = compare_routes(U, (0, 1), "M")
        self.assertEqual((route.direct, route.via, route.global_depth), (inf, inf, inf))

    def test_retain_transcript_after_certifying_scaffold(self):
        U = Understanding(range(4), [Probe("x", (0, 0, 1, 1)), Probe("y", (0, 1, 0, 1))],
                          certificates={"parity": (0, 1, 1, 0)})
        route = compare_routes(U, (0, 0, 1, 1), "parity")
        self.assertEqual((route.direct, route.via, route.ordered_depth, route.global_depth),
                         (1, 3, 2, 1))

    def test_multistep_unlock_follows_actual_answers(self):
        bits = tuple(product((0, 1), repeat=3))
        a, b, t = tuple(zip(*bits))
        probes = [Probe("a", a)]
        for value in (0, 1):
            probes.append(Probe("b" + str(value), b, (("A", value),)))
            probes.append(Probe("t" + str(value), t, (("B", value),)))
        U = Understanding(bits, probes, certificates={"A": a, "B": b})
        route = compare_routes(U, t, "A")
        self.assertEqual((route.direct, route.via, route.global_depth), (inf, inf, 3))

    def test_installed_binding_is_observed_not_omniscient_otherwise(self):
        worlds = tuple(product((0, 1), repeat=2))
        orient, value = tuple(zip(*worlds))
        probes = [Probe("head" + str(k), value, (("M", k),)) for k in range(2)]
        U = Understanding(worlds, probes, certificates={"M": orient})
        self.assertEqual(minimum_grounding(U, value).depth, inf)
        known = minimum_grounding(U, value, installed=("M",))
        self.assertEqual(known.depth, 1)
        self.assertEqual(known.replay((1, 0)), (0, 1))

    def test_implied_binding_can_be_installed_free_in_global_mode(self):
        U = Understanding((0, 1), [Probe("calibrated", (0, 1), (("M", 7),))],
                          certificates={"M": (7, 7)})
        route = compare_routes(U, (0, 1), "M")
        self.assertEqual((route.direct, route.via, route.global_depth), (inf, 1, 1))

    def test_initial_guess_cannot_install(self):
        U = Understanding((0, 1), [Probe("head", (0, 1), (("M", 1),))],
                          certificates={"M": (0, 1)})
        self.assertEqual(compare_routes(U, (0, 1), "M").global_depth, inf)

    def test_irrelevant_constant_measurement_does_not_cycle(self):
        U = Understanding(range(3), [Probe("constant", (0, 0, 0))], certificates={"M": (1, 1, 1)})
        route = compare_routes(U, (0, 1, 2), "M")
        self.assertEqual((route.direct, route.via, route.global_depth), (inf, inf, inf))

    def test_route_validation(self):
        U = Understanding(range(2), (), certificates={"M": (0, 1)})
        for cert, installed in [("X", ()), ("M", ("X",)), ("M", ("M", "M"))]:
            with self.assertRaises(ValueError):
                compare_routes(U, (0, 1), cert, installed=installed)
        for n, missing in [(0, False), (7, False), (True, False), (4, "yes")]:
            with self.assertRaises(ValueError):
                parity_example(n, missing)


class TestCoarseDiagnosis(unittest.TestCase):
    def test_first_observation_for_each_quadrant(self):
        examples = [
            {"already_executable": True},
            {"usable_bridge": False},
            {"referents_aligned": False, "alignment_suffices": True},
            {"referents_aligned": True, "verified_conflict": True},
        ]
        for expected, kwargs in enumerate(examples, 1):
            for lang in ("en", "cn", "zh"):
                with self.subTest(expected=expected, lang=lang):
                    item = diagnose(**kwargs, lang=lang)
                    self.assertEqual(item.quadrant, expected)
                    self.assertTrue(item.action)
                    self.assertTrue(item.bottleneck)

    def test_unknown_or_unverified_remains_undetermined(self):
        for kwargs in [{}, {"referents_aligned": False}, {"alignment_suffices": False},
                       {"verified_conflict": True}, {"referents_aligned": True}]:
            self.assertIsNone(diagnose(**kwargs).quadrant)

    def test_multiple_bottlenecks_are_retained(self):
        item = diagnose(usable_bridge=False, referents_aligned=True, verified_conflict=True)
        self.assertIsNone(item.quadrant)
        self.assertEqual(item.candidates, (2, 4))

    def test_inconsistent_answers_are_flagged(self):
        for observations in [
            {"already_executable": False, "referents_aligned": True, "alignment_suffices": True},
            {"already_executable": True, "verified_conflict": True},
            {"referents_aligned": True, "alignment_suffices": True, "verified_conflict": True},
        ]:
            self.assertIsNone(diagnose(**observations).quadrant)

    def test_inputs_reject_guessing(self):
        with self.assertRaises(ValueError):
            diagnose(usable_bridge="probably")
        with self.assertRaises(ValueError):
            diagnose(lang="de")


if __name__ == "__main__":
    unittest.main()
