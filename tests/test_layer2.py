"""Independent small-world oracles for Paper 7's finite contracts."""

import unittest
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

from understanding_v2.layer2 import (
    RollbackNetwork, analogy, binary_conflict, certified_leverage, growth_window,
    joint_plan, leaf_example, optimal_spans, rollback, split, star_example,
)


def bridge_world_oracle(calls, bad, fee, budget, g=1, loss=3, setup=2):
    """Execute the three actions in every world, before expectation and maximization."""
    best = F(0)
    for actions in product(("trust", "withhold", "check"), repeat=len(calls)):
        if actions.count("check") > budget:
            continue
        expectation = F(0)
        for world in product((False, True), repeat=len(calls)):
            mass = prod(p if broken else 1 - p for p, broken in zip(bad, world))
            score = -setup - fee * actions.count("check")
            for n, broken, action in zip(calls, world, actions):
                if action == "trust" or (action == "check" and not broken):
                    score += n * (-loss if broken else g)
            expectation += mass * score
        best = max(best, expectation)
    return best


def dag_world_oracle(network, schedule):
    """Forward-run each possible set of faults; count rework from reachable children."""
    size = len(network.parents)
    checks = dict(schedule)
    expectation = F(0)
    all_delivered = F(0)
    for world in product((False, True), repeat=size):
        mass = prod(p if bad else 1 - p for bad, p in zip(world, network.risk))
        usable = []
        for i, parents in enumerate(network.parents):
            usable.append((i in checks or not world[i]) and all(usable[j] for j in parents))
        delivered = sum(w for w, ok in zip(network.weight, usable) if ok)
        cost = sum(network.weight) - delivered + len(schedule) * network.check_fee
        for i, epoch in schedule:
            if world[i]:
                affected = {i}
                for j in range(i + 1, epoch + 1):
                    if any(p in affected for p in network.parents[j]):
                        affected.add(j)
                cost += network.repair_fee + (len(affected) - 1) * network.rebuild_fee
        expectation += mass * cost
        all_delivered += mass * delivered
    return expectation, all_delivered


def joint_world_oracle(h, d):
    """Score all policies from bits and input identities; no Bellman costs reused."""
    actions = ("inherit", "patch", "split", "abstain")
    observations = [(0, 0, F(3, 4)), (1, 0, F(1, 8)), (1, 1, F(1, 8))]
    losses = {"abstain": F(h)}
    for checked in (False, True):
        for decisions in product(actions, repeat=2 if checked else 1):
            expected = F(3 if checked else 1)
            for orientation, reversed_mark in product((0, 1), repeat=2):
                mass = F(1, 2) * (F(2, 5) if reversed_mark else F(3, 5))
                act = decisions[reversed_mark] if checked else decisions[0]
                if act == "abstain":
                    cost = F(h)
                else:
                    cost = {"inherit": 0, "patch": 1, "split": 6 + d}[act]
                    for mark, identity, frequency in observations:
                        truth = orientation ^ (int(reversed_mark) & mark)
                        flipped = mark and (act == "split" or (act == "patch" and identity == 0))
                        predicted = orientation ^ int(flipped)
                        if predicted != truth:
                            cost += 4 * h * frequency
                expected += mass * cost
            name = ("bind/check/" if checked else "bind/") + "/".join(decisions)
            losses[name] = expected
    return losses


class GrowthTests(unittest.TestCase):
    def test_cartesian_exposures(self):
        for m in range(1, 6):
            for d in range(m + 1):
                for readers in range(1, 4):
                    good = sum(all(i < m - d for i in row)
                               for row in product(range(m), repeat=readers))
                    self.assertEqual(growth_window(m, d, readers), F(d * good, m ** readers))

    def test_all_shared_port_intersections(self):
        for m in range(1, 6):
            for d in range(m + 1):
                for a, b in product(combinations(range(m), m - d), repeat=2):
                    usable = sum(x in a and x in b for x in range(m))
                    self.assertEqual(growth_window(m, d, 2, shared_overlap=usable),
                                     F(d * usable, m))

    def test_integer_optima_exhaustive(self):
        for m in range(1, 30):
            for j in range(1, 8):
                scores = [d * F(m - d, m) ** j for d in range(m + 1)]
                self.assertEqual(optimal_spans(m, j),
                                 tuple(d for d, score in enumerate(scores) if score == max(scores)))

    def test_paper_cases(self):
        self.assertEqual(optimal_spans(12, 1), (6,))
        self.assertEqual(optimal_spans(12, 2), (4,))
        self.assertEqual(growth_window(12, 4, 2), F(16, 9))
        self.assertEqual(growth_window(12, 6, 2, shared_overlap=6), 3)
        self.assertEqual(growth_window(12, 6, 2, shared_overlap=0), 0)

    def test_invalid_ports_readers_overlap(self):
        for args, kwargs in [((0, 0), {}), ((1, True), {}), ((1, 2), {}), ((1, 0, 0), {}),
                             ((4, 1, 2), {"shared_overlap": 1}), ((4, 3, 2), {"shared_overlap": 2}),
                             ((4, 1), {"shared_overlap": 3})]:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                growth_window(*args, **kwargs)


class AnalogyTests(unittest.TestCase):
    def test_paper_example(self):
        result = analogy()
        self.assertEqual(result["blind_break_even"], F(9, 40))
        self.assertEqual(result["exposure"], F(57, 200))
        self.assertEqual(result["blind_utility"], F(-24, 5))
        self.assertEqual(result["no_check_policy"], ("trust", "withhold", "withhold"))
        self.assertEqual(result["no_check_utility"], 6)
        self.assertEqual(result["incremental_check_value"], F(5, 2))
        self.assertEqual(result["optimal_utility"], F(17, 2))
        self.assertEqual(result["policy"], ("check", "check", "withhold"))

    def test_every_admissible_policy_compared(self):
        calls = (10, 6, 4)
        for probs in [(F(1, 20), F(2, 5), F(7, 10)), (F(0), F(1, 2), F(1))]:
            for price, budget in product((F(0), F(13, 10), F(10)), range(5)):
                for gain, loss in ((1, 3), (2, 5), (0, 0)):
                    actual = analogy(calls, probs, gain=gain, loss=loss, check_fee=price,
                                     max_checks=budget)["optimal_utility"]
                    self.assertEqual(actual, bridge_world_oracle(calls, probs, price, budget, gain, loss))

    def test_restricted_budget_checks_best_family(self):
        result = analogy(max_checks=1)
        self.assertEqual(result["checks"], (1,))
        self.assertEqual(result["optimal_utility"], F(83, 10))
        self.assertEqual(analogy(max_checks=0)["optimal_utility"], 6)

    def test_fee_tie_and_baseline_decline(self):
        tied = analogy((2,), (F(1, 2),), gain=1, loss=1, bridge_cost=0, check_fee=1)
        self.assertTrue(tied["decline_tied"])
        self.assertEqual(tied["policy"], ("decline",))
        self.assertEqual(tied["checks"], ())
        profitable = analogy((4,), (F(1, 4),), gain=1, loss=1, bridge_cost=0, check_fee=1)
        self.assertEqual(profitable["policy"], ("trust",))

    def test_exposure_weights_calls(self):
        result = analogy((0, 100), (0, 1))
        self.assertEqual(result["exposure"], 1)
        self.assertEqual(result["blind_status"], "loss")

    def test_demand_depends_on_status_counterexample(self):
        # Equally probable worlds: two good calls or zero bad calls. Passing
        # unconditional mean calls and family probability violates the contract.
        worlds = ((F(1, 2), 2, False), (F(1, 2), 0, True))
        mean_calls = sum(mass * n for mass, n, _ in worlds)
        bad_probability = sum(mass for mass, _, bad in worlds if bad)
        blind_actual = sum(mass * n * (-1 if bad else 1) for mass, n, bad in worlds)
        checked_actual = sum(mass * n for mass, n, bad in worlds if not bad)
        actual_gain = checked_actual - max(0, blind_actual)
        misuse = analogy((mean_calls,), (bad_probability,), gain=1, loss=1,
                         bridge_cost=0, check_fee=0)
        self.assertEqual((blind_actual, actual_gain), (1, 0))
        self.assertEqual((misuse["blind_utility"], misuse["check_values"][0]), (0, F(1, 2)))

    def test_no_value_no_calls_and_infeasible_threshold(self):
        self.assertIsNone(analogy((0,), (1,))["blind_break_even"])
        self.assertIsNone(analogy((0,), (1,))["exposure"])
        self.assertIsNone(analogy(gain=0, loss=0)["blind_break_even"])
        self.assertLess(analogy(bridge_cost=100)["blind_break_even"], 0)

    def test_leverage_conditions(self):
        self.assertEqual(certified_leverage(15, 2), F(15, 2))
        self.assertIsNone(certified_leverage(3, 0))
        self.assertEqual(certified_leverage(0, 2), 0)
        with self.assertRaises(ValueError):
            certified_leverage(1, -1)

    def test_invalid_family_table(self):
        for args, kwargs in [(((), ()), {}), (((1, 2), (1,)), {}), (((-1,), (0,)), {}),
                             (((1,), (2,)), {}), (((1,), (True,)), {}), ((), {"check_fee": -0.1}),
                             ((), {"gain": float("inf")}), ((), {"loss": float("nan")}),
                             ((), {"max_checks": F(1, 2)})]:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                analogy(*args, **kwargs)


class SplitTests(unittest.TestCase):
    def test_reference_transitions_and_rate_tie(self):
        self.assertEqual(split(4)["optimal"], ("keep", "patch"))
        self.assertEqual(split(20)["optimal"], ("patch", "split"))
        self.assertEqual(split(32)["costs"]["patch"], 9)
        self.assertEqual(split(32)["patch_split_tie"], 20)
        self.assertIsNone(split(32, residual=F(1, 8))["patch_split_tie"])
        self.assertFalse(split(32, residual=F(1, 8))["patch_split_always_tied"])

    def test_error_denominators(self):
        result = split(10, visit=F(1, 5), exception=F(1, 4), covered=F(3, 4),
                       residual=F(1, 3), loss=6, patch_cost=0, split_cost=0)
        self.assertEqual(result["costs"], {"keep": 3, "patch": F(3, 4), "split": 4})

    def test_all_horizons_and_reversed_crossing(self):
        self.assertTrue(split(9, residual=F(1, 8), patch_cost=0, split_cost=0)["patch_split_always_tied"])
        result = split(1, residual=1, patch_cost=1, split_cost=0)
        self.assertLess(result["saving_per_use"], 0)
        self.assertEqual(result["patch_split_tie"], F(4, 7))

    def test_outside_option_keep_beats_patch_and_split(self):
        result = split(1, patch_cost=2, split_cost=1, residual=0.1)
        self.assertGreater(result["costs"]["patch"], result["costs"]["split"])
        self.assertEqual(result["optimal"], ("keep",))

    def test_two_case_error_oracle(self):
        for p in (F(0), F(1, 5), F(1, 2), F(4, 5), F(1)):
            policies = [F(i, 10) for i in range(11)]
            result = binary_conflict(p)
            self.assertEqual(result["minimax_error"], min(max(q, 1 - q) for q in policies))
            self.assertEqual(result["minimum_average_error"],
                             min(p * q + (1 - p) * (1 - q) for q in policies))

    def test_invalid_inputs(self):
        for kw in ({"visit": 1.1}, {"exception": -1}, {"covered": "bad"}, {"residual": -1},
                   {"loss": -2}, {"split_cost": -1}, {"patch_cost": -2}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                split(2, **kw)
        with self.assertRaises(ValueError):
            split(-1)


class RollbackTests(unittest.TestCase):
    def test_symmetric_star(self):
        network = star_example()
        self.assertEqual(network.evaluate(((0, 0),))["loss"], 1)
        self.assertEqual(network.evaluate(((4, 4),))["loss"], F(42, 25))
        self.assertEqual(network.evaluate(((0, 4),))["loss"], F(9, 5))
        self.assertEqual(network.optimal(1)["checked"], (0,))

    def test_hub_priority_counterexample(self):
        network = leaf_example()
        self.assertEqual(network.optimal(1)["checked"], (1,))
        self.assertEqual(network.evaluate(((0, 0),))["loss"], F(69, 40))
        self.assertEqual(network.evaluate(((1, 1),))["loss"], F(11, 20))

    def test_exhaustive_timed_schedules_and_fault_worlds(self):
        # Every ordered 3-node DAG plus a diamond with two routes to the same node.
        graphs = []
        for a, b, c in product((False, True), repeat=3):
            parents = ((), (0,) if a else (), tuple(i for i, flag in enumerate((b, c)) if flag))
            graphs.append(RollbackNetwork(parents, (0.2, 0.4, 0.3), (2, 1, 3)))
        graphs.append(RollbackNetwork(((), (0,), (0,), (1, 2)), [F(1, 5)] * 4, (1, 2, 2, 1)))
        for graph in graphs:
            n = len(graph.parents)
            minima = {}
            for size in range(n + 1):
                losses = []
                for selected in combinations(range(n), size):
                    for epochs in product(*(range(i, n) for i in selected)):
                        schedule = tuple(zip(selected, epochs))
                        loss, delivery = dag_world_oracle(graph, schedule)
                        actual = graph.evaluate(schedule)
                        self.assertEqual(actual["loss"], loss)
                        self.assertEqual(actual["delivered"], delivery)
                        losses.append(loss)
                minima[size] = min(losses)
                self.assertEqual(graph.optimal(size)["loss"], min(minima.values()))

    def test_no_checks_when_fees_too_high_or_indifferent(self):
        for fee in (0, 1):
            graph = RollbackNetwork(((), (0,)), (0, 0), (1, 1), check_fee=fee)
            self.assertEqual(graph.optimal(12)["checked"], ())

    def test_descendant_count_in_diamond(self):
        graph = RollbackNetwork(((), (0,), (0,), (1, 2)), (1, 0, 0, 0), (0, 0, 0, 0),
                                check_fee=0, repair_fee=0, rebuild_fee=2)
        self.assertEqual(graph.evaluate(((0, 3),))["expected_repair_cost"], 6)

    def test_repair_threshold_equality_and_zero_harm(self):
        self.assertEqual(rollback(4, F(1, 2), 10)["optimal"], ("keep", "replace"))
        self.assertEqual(rollback(0, F(7, 20), 10)["optimal"], ("replace",))
        self.assertEqual(rollback(4, F(7, 20), 10)["optimal"], ("keep",))
        result = rollback(0, 0, 0, repair_fee=0)
        self.assertIsNone(result["break_even"])
        self.assertEqual(result["optimal"], ("keep", "replace"))
        self.assertGreater(rollback(9, 1, 1)["break_even"], 1)

    def test_degenerate_graph_and_certain_fault(self):
        self.assertEqual(RollbackNetwork((), (), ()).optimal(1)["loss"], 0)
        graph = RollbackNetwork(((),), (1,), (1,), check_fee=0, repair_fee=0)
        self.assertEqual(graph.optimal(1)["delivered"], 1)

    def test_invalid_topology_and_timing(self):
        for parents, risks, weights in [(((0,),), (1,), (1,)), (((), (1,)), (0, 1), (1, 1)),
                                        (((), (0, 0)), (0, 1), (1, 1)), (((),), (1, 1), (1,))]:
            with self.subTest(parents=parents), self.assertRaises(ValueError):
                RollbackNetwork(parents, risks, weights)
        for schedule in (((1, 0),), ((0, 5),), ((1, 1), (1, 2)), ((False, 1),), ((1,),)):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                star_example().evaluate(schedule)
        with self.assertRaises(ValueError):
            star_example().optimal(-1)


class JointTests(unittest.TestCase):
    def test_every_policy_in_four_worlds(self):
        for h, d in product(range(17), range(6)):
            by_policy = joint_world_oracle(h, d)
            self.assertEqual(len(by_policy), 21)
            best = min(by_policy.values())
            result = joint_plan(h, d)
            self.assertEqual(result["optimal_loss"], best)
            self.assertEqual(set(result["optimal_policies"]),
                             {name for name, value in by_policy.items() if value == best})

    def test_nonzero_time_and_rebuild_change_remedy(self):
        self.assertEqual(joint_plan(16, 0)["optimal_loss"], F(27, 5))
        self.assertEqual(joint_plan(16, 0)["optimal_policies"], ("bind/check/inherit/split",))
        self.assertEqual(joint_plan(16, 4)["optimal_loss"], F(33, 5))
        self.assertEqual(joint_plan(16, 4)["optimal_policies"], ("bind/check/inherit/patch",))

    def test_joint_closed_form_over_grid(self):
        for h, d in product(range(40), range(10)):
            expected = min(h, 1 + F(2 * h, 5), 3 + F(2, 5) * min(h, 1 + F(h, 2), 6 + d))
            self.assertEqual(joint_plan(h, d)["optimal_loss"], expected)

    def test_whole_task_outside_option_is_a_material_restriction(self):
        # In an enlarged menu, after binding, abstain only on visible marked items.
        h = 8
        self.assertLess(1 + F(h, 4), joint_plan(h, 0)["optimal_loss"])

    def test_horizon_zero_and_invalid_counts(self):
        self.assertEqual(joint_plan(0, 1)["optimal_policies"], ("abstain",))
        with self.assertRaises(ValueError):
            joint_plan(-1, 0)
        with self.assertRaises(ValueError):
            joint_plan(1, 0.1)


if __name__ == "__main__":
    unittest.main()
