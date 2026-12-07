"""Finite concept-network decisions for Paper 7, Layer 2.

Calculations use fractions. Decimal float inputs use their displayed decimal value.
The guarantees are conditional on the stated observation, repair, and deployment
menus. These calculators do not estimate a learner's probabilities.
"""

from fractions import Fraction
from itertools import combinations
from math import prod


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        return Fraction(str(value))
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc


def _nonnegative(value, name):
    value = _number(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _prob(value, name):
    value = _number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def _count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _minimizers(values):
    best = min(values.values())
    return tuple(key for key, value in values.items() if value == best)


def growth_window(ports, span, readers=1, *, shared_overlap=None):
    """N1. Expected certified new relations when an entire payload binds or fails.

    Each reader recognizes ports-span of the equally likely ports. By default
    their exposures are independent. For two observers of the same port, pass the
    number in the intersection of their recognizable sets.
    """
    _count(ports, "ports", 1)
    _count(span, "span")
    _count(readers, "readers", 1)
    if span > ports:
        raise ValueError("span cannot exceed ports")
    known = ports - span
    if shared_overlap is None:
        return span * Fraction(known, ports) ** readers
    _count(shared_overlap, "shared_overlap")
    if readers != 2 or not max(0, 2 * known - ports) <= shared_overlap <= known:
        raise ValueError("shared_overlap must be feasible for two shared-port readers")
    return Fraction(span * shared_overlap, ports)


def optimal_spans(ports, readers=1):
    """All integer optima of the independent-exposure N1 model, including ties."""
    _count(ports, "ports", 1)
    _count(readers, "readers", 1)
    lower, remainder = divmod(ports, readers + 1)
    candidates = [lower, lower + 1] if remainder else [lower]
    gains = {d: growth_window(ports, d, readers) for d in candidates}
    best = max(gains.values())
    return tuple(d for d, gain in gains.items() if gain == best)


def certified_leverage(relations, anchors):
    """Transfer ratio for a promised, action-valid correspondence already identified.

    A zero-size determining set needs no anchors; its per-anchor ratio is undefined.
    """
    _count(relations, "relations")
    _count(anchors, "anchors")
    return Fraction(relations, anchors) if anchors else None


def analogy(calls=(10, 6, 4), bad=(0.05, 0.4, 0.7), *, gain=1, loss=3,
            bridge_cost=2, check_fee=1.3, max_checks=None):
    """N2. Check persistent independent family failures, with an outside option.

    Each perfect check reveals a family's status for all of its calls. Call counts
    are fixed or have unchanged conditional mean given the family's status. A
    detected failure is withheld at zero utility. The check fee is uniform.
    With a token cap, the positive marginal gains are ranked by their value.
    Ties prefer no purchase, then the earlier family. Whole-bridge ties prefer
    declining. The blind break-even is a cutoff on the fraction of calls outside
    the valid analogy. It can be negative or undefined. Compare checking to the
    best selective no-check policy, which may already withhold whole families.
    """
    calls = tuple(_nonnegative(n, "calls") for n in calls)
    bad = tuple(_prob(p, "bad") for p in bad)
    if not calls or len(calls) != len(bad):
        raise ValueError("supply one failure probability per family")
    gain = _nonnegative(gain, "gain")
    loss = _nonnegative(loss, "loss")
    bridge_cost = _nonnegative(bridge_cost, "bridge_cost")
    check_fee = _nonnegative(check_fee, "check_fee")
    cap = len(calls) if max_checks is None else _count(max_checks, "max_checks")

    trust = [n * ((1 - p) * gain - p * loss) for n, p in zip(calls, bad)]
    checks = [n * min((1 - p) * gain, p * loss) for n, p in zip(calls, bad)]
    candidates = sorted((i for i, value in enumerate(checks) if value > check_fee),
                        key=lambda i: -checks[i])
    selected = set(candidates[:cap])
    policy = tuple("check" if i in selected else ("trust" if plain > 0 else "withhold")
                   for i, plain in enumerate(trust))
    baseline = sum(max(0, plain) for plain in trust) - bridge_cost
    best_bridge = baseline + sum(checks[i] - check_fee for i in selected)
    total = sum(calls)
    blind = sum(trust) - bridge_cost
    return {
        "exposure": sum(n * p for n, p in zip(calls, bad)) / total if total else None,
        "blind_break_even": (gain - bridge_cost / total) / (gain + loss)
        if total and gain + loss else None,
        "blind_utility": blind,
        "blind_status": "loss" if blind < 0 else ("profit" if blind > 0 else "tie"),
        "check_values": tuple(checks),
        "no_check_utility": max(Fraction(0), baseline),
        "no_check_policy": tuple("trust" if value > 0 else "withhold" for value in trust)
        if baseline > 0 else ("decline",),
        "incremental_check_value": max(Fraction(0), best_bridge) - max(Fraction(0), baseline),
        "optimal_utility": max(Fraction(0), best_bridge),
        "deploy": best_bridge > 0,
        "decline_tied": best_bridge == 0,
        "policy": policy if best_bridge > 0 else ("decline",),
        "checks": tuple(sorted(selected)) if best_bridge > 0 else (),
    }


def binary_conflict(prevalence):
    """N3. Errors attainable on two verified cases merged into the same old cell."""
    p = _prob(prevalence, "prevalence")
    return {"minimax_error": Fraction(1, 2), "minimum_average_error": min(p, 1 - p)}


def split(horizon, *, visit=0.5, exception=0.25, covered=0.5, residual=0,
          loss=4, patch_cost=1, split_cost=6):
    """N3. Compare one-time commitments under stable future use.

    covered is conditional on an exception. residual is conditional on a visit,
    including ordinary visits. At H uses, patch minus split equals
    H * saving_per_use - initial_cost_gap. A negative crossing is infeasible.
    """
    _count(horizon, "horizon")
    visit = _prob(visit, "visit")
    exception = _prob(exception, "exception")
    covered = _prob(covered, "covered")
    residual = _prob(residual, "residual")
    loss = _nonnegative(loss, "loss")
    patch_cost = _nonnegative(patch_cost, "patch_cost")
    split_cost = _nonnegative(split_cost, "split_cost")
    per_visit = visit * loss
    keep_rate = per_visit * exception
    patch_rate = keep_rate * (1 - covered)
    split_rate = per_visit * residual
    saving = patch_rate - split_rate
    gap = split_cost - patch_cost
    crossing = gap / saving if saving else None
    costs = {"keep": horizon * keep_rate, "patch": patch_cost + horizon * patch_rate,
             "split": split_cost + horizon * split_rate}
    return {"costs": costs, "optimal": _minimizers(costs), "saving_per_use": saving,
            "initial_cost_gap": gap,
            "patch_split_tie": crossing if crossing is not None and crossing >= 0 else None,
            "patch_split_always_tied": not saving and not gap}


def rollback(descendants, posterior, deployment_loss, *, repair_fee=1, rebuild_fee=1):
    """N4. Replace precisely when posterior * deployment_loss exceeds rebuild cost."""
    _count(descendants, "descendants")
    posterior = _prob(posterior, "posterior")
    deployment_loss = _nonnegative(deployment_loss, "deployment_loss")
    cost = _nonnegative(repair_fee, "repair_fee") + descendants * _nonnegative(
        rebuild_fee, "rebuild_fee")
    keep = posterior * deployment_loss
    return {"replacement_cost": cost, "keep_loss": keep,
            "break_even": cost / deployment_loss if deployment_loss else None,
            "optimal": _minimizers({"keep": keep, "replace": cost})}


class RollbackNetwork:
    """N4. Static audit planning with independent persistent local faults.

    Supply an acyclic graph in fixed build order. An output succeeds exactly
    when all its necessary ancestors, including itself, are valid. Each selected
    check is perfect and repairs its local fault. Each repair charges every
    distinct already-built descendant once; two distinct repairs can each
    incur recomputation. Prices and demands are known and timing invariant.
    An epoch is just after building that node; simultaneous checks are permitted.
    """

    def __init__(self, parents, risk, weight, check_fee=0.1, repair_fee=0.5, rebuild_fee=1):
        self.parents = tuple(tuple(row) for row in parents)
        self.risk = tuple(_prob(x, "risk") for x in risk)
        self.weight = tuple(_nonnegative(x, "weight") for x in weight)
        self.check_fee = _nonnegative(check_fee, "check_fee")
        self.repair_fee = _nonnegative(repair_fee, "repair_fee")
        self.rebuild_fee = _nonnegative(rebuild_fee, "rebuild_fee")
        if len(self.parents) != len(self.risk) or len(self.risk) != len(self.weight):
            raise ValueError("supply one risk and demand per node")
        ancestors = []
        for node, row in enumerate(self.parents):
            if any(type(i) is not int or not 0 <= i < node for i in row):
                raise ValueError("each parent must precede its child")
            if len(set(row)) != len(row):
                raise ValueError("duplicate parent")
            ancestors.append(frozenset({node}).union(*(ancestors[i] for i in row)))
        self._ancestors = tuple(ancestors)

    def evaluate(self, schedule=()):
        """Return expected loss, delivery and repair cost of a timed audit schedule."""
        schedule = tuple(tuple(pair) for pair in schedule)
        checked = set()
        fees = Fraction(0)
        for pair in schedule:
            if len(pair) != 2:
                raise ValueError("use pairs of (node, epoch)")
            i, t = pair
            if type(i) is not int or type(t) is not int or not 0 <= i <= t < len(self.parents):
                raise ValueError("a check must follow its node's creation")
            if i in checked:
                raise ValueError("a node can be checked at most once")
            checked.add(i)
            affected = sum(i in self._ancestors[j] for j in range(i + 1, t + 1))
            fees += self.risk[i] * (self.repair_fee + self.rebuild_fee * affected)
        delivered = sum((w * prod(1 - self.risk[i] for i in ancestors - checked)
                         for w, ancestors in zip(self.weight, self._ancestors)), Fraction(0))
        loss = sum(self.weight) - delivered + len(schedule) * self.check_fee + fees
        return {"loss": loss, "delivered": delivered, "expected_repair_cost": fees,
                "check_cost": len(schedule) * self.check_fee}

    def optimal(self, budget):
        """Exact minimum over at most budget perfect checks, including buying none.

        Enumerate subsets in increasing size. Moving any fixed check to creation
        preserves delivery and weakly saves rebuild cost. An exact tie chooses
        fewer checks, then the lexicographically earliest subset in build order.
        Runtime grows with the number of feasible subsets.
        """
        _count(budget, "budget")
        best = self.evaluate()
        schedule = ()
        for size in range(1, min(budget, len(self.parents)) + 1):
            for nodes in combinations(range(len(self.parents)), size):
                candidate = tuple((i, i) for i in nodes)
                outcome = self.evaluate(candidate)
                if outcome["loss"] < best["loss"]:
                    best, schedule = outcome, candidate
        return {**best, "schedule": schedule, "checked": tuple(i for i, _ in schedule)}


def star_example():
    """The root and four leaves all deliver a unit-valued task."""
    return RollbackNetwork(((), (0,), (0,), (0,), (0,)), [0.2] * 5, [1] * 5)


def leaf_example():
    """High-risk, high-demand leaf that defeats a universal hub-first policy."""
    return RollbackNetwork(((), (0,)), (0.05, 0.4), (1, 4))


def joint_plan(horizon, descendants):
    """Finite-horizon four-stage decision tree: bind, check, patch/split, deploy.

    horizon counts uses; descendants counts dependent outputs rebuilt by a split.
    Evaluate Bellman minima in the four-world Paper 7 example. Without a binding
    the only undominated whole-task choice is abstention. After binding, an
    optional family check reveals the persistent reversal. No per-mark abstention,
    intermediate feedback, or alternative check is available.
    """
    _count(horizon, "horizon")
    _count(descendants, "descendants")
    h = Fraction(horizon)
    p = Fraction(2, 5)
    setup = 6 + descendants
    healthy = {"inherit": Fraction(0), "patch": 1 + h / 2, "split": setup + h, "abstain": h}
    reversal = {"inherit": h, "patch": 1 + h / 2, "split": Fraction(setup), "abstain": h}
    blind = {action: 1 + (1 - p) * healthy[action] + p * reversal[action] for action in healthy}
    post = {"aligned": _minimizers(healthy), "reversed": _minimizers(reversal)}
    tested = 3 + (1 - p) * min(healthy.values()) + p * min(reversal.values())
    options = {"abstain": h, "bind": min(blind.values()), "bind_check": tested}
    optimum = min(options.values())
    policies = []
    if options["abstain"] == optimum:
        policies.append("abstain")
    if options["bind"] == optimum:
        policies.extend("bind/" + a for a in _minimizers(blind))
    if tested == optimum:
        policies.extend(f"bind/check/{a}/{b}" for a in post["aligned"] for b in post["reversed"])
    return {"optimal_loss": optimum, "optimal_policies": tuple(policies), "options": options,
            "post_check": post}
