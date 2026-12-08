"""One-use verbal confirmation before accepting, rejecting, or testing a build."""

from fractions import Fraction
from itertools import product

from .layer2 import _minimizers, _nonnegative, _prob


def _losses(good, bad, t):
    """Joint losses on one reply branch; multiplication avoids zero-mass division."""
    return {"accept": bad, "reject": good, "test": t * (good + bad)}


def _branches(q, t, alpha, nu):
    good_yes = (1 - q) * (1 - alpha)
    bad_yes = q * nu
    return {
        "yes": (good_yes, bad_yes, _losses(good_yes, bad_yes, t)),
        "no": (1 - q - good_yes, q - bad_yes, _losses(1 - q - good_yes, q - bad_yes, t)),
    }


def _policy_lines(q, t, alpha):
    """Costs at nu=0 and 1 for each of the nine response-contingent policies."""
    left = _branches(q, t, alpha, 0)
    right = _branches(q, t, alpha, 1)
    return [
        (left["yes"][2][yes] + left["no"][2][no],
         right["yes"][2][yes] + right["no"][2][no])
        for yes, no in product(("accept", "reject", "test"), repeat=2)
    ]


def _cost_at(lines, nu):
    return min(start + nu * (end - start) for start, end in lines)


def _at_least(lines, cost):
    """Intersect the affine half-spaces where every policy costs at least cost.

    The uninformative channel at nu=1-alpha always belongs to this intersection
    when cost is at most the optimal immediate loss.
    """
    lo, hi = Fraction(0), Fraction(1)
    for start, end in lines:
        if start < cost:
            lo = max(lo, (cost - start) / (end - start))
        elif end < cost:
            hi = min(hi, (start - cost) / (start - end))
    return lo, hi


def confirm(q="1/2", t="1/5", s="1/100", alpha="1/10", nu="2/5"):
    """Price a single verbal reply under symmetric unit misclassification loss.

    q is P(bad), t is the fee for a perfect test, s the reply fee, alpha is
    P(no|good) and nu is P(yes|bad). Costs and thresholds are exact fractions.
    The comparator is the best immediate action, which need not be a test.
    The full nu domain includes inversely oriented signals. A singleton closed
    interval denotes an isolated tie. A zero-probability reply has no posterior.
    """
    q, alpha, nu = _prob(q, "q"), _prob(alpha, "alpha"), _prob(nu, "nu")
    t, s = _nonnegative(t, "t"), _nonnegative(s, "s")
    direct = _losses(1 - q, q, t)
    immediate = min(direct.values())
    branches = _branches(q, t, alpha, nu)
    free_cost = sum(min(costs.values()) for good, bad, costs in branches.values())
    gross = immediate - free_cost
    net = gross - s
    first_costs = {**direct, "ask": free_cost + s}
    lines = _policy_lines(q, t, alpha)
    zero_interval = _at_least(lines, immediate)
    paid_interval = _at_least(lines, immediate - s)
    if s == 0:
        paid_ties = [zero_interval]
    else:
        # The free gain is convex in nu, with minimum zero. At a strictly
        # positive level only the attained endpoints of its sublevel set tie.
        paid_ties = [(v, v) for v in sorted(set(paid_interval))
                     if _cost_at(lines, v) == immediate - s]
    independent_nu = 1 - alpha
    left, right = zero_interval
    informative_zero = []
    if 0 < q < 1:
        if left < independent_nu:
            informative_zero.append({"lo": left, "hi": independent_nu,
                                     "lo_inclusive": True, "hi_inclusive": False})
        if independent_nu < right:
            informative_zero.append({"lo": independent_nu, "hi": right,
                                     "lo_inclusive": False, "hi_inclusive": True})
    observed = {}
    for reply, (good, bad, costs) in branches.items():
        mass = good + bad
        observed[reply] = {
            "probability": mass,
            "posterior_bad": bad / mass if mass else None,
            "optimal_actions": _minimizers(costs) if mass else (),
        }
    return {
        "immediate_cost": immediate,
        "immediate_actions": _minimizers(direct),
        "free_ask_cost": free_cost,
        "paid_ask_cost": free_cost + s,
        "optimal_paid_cost": min(first_costs.values()),
        "gross_value": gross,
        "paid_net_gain": net,
        "paid_option_value": max(Fraction(0), net),
        "break_even_price": gross,
        "paid_first_actions": _minimizers(first_costs),
        "free_nu_star": left,
        "free_zero_interval": zero_interval,
        "paid_break_even_nu": paid_ties,
        "paid_normal_threshold": next((lo for lo, hi in paid_ties if lo <= independent_nu), None),
        "paid_nonbeneficial_interval": paid_interval,
        "channel_rows_differ": nu != independent_nu,
        "statistically_informative": 0 < q < 1 and nu != independent_nu,
        "informative_zero_intervals": informative_zero,
        "replies": observed,
    }
