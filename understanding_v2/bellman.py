"""One-check Bellman decision over a good and a defective build (Paper 7, p. 15)."""

from fractions import Fraction

from .layer2 import _minimizers, _nonnegative, _prob
from .upkeep import upkeep


def bellman(horizon=8, *, k=5, q="0.5", check_fee=4, loss_per_exception=2,
            beta="0.25", **upkeep_options):
    """Compare immediate deployment against a perfect check followed by deployment.

    In the bad world each exception incurs loss_per_exception each period.
    The good world has no execution loss. A perfect check reveals the world.
    Patching and splitting eliminate execution errors in either world. Their
    costs and optional structural parameters are those in upkeep().
    """
    q = _prob(q, "q")
    fee = _nonnegative(check_fee, "check_fee")
    horizon = _nonnegative(horizon, "horizon")
    loss = _nonnegative(loss_per_exception, "loss_per_exception")
    structures = upkeep(k, horizon, beta, **upkeep_options)
    edit_costs = {"patch": structures["patch_total"], "split": structures["split_total"]}
    bad_loss = horizon * k * loss

    direct = {"keep": q * bad_loss, **edit_costs}
    post_check = {}
    check_cost = fee
    for world, mass, keep_cost in (("good", 1 - q, Fraction(0)), ("bad", q, bad_loss)):
        if mass == 0:
            continue
        actions = {"keep": keep_cost, **edit_costs}
        best_cost = min(actions.values())
        post_check[world] = {"probability": mass, "cost": best_cost,
                             "optimal_actions": _minimizers(actions)}
        check_cost += mass * best_cost
    first_moves = {**direct, "check": check_cost}
    return {
        "direct_costs": direct,
        "direct_optimal_actions": _minimizers(direct),
        "check_cost": check_cost,
        "after_check": post_check,
        "optimal_cost": min(first_moves.values()),
        "optimal_actions": _minimizers(first_moves),
    }
