"""Exact maintenance and edit costs of two zero-error commitments (Paper 7, T2)."""

from math import floor

from .layer2 import _count, _minimizers, _nonnegative


def _boundary(offset, slope):
    """Where offset + slope*x is strictly positive on x >= 0."""
    if slope == 0:
        if offset > 0:
            relation = "always"
        elif offset < 0:
            relation = "never"
        else:
            relation = "all_tied"
        return {"tie_at": None, "split_when": relation}

    root = -offset / slope
    if root < 0:
        return {"tie_at": None, "split_when": "always" if slope > 0 else "never"}
    if slope < 0 and root == 0:
        return {"tie_at": root, "split_when": "never"}
    return {"tie_at": root, "split_when": "above" if slope > 0 else "below"}


def upkeep(k=5, horizon=8, beta="0.25", *, patch_base=0, patch_edit=1,
           patch_size=1, split_edit=8, split_size=2, split_growth=0):
    """Price two correct structures, net of common maintenance.

    Patching adds patch_size units per exception and costs patch_base plus
    k*patch_edit to install. A split costs split_edit to install and adds
    split_size + k*split_growth units. beta is upkeep per size unit per period.

    Each boundary gives the continuous break-even on the nonnegative domain
    and the direction in which splitting strictly wins. 'all_tied' means
    equality everywhere. k itself is integral, so a nonintegral tie_at is
    only a separating value. The first winning integer is reported separately.
    """
    k = _count(k, "k")
    horizon = _nonnegative(horizon, "horizon")
    beta = _nonnegative(beta, "beta")
    patch_base = _nonnegative(patch_base, "patch_base")
    patch_edit = _nonnegative(patch_edit, "patch_edit")
    patch_size = _nonnegative(patch_size, "patch_size")
    split_edit = _nonnegative(split_edit, "split_edit")
    split_size = _nonnegative(split_size, "split_size")
    split_growth = _nonnegative(split_growth, "split_growth")

    patch_install = patch_base + k * patch_edit
    split_install = split_edit
    patch_upkeep = beta * k * patch_size
    split_upkeep = beta * (split_size + k * split_growth)
    patch_total = patch_install + horizon * patch_upkeep
    split_total = split_install + horizon * split_upkeep

    k_boundary = _boundary(patch_base - split_install - horizon * beta * split_size,
                           patch_edit + horizon * beta * (patch_size - split_growth))
    relation = k_boundary["split_when"]
    if relation == "above":
        first_integer = floor(k_boundary["tie_at"]) + 1
    elif relation in ("always", "below"):
        first_integer = 0
    else:
        first_integer = None
    k_boundary["first_strict_split_integer"] = first_integer
    horizon_boundary = _boundary(patch_install - split_install, patch_upkeep - split_upkeep)
    return {
        "patch_total": patch_total,
        "split_total": split_total,
        "patch_install": patch_install,
        "split_install": split_install,
        "patch_upkeep_per_period": patch_upkeep,
        "split_upkeep_per_period": split_upkeep,
        "optimal_actions": _minimizers({"patch": patch_total, "split": split_total}),
        "k_boundary": k_boundary,
        "horizon_boundary": horizon_boundary,
    }
