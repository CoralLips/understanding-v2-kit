"""Local calculators and a bilingual, evidence-conditioned interview."""

import argparse
import json
import sys
from dataclasses import asdict
from fractions import Fraction
from math import inf

from . import layer1, layer2
from .bellman import bellman
from .confirm import confirm
from .upkeep import upkeep


_QUESTIONS = {
    "already_executable": (
        "Does the existing procedure handle every permitted input, including a fresh case?",
        "原来的办法能处理全部要求的输入吗，包括没做过的新案例？"),
    "usable_bridge": (
        "Can an observation available now distinguish the competing explanations?",
        "用现在能做的核对，能分开两种会给出不同动作的解释吗？"),
    "referents_aligned": (
        "Have both sides independently pointed to the very same object or field?",
        "双方分别指出对象或字段时，已经确认指的是同一个吗？"),
    "alignment_suffices": (
        "Would fixing the reference alone make the existing distinctions sufficient on every input?",
        "如果先把指代对齐，原有的区别就足以处理全部目标输入吗？"),
    "verified_conflict": (
        "Under stable rules, have two cases in the same aligned category been verified to need different actions?",
        "在同一套稳定规则下，有两个已对齐且旧办法分不开的案例，经核验确实要做不同动作吗？"),
}
_ANSWERS = {"yes": True, "y": True, "是": True, "no": False, "n": False, "否": False,
            "unknown": None, "?": None, "不清楚": None}


def _options(parser, suppress=False):
    parser.add_argument("--lang", choices=("en", "cn"),
                        default=argparse.SUPPRESS if suppress else "en")
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="emit JSON (default)")


def _csv(text):
    parts = tuple(piece.strip() for piece in text.split(","))
    if not all(parts):
        raise argparse.ArgumentTypeError("Supply comma-separated numbers, without empty values")
    return parts


def _add_arguments():
    top = argparse.ArgumentParser(prog="python -m understanding_v2",
                                  description="Paper 7 finite understanding toolkit")
    _options(top)
    commands = top.add_subparsers(dest="command", required=True)

    def command(name, summary):
        child = commands.add_parser(name, help=summary)
        _options(child, suppress=True)
        return child

    p = command("diagnose", "classify a task using observable evidence")
    for name, prompts in _QUESTIONS.items():
        p.add_argument("--" + name.replace("_", "-"), choices=("yes", "no", "unknown"),
                       help=prompts[0])
    p.add_argument("--interactive", action="store_true", help="ask any questions not already answered")

    p = command("analogy", "compare blind transfer, selective use and boundary checks")
    p.add_argument("--calls", type=_csv, default=("10", "6", "4"))
    p.add_argument("--bad", type=_csv, default=("0.05", "0.4", "0.7"))
    p.add_argument("--gain", default="1")
    p.add_argument("--loss", default="3")
    p.add_argument("--bridge-cost", default="2")
    p.add_argument("--check-fee", default="1.3")
    p.add_argument("--max-checks", type=int)

    p = command("split", "compare keeping, patching and splitting a category")
    p.add_argument("--horizon", type=int, default=20)
    for name, default in (("visit", ".5"), ("exception", ".25"), ("covered", ".5"),
                          ("residual", "0"), ("loss", "4"), ("patch-cost", "1"), ("split-cost", "6")):
        p.add_argument("--" + name, default=default)

    p = command("rollback", "compare rebuilding, verification timing and the four-stage policy")
    p.add_argument("--descendants", type=int, default=4)
    p.add_argument("--posterior", default=".2")
    p.add_argument("--deployment-loss", default="10")
    p.add_argument("--repair-fee", default="1")
    p.add_argument("--rebuild-fee", default="1")
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--budget", type=int, default=1, help="checks available in the two illustrative DAGs")

    p = command("routes", "compare direct inspection and calibrated paths in a parity device")
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--missing", action="store_true", help="remove the last individual mark sensor")

    p = command("growth", "compute the network frontier at a specified span")
    p.add_argument("--ports", type=int, default=12)
    p.add_argument("--span", type=int, default=4)
    p.add_argument("--readers", type=int, default=2)
    p.add_argument("--shared-overlap", type=int, help="recognizable ports shared by two observers of the same port")

    command("reproduce", "check canonical analytical examples using the installed solvers")
    upkeep_cmd = command("upkeep", "compare zero-error patch and abstraction costs and their boundaries")
    bellman_cmd = command("bellman", "choose a direct edit or a perfect check followed by a conditional edit")
    confirm_cmd = command("confirm", "price one noisy verbal report against optimal acceptance, rejection or testing")
    for practical in (upkeep_cmd, bellman_cmd, confirm_cmd):
        practical.add_argument("--exact", action="store_true",
                               help="write noninteger rational results as exact fraction strings")
    for structural in (upkeep_cmd, bellman_cmd):
        structural.add_argument("--k", "--exceptions", type=int, default=5, help="number of exceptions")
        structural.add_argument("--horizon", "--H", default="8", help="future maintenance exposure")
        structural.add_argument("--beta", default="1/4", help="maintenance cost per unit of size and exposure")
        structural.add_argument("--patch-base", default="0", help="fixed cost of installing patches")
        structural.add_argument("--patch-edit", default="1", help="installation cost per exception")
        structural.add_argument("--patch-size", default="1", help="added patch size per exception")
        structural.add_argument("--split-edit", default="8", help="one-time installation cost of the abstraction")
        structural.add_argument("--split-size", default="2", help="fixed added size of the abstraction")
        structural.add_argument("--split-growth", default="0", help="added abstraction size per exception")
    bellman_cmd.add_argument("--q", "--bad-prior", default="1/2", help="prior probability of a broken build")
    bellman_cmd.add_argument("--check-fee", default="4", help="price of the perfect execution test")
    bellman_cmd.add_argument("--loss-per-exception", default="2", help="loss per unhandled exception per use in a broken build")
    confirm_cmd.add_argument("--q", "--bad-prior", default="1/2", help="prior probability of a bad item")
    confirm_cmd.add_argument("--t", "--test-fee", default="1/5", help="price of the perfect test (unit mistake loss)")
    confirm_cmd.add_argument("--s", "--speech-fee", default="1/100", help="price of asking for one verbal report")
    confirm_cmd.add_argument("--alpha", default="1/10", help="probability of a negative reply given a good item")
    confirm_cmd.add_argument("--nu", default="2/5", help="probability of a positive reply given a bad item")
    return top


def _interview(args):
    entries = {name: getattr(args, name) for name in _QUESTIONS}
    interactive = args.interactive or (
        sys.stdin.isatty() and sys.stderr.isatty() and all(v is None for v in entries.values())
    )
    cn = args.lang == "cn"
    for name, prompts in _QUESTIONS.items():
        if entries[name] is not None or not interactive:
            continue
        options = " [是 / 否 / 不清楚] " if cn else " [yes / no / unknown] "
        while True:
            print(prompts[int(cn)] + options, file=sys.stderr, end="", flush=True)
            line = sys.stdin.readline()
            if not line:
                raise ValueError("Interview ended before all answers; pass flags for a partial diagnosis")
            answer = line.strip().lower()
            if answer in _ANSWERS:
                entries[name] = answer
                break
    observations = {name: _ANSWERS[v] if v is not None else None for name, v in entries.items()}
    return asdict(layer1.diagnose(**observations, lang=args.lang))


def _routes(width, missing):
    result = asdict(layer1.parity_example(width, missing))
    result["unreachable"] = [name for name, depth in result.items() if depth == inf]
    return result


def canonical_examples():
    """Compute small paper examples and stop on any disagreement. No samples or network."""
    checks = {}

    def check(name, actual, expected):
        if actual != expected:
            raise AssertionError(f"{name}: expected {expected!r}, computed {actual!r}")
        checks[name] = actual

    U = layer1.Understanding(range(4), (), [("triangle",), ("triangle",), ("square",), ("square",)])
    check("L1_invariant_depth", layer1.minimum_grounding(U, (3, 3, 4, 4)).depth, 0)
    check("L1_private_name_unreachable", layer1.minimum_grounding(U, (0, 1, 0, 1)).depth == inf, True)
    check("L2_binary_depth", layer1.minimum_grounding(
        layer1.Understanding((0, 1), [layer1.Probe("read", (0, 1))]), (0, 1)).depth, 1)
    direct = layer1.parity_example(4)
    missing = layer1.parity_example(4, missing=True)
    check("L3_direct", direct.direct, 4)
    check("L3_global", direct.global_depth, 2)
    check("L3_missing_direct_unreachable", missing.direct == inf, True)
    check("L3_missing_global", missing.global_depth, 2)
    check("N1_single_gain", layer2.growth_window(12, 6), 3)
    check("N1_joint_gain", layer2.growth_window(12, 4, 2), Fraction(16, 9))
    compare = layer2.analogy()
    check("N2_leverage", layer2.certified_leverage(15, 2), Fraction(15, 2))
    check("N2_blind_break_even", compare["blind_break_even"], Fraction(9, 40))
    check("N2_blind", compare["blind_utility"], Fraction(-24, 5))
    check("N2_selective_no_check", compare["no_check_utility"], 6)
    check("N2_optimal", compare["optimal_utility"], Fraction(17, 2))
    check("N2_increment_from_checks", compare["incremental_check_value"], Fraction(5, 2))
    check("N3_keep_patch_tie", layer2.split(4)["optimal"], ("keep", "patch"))
    check("N3_patch_split_tie", layer2.split(20)["optimal"], ("patch", "split"))
    star = layer2.star_example()
    check("N4_hub_early", star.evaluate(((0, 0),))["loss"], 1)
    check("N4_leaf_late", star.evaluate(((4, 4),))["loss"], Fraction(42, 25))
    check("N4_hub_late", star.evaluate(((0, 4),))["loss"], Fraction(9, 5))
    check("N4_leaf_first_counterexample", layer2.leaf_example().optimal(1)["checked"], (1,))
    check("joint_without_dependants", layer2.joint_plan(16, 0)["optimal_loss"], Fraction(27, 5))
    check("joint_with_dependants", layer2.joint_plan(16, 4)["optimal_loss"], Fraction(33, 5))
    return {"passed": len(checks), "examples": checks}


def _evaluate(args):
    lang = args.lang == "cn"
    if args.command == "diagnose":
        return _interview(args)

    if args.command == "analogy":
        result = layer2.analogy(args.calls, args.bad, gain=args.gain, loss=args.loss,
                                bridge_cost=args.bridge_cost, check_fee=args.check_fee,
                                max_checks=args.max_checks)
        explanation = ("Check value is measured against the best selective policy with no checks.",
                       "核验的增量收益以可以选择性采用、也可以弃用的最优无核验策略为基准。")
    elif args.command == "split":
        result = layer2.split(args.horizon, visit=args.visit, exception=args.exception,
                              covered=args.covered, residual=args.residual, loss=args.loss,
                              patch_cost=args.patch_cost, split_cost=args.split_cost)
        explanation = ("Compare the losses for all three commitments. Multiple optima are exact ties.",
                       "比较沿用、打补丁和拆分三种办法的总损失。并列最优表示精确打平。")
    elif args.command == "rollback":
        result = {
            "replace": layer2.rollback(args.descendants, args.posterior, args.deployment_loss,
                                       repair_fee=args.repair_fee, rebuild_fee=args.rebuild_fee),
            "joint": layer2.joint_plan(args.horizon, args.descendants),
            "paper_star": layer2.star_example().optimal(args.budget),
            "paper_leaf_counterexample": layer2.leaf_example().optimal(args.budget),
        }
        explanation = ("The static decision uses your costs. The two example networks and the joint example retain the paper's own payoffs.",
                       "单节点重建按你填的成本计算。两张示例网络与四步决策沿用论文各自的收益设定。")
    elif args.command == "routes":
        result = _routes(args.width, args.missing)
        explanation = ("The ordered plan keeps its transcript. The stage sum can be a loose upper bound. Null depths are unreachable.",
                       "按序规划保留每次观察。各阶段最坏值相加有时只是上界。空值表示无法保证做对。")
    elif args.command == "growth":
        gain = layer2.growth_window(args.ports, args.span, args.readers, shared_overlap=args.shared_overlap)
        result = {"gain": gain}
        if args.shared_overlap is None:
            result["optimal_spans"] = layer2.optimal_spans(args.ports, args.readers)
        explanation = ("Each relation is certified only when every required reader recovers the binding.",
                       "只有每个必需的读者都认清了指代，这批新关系才算掌握。")
    elif args.command in ("upkeep", "bellman"):
        costs = {name: getattr(args, name) for name in (
            "k", "horizon", "beta", "patch_base", "patch_edit", "patch_size",
            "split_edit", "split_size", "split_growth")}
        if args.command == "upkeep":
            result = upkeep(**costs)
            explanation = ("Both implementations make zero execution errors. The boundaries compare their installation and maintenance bills.",
                           "两种结构都严格零错。门槛比较的是一次安装费和使用期内的维护费。")
        else:
            result = bellman(**costs, q=args.q, check_fee=args.check_fee,
                             loss_per_exception=args.loss_per_exception)
            explanation = ("A perfect check reveals the build state. Each observed branch then selects its own cheapest edit.",
                           "真机测试揭示构建状态。好件和坏件可以分别选择代价最低的终局行动。")
    elif args.command == "confirm":
        result = confirm(args.q, args.t, args.s, args.alpha, args.nu)
        explanation = ("A verbal report can change the posterior without changing the best action. Values use the best no-report policy as the baseline.",
                       "口头回复可以改变对坏件的判断却不改变最优行动。收益以不问时的最佳行动为基准。")
    else:
        result = canonical_examples()
        explanation = ("These finite calculations reproduce canonical examples, not the monograph's Monte Carlo runs.",
                       "这些有限计算复核论文的典型算例。论文里的大规模随机模拟另见随稿复现包。")
    return {**result, "explanation": explanation[int(lang)]}


def _serializable(value, exact=False):
    if isinstance(value, dict):
        return {k: _serializable(v, exact) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(v, exact) for v in value]
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return value.numerator
        if exact:
            return str(value)
        try:
            return float(value)
        except OverflowError:
            return str(value)
    return None if value == inf else value


def main(argv=None):
    parser = _add_arguments()
    args = parser.parse_args(argv)
    try:
        result = _evaluate(args)
    except ValueError as exc:
        parser.error(str(exc))
    payload = _serializable(result, exact=getattr(args, "exact", False))
    output = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if hasattr(sys.stdout, "buffer") and not sys.stdout.isatty():
        sys.stdout.buffer.write(output.encode("utf-8"))
    else:
        sys.stdout.write(output)
    return 0
