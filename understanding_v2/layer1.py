"""Finite, deterministic, zero-error grounding for Paper 7's first layer.

U declares the possible worlds, usable symbolic records, grounded checks and
their access conditions. T is one executable action (or full action table)
per world. G counts checks. Counts are worst-case; no world prior is used.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from math import inf
from types import MappingProxyType


def _named(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Names must be nonempty strings")
    return name


def _hashable(value, what):
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError(f"{what} must be hashable") from exc
    return value


def _ordered(worlds, values, what):
    if isinstance(values, Mapping):
        if set(values) != set(worlds):
            raise ValueError(f"{what} must cover exactly the declared worlds")
        return tuple(values[w] for w in worlds)
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{what} must have one entry per world")
    arr = tuple(values)
    if len(arr) != len(worlds):
        raise ValueError(f"{what} must have one entry per world")
    return arr


@dataclass(frozen=True)
class Probe:
    """An exact observation; each (certificate name, value) gates its use."""

    name: str
    replies: Iterable | Mapping
    requires: tuple[tuple[str, Hashable], ...] = ()


class Understanding:
    """All observational assumptions are explicit, including public records.

    Each response/target table uses the order of worlds, or keys by world ID.
    public_supports lists the *possible complete symbolic records* per world.
    Different worlds may share records. Default is one shared silent record.
    certificates gives the world-dependent true value of each prerequisite.
    A named certificate is free to install once its value is logically entailed.
    Checks are perfectly readable, persistent and do not change the world.
    """

    def __init__(self, worlds, probes, public_supports=None, certificates=None):
        self.worlds = tuple(_hashable(w, "World ID") for w in worlds)
        if not self.worlds or len(set(self.worlds)) != len(self.worlds):
            raise ValueError("World IDs must be nonempty as a collection and distinct")
        self._positions = MappingProxyType({w: i for i, w in enumerate(self.worlds)})
        tables = {}
        for name, values in (certificates or {}).items():
            tables[_named(name)] = self._table(values, f"Certificate {name}")
        self.certificates = MappingProxyType(tables)
        sensors = {}
        for probe in probes:
            if not isinstance(probe, Probe):
                raise TypeError("probes must contain Probe objects")
            name = _named(probe.name)
            if name in sensors:
                raise ValueError(f"Duplicate probe name {name}")
            requirements = []
            for cert, required_value in probe.requires:
                if cert not in tables:
                    raise ValueError(f"Unknown certificate {cert}")
                if any(other == cert for other, _ in requirements):
                    raise ValueError(f"Repeated certificate condition {cert}")
                requirements.append((cert, _hashable(required_value, "Certificate value")))
            sensors[name] = Probe(name, self._table(probe.replies, name), tuple(requirements))
        self.probes = MappingProxyType(sensors)

        if public_supports is None:
            self.supports = ((None,),) * len(self.worlds)
        else:
            supports = []
            for possible in _ordered(self.worlds, public_supports, "Record supports"):
                if isinstance(possible, (str, bytes)):
                    raise ValueError("Wrap a single public record in a tuple")
                records = tuple(dict.fromkeys(_hashable(r, "Record") for r in possible))
                if not records:
                    raise ValueError("Every world needs at least one possible public record")
                supports.append(records)
            self.supports = tuple(supports)

    def _table(self, values, what):
        return tuple(_hashable(v, what) for v in _ordered(self.worlds, values, what))

    def _installed(self, names):
        names = tuple(names)
        if len(set(names)) != len(names) or any(name not in self.certificates for name in names):
            raise ValueError("Installed certificates must be distinct declared names")
        return names

    def _roots(self, installed):
        cells = {}
        for i, records in enumerate(self.supports):
            known = tuple(self.certificates[name][i] for name in installed)
            for record in records:
                cells.setdefault((record, known), []).append(i)
        return {label: tuple(cell) for label, cell in cells.items()}


@dataclass(frozen=True)
class QueryTree:
    """depth=inf certifies impossibility. Finite leaves hold executable actions."""

    depth: float
    query: str | None = None
    action: Hashable | None = None
    children: Mapping = field(default_factory=lambda: MappingProxyType({}))


class _Search:
    def __init__(self, U, target, installed):
        self.U = U
        self.target = target
        self.installed = frozenset(installed)

    def branches(self, cell, auto_install=False):
        for probe in self.U.probes.values():
            available = all(
                (auto_install or cert in self.installed)
                and all(self.U.certificates[cert][i] == expected for i in cell)
                for cert, expected in probe.requires
            )
            if not available:
                continue
            groups = {}
            for i in cell:
                groups.setdefault(probe.replies[i], []).append(i)
            if len(groups) > 1:
                yield probe.name, {reply: tuple(group) for reply, group in groups.items()}

    def solver(self, auto_install=False):
        @lru_cache(maxsize=None)
        def visit(cell):
            first = self.target[cell[0]]
            if all(self.target[i] == first for i in cell):
                return QueryTree(0, action=first)
            best = QueryTree(inf)
            for name, groups in self.branches(cell, auto_install):
                children = {reply: visit(branch) for reply, branch in groups.items()}
                depth = 1 + max(child.depth for child in children.values())
                if depth < best.depth:
                    best = QueryTree(depth, name, children=MappingProxyType(children))
                    if depth == 1:
                        break
            return best

        return visit


_NO_RECORD = object()


@dataclass(frozen=True)
class GroundingPlan:
    depth: float
    within_budget: bool
    trees: Mapping
    _U: Understanding = field(repr=False)
    _installed: tuple[str, ...] = field(repr=False)

    def replay(self, world, record=_NO_RECORD):
        """Execute the plan for a possible (world, record), returning (action, checks).

        A particular public branch may be executable even when a different
        possible public record makes the aggregate worst-case depth infinite.
        """
        if world not in self._U._positions:
            raise ValueError("Unknown world")
        i = self._U._positions[world]
        possible = self._U.supports[i]
        if record is _NO_RECORD:
            if len(possible) != 1:
                raise ValueError("Specify the observed record when more than one is possible")
            record = possible[0]
        if record not in possible:
            raise ValueError("Record impossible in this world")
        known = tuple(self._U.certificates[name][i] for name in self._installed)
        node = self.trees[record, known]
        if node.depth == inf:
            raise ValueError("This record has no finite zero-error plan")
        count = 0
        while node.query is not None:
            reply = self._U.probes[node.query].replies[i]
            node = node.children[reply]
            count += 1
        return node.action, count


def minimum_grounding(U, T, G=None, *, installed=()):
    """Return the direct minimax depth G*, its tree(s), and a budget check.

    G is an optional nonnegative integer budget. It cannot change G*. Installed
    prerequisite values are available in the initial record. The menu stays
    fixed within this stage. Targets must be executable at deployment once
    identified; this function cannot verify that physical assumption.
    """
    if G is not None and (type(G) is not int or G < 0):
        raise ValueError("G must be a nonnegative integer check budget or None")
    installed = U._installed(installed)
    solve = _Search(U, U._table(T, "Target"), installed).solver()
    trees = {key: solve(cell) for key, cell in U._roots(installed).items()}
    depth = max(tree.depth for tree in trees.values())
    return GroundingPlan(depth, depth < inf and (G is None or depth <= G),
                         MappingProxyType(trees), U, installed)


@dataclass(frozen=True)
class RouteComparison:
    direct: float
    via: float
    global_depth: float
    first_stage: float
    second_stage: float
    ordered_depth: float


def compare_routes(U, T, scaffold, *, installed=()):
    """Compare frozen-menu, certified two-stage, and fully adaptive dispatch.

    via is the sum of two guaranteed stage depths (not always attained on
    the same world). ordered_depth is exact for reaching the specified
    scaffold first, retaining the full transcript, then reaching T. global_depth
    may install any declared certificate for free once its value is entailed.
    All queries use a shared deterministic table and charge one anchor.
    """
    if scaffold not in U.certificates:
        raise ValueError("Unknown scaffold certificate")
    installed = U._installed(installed)
    post = installed if scaffold in installed else (*installed, scaffold)
    target = U._table(T, "Target")
    cert = U.certificates[scaffold]
    start_cells = tuple(U._roots(installed).values())
    direct = minimum_grounding(U, target, installed=installed).depth
    first = minimum_grounding(U, cert, installed=installed).depth
    second = minimum_grounding(U, target, installed=post).depth
    pre_search = _Search(U, target, installed)
    freely_unlock = pre_search.solver(auto_install=True)
    post_solve = _Search(U, target, post).solver()

    @lru_cache(maxsize=None)
    def ordered(cell):
        if all(cert[i] == cert[cell[0]] for i in cell):
            return post_solve(cell).depth
        return min(
            (1 + max(ordered(branch) for branch in groups.values())
             for _, groups in pre_search.branches(cell)),
            default=inf,
        )

    return RouteComparison(direct, first + second,
                           max(freely_unlock(cell).depth for cell in start_cells),
                           first, second, max(ordered(cell) for cell in start_cells))


def parity_example(width=4, missing=False):
    """The Paper 7 parity device, including the 4→2 and infinite→2 interfaces.

    This small example uses explicit world enumeration (exponential in width);
    the public demonstration is capped at six marks to keep it interactive.
    """
    if type(width) is not int or not 1 <= width <= 6 or type(missing) is not bool:
        raise ValueError("Select 1–6 marks and a boolean missing-port flag")
    worlds = tuple(range(2 ** (width + 1)))
    pilot = tuple(w >> width for w in worlds)
    parity = tuple((w % (1 << width)).bit_count() % 2 for w in worlds)
    probes = [
        Probe(f"bit{i}", tuple(w >> i & 1 for w in worlds))
        for i in range(width - int(missing))
    ]
    probes.append(Probe("pilot", pilot))
    for j in (0, 1):
        replies = tuple(v ^ int(m != j) for v, m in zip(parity, pilot))
        probes.append(Probe(f"head{j}", replies, (("calibration", j),)))
    U = Understanding(worlds, probes, certificates={"calibration": pilot})
    return compare_routes(U, parity, "calibration")


@dataclass(frozen=True)
class Diagnosis:
    quadrant: int | None
    label: str
    bottleneck: str
    action: str
    candidates: tuple[int, ...]


_DIAGNOSES = {
    "en": {
        1: ("Already executable", "The existing procedure covers the target inputs.",
            "Change one relevant relation on a fresh input to test the claimed coverage."),
        2: ("No usable bridge", "Available observations cannot distinguish competing actions.",
            "Identify an accessible prerequisite that unlocks a discriminating observation."),
        3: ("One name, different referents", "The current interpretations point to different objects.",
            "Point independently to the objects, then compare the actions on a discriminating case."),
        4: ("One category, different actions", "Aligned names leave two verified actions in one old category.",
            "Test a candidate feature available at deployment on a fresh case."),
        0: ("Undetermined", "The supplied observations do not isolate a single pattern.",
            "Verify a fresh input and ask whether aligning the reference alone would suffice."),
    },
    "cn": {
        1: ("已有办法能做", "旧办法已经覆盖这项任务要求处理的输入。",
            "换一个关键关系，在新输入上核验自称已经覆盖的范围。"),
        2: ("没有可用的桥", "当前能做的观察分不开要求不同行动的两种情况。",
            "找一个能够解锁区分性观察的前置操作。"),
        3: ("同一个名字指向不同对象", "当前说法把双方引向不同的实际对象。",
            "先分别指出对象，再用会给出不同答案的输入核对行动。"),
        4: ("同一旧类要求不同动作", "对齐名字以后，同一旧类中仍出现已核实的冲突。",
            "找一个部署时能看到的新特征，用未见案例检验它。"),
        0: ("观察尚不足", "这些观察无法确定唯一的卡点。",
            "用一个新输入核验结果，再问单靠对齐指代能否处理全部目标。"),
    },
}


def diagnose(*, already_executable=None, usable_bridge=None, referents_aligned=None,
             alignment_suffices=None, verified_conflict=None, lang="en"):
    """Return a coarse evidence-conditioned diagnosis, never a diagnosis of a person.

    already_executable concerns the specified task under all permitted inputs.
    usable_bridge=False means available observations fail to separate conflicting
    actions. verified_conflict concerns two verified stable labels in the *same
    aligned category*. None means unknown. Overlaps and inconsistent observations
    are returned as undetermined rather than resolved by arbitrary priority.
    """
    if lang == "zh":
        lang = "cn"
    if lang not in _DIAGNOSES:
        raise ValueError("lang must be en, cn or zh")
    observations = (already_executable, usable_bridge, referents_aligned,
                    alignment_suffices, verified_conflict)
    if any(v is not None and type(v) is not bool for v in observations):
        raise ValueError("Each observation must be True, False or None")
    evidence = []
    if already_executable is True:
        evidence.append(1)
    if usable_bridge is False:
        evidence.append(2)
    if referents_aligned is False and alignment_suffices is True:
        evidence.append(3)
    if referents_aligned is True and verified_conflict is True:
        evidence.append(4)
    inconsistent = (verified_conflict is True and (alignment_suffices is True or already_executable is True)
                    or already_executable is False and referents_aligned is True
                    and alignment_suffices is True)
    selected = evidence[0] if len(evidence) == 1 and not inconsistent else None
    return Diagnosis(selected, *_DIAGNOSES[lang][selected or 0], tuple(evidence))
