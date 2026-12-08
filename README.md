# Understanding v2 Kit

A small, offline companion to Chengyi Liang’s *The Structure of Understanding*. Use it when two explanations fit what you have seen and you want to know what observation could separate them. Once the observation is available, the network calculators compare the consequences of checking, patching or rebuilding.

## Start from a checkout

Requires Python 3.10 or later. The runtime uses only the standard library. From this directory:

```sh
python -m understanding_v2 diagnose --referents-aligned no --alignment-suffices yes
python -m understanding_v2 routes --width 4 --missing
python -m understanding_v2 analogy
python -m understanding_v2 reproduce
python -B -m unittest discover -s tests -v
```

To run it elsewhere, install the local wheel from this checkout with `python -m pip install --no-index --no-deps dist/understanding_v2_kit-0.2.0-py3-none-any.whl`. A source installation with `python -m pip install .` also supports the console entry point `understanding-v2`. Building from source requires setuptools and wheel.

## Paper 7 v2.0 calculators

Version 0.2.0 adds three commands for the single-equation framework v3.0. Each compares the immediate cost of deployment with the value of available checks. The Python functions are named after their modules, for example `from understanding_v2.confirm import confirm`. They use exact fractions. On these three commands, `--exact` preserves noninteger results as fraction strings in JSON.

```sh
python -m understanding_v2 upkeep --k 5 --horizon 8 --beta 1/4
python -m understanding_v2 confirm --q 1/2 --t 1/5 --s 1/100 --alpha 1/10 --nu 2/5 --exact
python -m understanding_v2 bellman --horizon 2
python -m understanding_v2 bellman --horizon 8
```

| Command | Default contract and interpretation |
|---|---|
| `upkeep` | Both strategies eliminate execution errors. Five patches over eight periods cost 15, a compact replacement costs 12. Four exceptions tie; five is the first integer that strictly favors replacement. With three exceptions the horizon tie is 20 periods. The boundary fields also report reversed, absent and all-tied thresholds. |
| `confirm` | One verbal report is available. A bad decision costs one unit. Under the prices above, asking and selectively testing costs 0.19 versus 0.20 for the immediate test. In the normal orientation the paid tie is at ν = 0.50 and the free zero-gain interval starts at 0.60. Across both orientations that interval is [0.60, 0.975]. At 0.90 the reply is statistically independent. In the rest of that interval it still conveys information but changes no optimal bill. The benchmark is the best immediate decision for the supplied prior and test price. |
| `bellman` | One perfect check costs 4. At two periods, patching immediately costs 7.5 versus 7.75 for checking first. At eight periods, checking first costs 10 versus 12 for the best immediate edit. Keep a good build and rebuild a bad one. Use `after_check` to inspect each reachable branch. |

Use `upkeep --help` and `bellman --help` to set installation costs, size and size growth. The older `split` command prices residual category errors; `upkeep` prices recurring maintenance between two correct implementations. The seven 0.1.0 commands retain their original behavior.

## Two layers

| Question | Command or interface | Interpretation |
|---|---|---|
| Can available observations guarantee the right action? | `layer1.minimum_grounding(U,T,G=None)` | Exact worst-case depth. A finite budget tests feasibility. An unreachable target has infinite depth. |
| Does installing a prerequisite open a shorter route? | `routes --width 4 --missing` or `layer1.compare_routes` | Direct depth is infinite; calibration and a reading take two checks. Free global planning may unlock new probes midstream. |
| Which everyday obstacle fits the observations? | `diagnose --interactive` | Five questions about execution, access, reference and verified conflict. Unknown or incompatible answers can leave the classification open. |
| How many new relations bind in a port model? | `growth --ports 12 --span 4 --readers 2` | Expected common gain is 16/9 under independent exposures and all-or-none binding. |
| Does checking an analogy improve on selective use? | `analogy --calls 10,6,4 --bad 0.05,0.4,0.7 --check-fee 1.3` | Blind use loses 4.8. Selective use without checks earns 6.0. Two checks raise it to 8.5, an increment of 2.5. |
| Retain, patch, or split? | `split --horizon 20` | Under the defaults, patch and split share the minimum. The calculator reports all minimizers. |
| When should a dependency be rebuilt? | `rollback --horizon 16 --descendants 4 --budget 1` | The single-node comparison uses your costs. The star, leaf and joint-policy examples use their explicitly specified contracts. |

Each command prints JSON. Run `python -m understanding_v2 COMMAND --help` for inputs, or add `--lang cn` after the command. Infinite depths are encoded as `null`; the route output also names unreachable entries. Python APIs retain exact rational numbers for network costs; JSON presents numerical values for ordinary consumers.

## Define a task

```python
from understanding_v2.layer1 import Probe, Understanding, minimum_grounding

u = Understanding(("paid", "refunded"), [Probe("inspect_refund", (False, True))])
plan = minimum_grounding(u, ("include", "exclude"), G=1)
assert plan.within_budget and plan.replay("refunded") == ("exclude", 1)
```

Declare all possible worlds, the permitted measurements and the action in each world. Public record supports may overlap. A noisy conversation is represented by possible symbolic records; the counted reality checks in the exact depth model must be deterministic, truthful and persistent. A formal answer also requires an available way to execute the resulting action. Exhaustive search is intended for small finite problems.

For a dependency graph, `layer2.RollbackNetwork(parents, risk, weight)` accepts a topological ordering. Its `optimal(budget)` includes the option to buy no checks. The early-check comparison assumes fixed demand, independent faults, perfect verification and repairs that introduce no new faults. The conditional analogy model assumes fixed expected call counts across family states. The four-stage solver `joint_plan(horizon, descendants)` uses the paper’s finite action menu. Opening up abstention for individual marked cases changes that optimum.

`reproduce` checks 23 canonical finite results. The large seeded simulations and figure rebuilds are in the monograph’s separate reproduction archive. The four diagnoses are conditional on what the caller observes. The toolkit supplies no calibrated effect estimate for a human learner.

## Citation and related work

Paper 7, *The Structure of Understanding: Grounding, Concept Networks, and Practical Diagnosis*, monograph v1.1 / framework v2.0. [DOI 10.5281/zenodo.24910588](https://doi.org/10.5281/zenodo.24910588) Author: Chengyi Liang, ORCID 0000-0001-5120-217X.

Paper 7 v2.0, *The Structure of Understanding: When to Check, Rebuild, or Act*, framework v3.0. [DOI 10.5281/zenodo.24972102](https://doi.org/10.5281/zenodo.24972102). The [all-versions DOI](https://doi.org/10.5281/zenodo.24910587) identifies the series; the DOI ending in 24910588 identifies v1.1.

1. Formal Models of Understanding and Semantic Information. [10.5281/zenodo.24460714](https://doi.org/10.5281/zenodo.24460714)
2. What Carries from One Inference to the Next?. [10.5281/zenodo.24594966](https://doi.org/10.5281/zenodo.24594966)
3. The Price of Diagnosis. [10.5281/zenodo.24850738](https://doi.org/10.5281/zenodo.24850738)
4. Alignment Without a Dictionary. [10.5281/zenodo.24850818](https://doi.org/10.5281/zenodo.24850818)
5. When to Invent a Concept. [10.5281/zenodo.24850828](https://doi.org/10.5281/zenodo.24850828)
6. The Frontier of Understanding. [10.5281/zenodo.24867198](https://doi.org/10.5281/zenodo.24867198)

Related MIT repositories: [ask-or-act](https://github.com/CoralLips/ask-or-act) · [diagnosis-price](https://github.com/CoralLips/diagnosis-price) · [alignment-and-invention-kit](https://github.com/CoralLips/alignment-and-invention-kit) · [frontier-understanding](https://github.com/CoralLips/frontier-understanding).

[中文说明](README_CN.md) · [MIT license](LICENSE)
