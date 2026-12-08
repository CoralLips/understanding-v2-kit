# 理解结构工具包

你和同事都同意统计“今天的交易”。对于昨天创建、今天付款的订单，你们会得出同一个结果吗？这个包先计算现有证据还分不开哪些做法、最少要核对几次，再计算确认之后应该继续沿用、暂时打补丁，还是重建一个会影响下游的定义。

## 在本地运行

需要 Python 3.10 或更高版本。运行时仅使用标准库。在本目录执行：

```sh
python -m understanding_v2 diagnose --referents-aligned no --alignment-suffices yes --lang cn
python -m understanding_v2 routes --width 4 --missing --lang cn
python -m understanding_v2 analogy --lang cn
python -m understanding_v2 reproduce --lang cn
python -B -m unittest discover -s tests -v
```

也可以离线安装本地成品，执行 `python -m pip install --no-index --no-deps dist/understanding_v2_kit-0.2.0-py3-none-any.whl`。从源码安装可执行 `python -m pip install .`，构建需要 setuptools 和 wheel。安装后也可用 `understanding-v2` 命令。

## 第七篇专著第 2.0 版的三个计算器

工具包 0.2.0 新增三个命令，对应单方程框架第 3.0 版的交付与核验决策。Python 函数与模块同名，例如 `from understanding_v2.confirm import confirm`。函数保留精确有理数。三个新命令加 `--exact` 后，非整数结果会以分数字符串写入 JSON。

```sh
python -m understanding_v2 upkeep --k 5 --horizon 8 --beta 1/4 --lang cn
python -m understanding_v2 confirm --q 1/2 --t 1/5 --s 1/100 --alpha 1/10 --nu 2/5 --exact --lang cn
python -m understanding_v2 bellman --horizon 2 --lang cn
python -m understanding_v2 bellman --horizon 8 --lang cn
```

| 命令 | 怎样读示范结果 |
|---|---|
| `upkeep` | 补丁与重构都能保证零错。五个特例要用八期，补丁花 15，重构花 12。四个特例打平，五个首次严格值得重构；只有三个特例时，要到二十期才打平。边界字段也能指出门槛反向、没有门槛或始终平价。 |
| `confirm` | 只能问一次，误收与误拒各亏 1。用上面这组参数，先问再选择性验收花 0.19，直接验收花 0.20。正向答复区间内，虚报率 0.50 时付费问打平，从 0.60 起连免费问也省不下钱。把反向答复也算进去，免费零收益区间为 [0.60, 0.975]。其中 0.90 完全无信息，其余点仍传递信息，但最低决策成本不变。基准按输入的先验与价格选取不问时的最优行动。 |
| `bellman` | 真机验收一次花 4。用两期时直接打补丁花 7.5，先查花 7.75。用八期时先查花 10，直接改建至少花 12。好件沿用，坏件重构；各条可达分支的选择见 `after_check`。 |

`upkeep --help` 和 `bellman --help` 可查看安装费、初始规模与规模增速等参数。原有 `split` 比较分类时残留的执行错误，新增 `upkeep` 比较两个零错方案长期要花的维护费。原有七个命令继续按 0.1.0 的方式运行。

## 两层分别回答什么

| 你想判断什么 | 用什么 | 怎样读结果 |
|---|---|---|
| 能不能保证做对，最少查几次？ | `layer1.minimum_grounding(U,T,G=None)` | 提供可能世界、许可的观察和每个世界要求的动作。返回最坏情况的最少核验数、查询树，以及给定预算是否足够。 |
| 先学一个前置操作有无用处？ | `routes --width 4 --missing` 或 `layer1.compare_routes` | 缺一个单点接口时，直查不能保证做对；先校准再读一次，一共两次。按序保留完整记录和分阶段取最坏值可能给出不同结果。 |
| 现在到底卡在哪里？ | `diagnose --interactive --lang cn` | 回答五个观察问题。指的是不同对象，先各自指出对象；已对齐对象却要求相反动作，找一个交付时也可观察的新区别。观察不足或有冲突时会返回未定。 |
| 新内容有多少能接上旧理解？ | `growth --ports 12 --span 4 --readers 2` | 双方独立看到接口、且只有全部绑定才会生效时，期望共同接通 16/9 条新关系。 |
| 值得花钱检查类比吗？ | `analogy --calls 10,6,4 --bad 0.05,0.4,0.7 --check-fee 1.3` | 一律照搬为 −4.8，不核验但筛选用途为 +6.0，筛选并核验为 +8.5。核验本身多赚 2.5。 |
| 临时补还是永久拆？ | `split --horizon 20` | 默认条件下，20 次使用时两者同为最优。提供平局和三项损失，便于检查实际期限和异常率改变后怎么办。 |
| 先修根还是先查叶？ | `rollback --horizon 16 --descendants 4 --budget 1` | 单节点决策使用你提供的成本；两张示例图和四步联合决策各自使用文中的假设。 |

命令输出 JSON。在子命令后加 `--help` 查看参数，`--lang cn` 显示中文说明。路线没有有限解时输出 `null`，另列出哪一项不可达。Python 网络接口保留精确分数。

## 写入自己的小问题

```python
from understanding_v2.layer1 import Probe, Understanding, minimum_grounding

u = Understanding(("已支付", "已退款"), [Probe("查退款标记", (False, True))])
plan = minimum_grounding(u, ("计入", "排除"), G=1)
assert plan.within_budget and plan.replay("已退款") == ("排除", 1)
```

多种情况可以产生同一段对话。第一层可以记录这些重叠的符号结果；计入核验次数的现实接口则须正确、稳定且不改变被查对象。查询树只涉及声明过的有限世界，算出正确答案后仍要有办法执行。小任务可精确穷举，世界与接口不断增加时计算量可能迅速上升。

自定义网络可用 `layer2.RollbackNetwork(parents, risk, weight)` 按依赖顺序列出各节点，然后用 `optimal(budget)` 比较全部可行子集，包括一次也不查。提前验真的结论依赖需求固定、故障独立、检查可靠和修复不引入新错误。类比核验公式还要求家族失效与否不改变预期使用次数。`joint_plan(horizon, descendants)` 计算论文规定的四步行动；如果可以只对带标记的对象暂缓执行，就要更换行动菜单。

`reproduce` 核验 23 项典型有限算例。论文的大规模固定种子模拟和双语图表另由随稿复现包重建。四种粗诊断取决于调用者提供的观察，学到多少、干预是否对真人有效仍需另外测量。

## 引用

系列第七篇《理解的结构：现实锚定、概念网络与实践诊断》，专著 v1.1，理论框架 v2.0。[DOI 10.5281/zenodo.24910588](https://doi.org/10.5281/zenodo.24910588) 作者梁成奕（Chengyi Liang），ORCID 0000-0001-5120-217X。

第七篇第 2.0 版《理解的结构：何时核验，何时重构，何时行动》，理论框架第 3.0 版。[DOI 10.5281/zenodo.24972102](https://doi.org/10.5281/zenodo.24972102)。[全版本系列 DOI](https://doi.org/10.5281/zenodo.24910587) 是 24910587，上一段的 24910588 对应第 1.1 版。

1. Formal Models of Understanding and Semantic Information. [10.5281/zenodo.24460714](https://doi.org/10.5281/zenodo.24460714)
2. What Carries from One Inference to the Next?. [10.5281/zenodo.24594966](https://doi.org/10.5281/zenodo.24594966)
3. The Price of Diagnosis. [10.5281/zenodo.24850738](https://doi.org/10.5281/zenodo.24850738)
4. Alignment Without a Dictionary. [10.5281/zenodo.24850818](https://doi.org/10.5281/zenodo.24850818)
5. When to Invent a Concept. [10.5281/zenodo.24850828](https://doi.org/10.5281/zenodo.24850828)
6. The Frontier of Understanding. [10.5281/zenodo.24867198](https://doi.org/10.5281/zenodo.24867198)

相关 MIT 仓库：[ask-or-act](https://github.com/CoralLips/ask-or-act) · [diagnosis-price](https://github.com/CoralLips/diagnosis-price) · [alignment-and-invention-kit](https://github.com/CoralLips/alignment-and-invention-kit) · [frontier-understanding](https://github.com/CoralLips/frontier-understanding)。

[English README](README.md) · [MIT 许可证](LICENSE)
