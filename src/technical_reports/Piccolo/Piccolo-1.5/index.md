---
layout: page
title: "技术报告 Piccolo|Piccolo-1.5: Multimodal Decision Models through Data-Driven Recursive Self-Improvement"
description: "从同一张截图上的多题读出，到 27B 的两段循环。核对 79 个基准的加权方式、解释质量和决策变化。"
model: Piccolo
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /technical-reports/piccolo-1-5/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape | replace: '|', '|<wbr>' }}

Piccolo Team · AgentScope Research · [项目](https://github.com/agentscope-ai/Piccolo) · [11 月 18 日初稿](https://arxiv.org/pdf/2611.24651v1) · [12 月 31 日修订稿](https://arxiv.org/pdf/2611.24651v2) · [27B 模型卡](https://huggingface.co/agentscope-ai/Piccolo1.5-27B/blob/6f980b37c49341da67822390c043eb1c7a92818f/README.md)

<div id="study" class="reading-point"></div>

用户打开日历，想查空闲时间。助手可以读取日程、发出邀请，或者追问日期。把动作列出来交给模型打分，调用方就能在执行前看到三个候选各占多少概率。这里有个容易忽略的前提。**如果候选里少了“追问日期”，即使另外两项的概率之和是 1，也无法说明它们足以解决问题。**

同一个 arXiv 编号下，22 页初稿讨论 Piccolo 1.0，40 页修订稿换了标题，扩展到 4B、9B、27B 三档 Piccolo-1.5。27B 发布权重以 Qwen3.5 为基础。本篇按 Piccolo 项目归档，考察三个问题。候选如何变成概率？额外计算花在哪里？选对动作和解释得好能否分开验证？

<div id="mechanism" class="reading-point"></div>

## 从一张截图到四种输出

{% include paper-figure.html id="piccolo15-fig-2" %}

**视觉与文本输入。** 视觉编码器把截图转成视觉表示，连接器把它送进语言主干。提示把观察、问题和候选排在一起，每个候选分配一个能由单个词元表示的标签。按[固定配置](https://huggingface.co/agentscope-ai/Piccolo1.5-27B/blob/6f980b37c49341da67822390c043eb1c7a92818f/config.json)，27B 有 27 层视觉网络，语言隐向量宽 5,120，24 个查询头共享 4 组键值。打分时全注意力层可以双向阅读整份提示，线性注意力层 Gated DeltaNet 仍沿输入顺序更新。

**候选读出。** 按[式 1 至 3](https://arxiv.org/pdf/2611.24651v2#page=4)，取最后一个提示位置的隐向量，经原语言模型输出头投影，只抽标签对应的行做 softmax。若三个标签的分数是 ln 6、ln 3、0，按论文公式归一化就得到 0.6、0.3、0.1。删掉第二项，保持其余分数不变，第一项立即变成 6/7。这是公式演算，实际改写提示还会改变隐状态。发布配置另列有决策温度 1.7388。

**定位。** BBox 把框拆成左、上、右、下四个边界。RefCOCO+ 上每条边从 11 条线里选一条，相邻位置差图宽或高的十分之一。小物体偏一格就可能失去大半重叠。AndroidControl 还要根据历史决定下一步动作，两者的成功条件不同。

**多题与解释。** 一份材料后可放多个问题，每道题在自己的位置从同一个头读取概率。同一个 B 在两题中可以指不同选项。选择完成后，模型才拿标签和提示用整个词表生成理由。联合监督可能改变选择器，选择后才接入的适配器可以单独检验理由。[多题读出与解释实验](/blogs/multimodal/piccolo-shared-state/)给出六种布局和两个解释预算。

## 训练如何决定下一轮该改什么

{% include paper-figure.html id="piccolo15-fig-5" %}

**训练信号。** 对正确标签或教师提供的候选分布计算交叉熵。多题时对有监督的位置取平均。固定目标分布后，交叉熵减去目标熵得到 KL 散度。它会奖励更合理的概率分配，即使最高分标签没变。研究团队还在相同起点、样本和更新预算下比较了策略优化。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.4 节 M1 · 同一组内分数越高越好，两个开发任务分开读">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=14">第 4.4 节 M1 · 同一组内分数越高越好，两个开发任务分开读 ↗</a></caption>
    <thead><tr><th scope="col">问题</th><th scope="col">训练或推理设置</th><th scope="col">分数</th><th scope="col">组内参照</th></tr></thead>
    <tbody>
      <tr><th scope="row">文本开发集</th><td>训练和推理都用因果注意力</td><td>68.20</td><td>基线</td></tr>
      <tr><th scope="row">文本开发集</th><td>仅推理切成双向</td><td>68.14</td><td>−0.06</td></tr>
      <tr><th scope="row">文本开发集</th><td>训练和推理都用双向</td><td>69.01</td><td>+0.81</td></tr>
      <tr><th scope="row">Public Vision</th><td>候选交叉熵</td><td>77.31</td><td>基线</td></tr>
      <tr><th scope="row">Public Vision</th><td>GRPO 固定权重</td><td>77.13</td><td>−0.18</td></tr>
      <tr><th scope="row">Public Vision</th><td>GRPO 按置信度和学习进度加权</td><td>77.35</td><td>+0.04</td></tr>
    </tbody>
  </table>
</div>

上半组只改变全注意力的可见范围。推理时临时放开遮罩没有复现训练时同步改变的收益。下半组在公开视觉决策题上测试同样的选择接口，样本权重就能让 GRPO 与交叉熵交换次序。原文未给这 0.04 分差距的重复试验误差。

**数据与模型迭代。** 先把开发题按技能和来源分组。两个版本都答错时检查覆盖和标签，一个版本独自答对时寻找互补能力。训练分支从相同起点比较数据配比，组合分支则冻结父模型，搜索每层混合系数。新方案要回到相同题目检查新增错误。[逐题看数据和权重合并](/blogs/pre-training/piccolo-rsi/)还原了总分持平时换掉的 40 道题。附录 F 的约 8,050 加速卡小时涵盖两轮 27B 探索中有时长记录的训练尝试，包含失败运行，未计小模型、合成、评测和权重搜索。

<div id="comparison" class="reading-point"></div>

## 实验一　把定位和整步动作分开测

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.2 节、附录表 6 · 准确率 % ↑，样本数分别为 1,500 与 3,853">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=12">第 4.2 节、附录表 6 · 准确率 % ↑，样本数分别为 1,500 与 3,853 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">RefCOCO+ 框 IoU ≥ 0.5</th><th scope="col">AndroidControl IDD High 完整动作</th></tr></thead>
    <tbody>
      <tr><th scope="row">Piccolo 1.0 4B</th><td>45.73（686 个命中，复算）</td><td>本节未列</td></tr>
      <tr><th scope="row">Piccolo-1.5 4B</th><td>54.27（814 个命中，复算）</td><td>55.15</td></tr>
      <tr><th scope="row">Piccolo-1.5 9B</th><td>45.00</td><td>57.49</td></tr>
      <tr><th scope="row">Piccolo-1.5 27B</th><td>78.93</td><td>71.53</td></tr>
    </tbody>
  </table>
</div>

IoU 是预测框与标注框的交集面积除以并集面积。4B 同规模多命中 128 个，按原始计数相差 8.53 个百分点。9B 比 4B 的框命中低 9.27 个百分点，完整动作却高 2.34 个百分点。两列采用不同场景和题目，不能把 27B 两列的差解释成从定位到执行损失的成功率。

## 实验二　同一份权重再算一段

{% include paper-figure.html id="piccolo15-fig-13" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 13 和附录 G.2 · 开发检查点相对单遍的三项均分增量 ↑，层号从 1 开始">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=15">图 13 和附录 G.2 · 开发检查点相对单遍的三项均分增量 ↑，层号从 1 开始 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">A / B 的层号</th><th scope="col">语言层调用</th><th scope="col">视觉侧变化</th><th scope="col">均分增量</th></tr></thead>
    <tbody>
      <tr><th scope="row">4B</th><td>13–16 / 17–20</td><td>32 → 40</td><td>无</td><td>+0.89</td></tr>
      <tr><th scope="row">9B</th><td>5–8 / 9–12</td><td>32 → 40</td><td>另重复第 19 层</td><td>+1.40</td></tr>
      <tr><th scope="row">27B</th><td>25–36 / 37–48</td><td>64 → 88</td><td>无</td><td>+2.54</td></tr>
    </tbody>
  </table>
</div>

先算 A、再算 A，然后连算两次 B。第二次使用第一次改写后的状态。27B 配置用从 0 开始的半开区间 [24, 36) 和 [36, 48)，每段先完整写入，再按 0.375 写入第二遍增量。例如状态由 2 经第二次运算得到候选 6，实际写回 2 + 0.375 × (6 − 2) = 3.5。这个系数来自发布模型，图 13 测的是开发检查点。

三项分别是 Public Vision 的视觉决策、HarnessJevBench hard 与 DataJevBench 的工作流程判断。27B 在 Harness 上涨 6.10 分，按展示值复算，另两项合计约涨 1.52 分。不能据此断言每项都涨了 2.54 分。4B、9B 用 PPU，27B 用 H20，同一规模内固定权重和后端。9B 还改变视觉深度，无法把 1.40 分拆成纯语言层贡献。

换一个更严格的问题，保持推理顺序不变，训练时重复用层还有帮助吗？两次 27B 配对研究在 Public Vision 上分别变化 +0.03 和 −0.22。相比之下，[Dory2.0](/technical-reports/dory-2-4b/)从预训练就学习多种循环深度，还用深一轮的预测监督浅一轮。两种模型没有共同的成本与任务协议，适合对照循环的放置位置。

## 实验三　79 个基准如何合成一个分数

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 节选 · 三个领域与综合分 0–100 ↑，平均名次 ↓，每档各自排名">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=11">表 3 节选 · 三个领域与综合分 0–100 ↑，平均名次 ↓，每档各自排名 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">文本</th><th scope="col">多模态</th><th scope="col">安全决策</th><th scope="col">综合</th><th scope="col">平均名次</th></tr></thead>
    <tbody>
      <tr><th scope="row">Piccolo 1.0 4B</th><td>66.84</td><td>57.10</td><td>44.30</td><td>56.08</td><td>7.89</td></tr>
      <tr><th scope="row">Piccolo-1.5 4B</th><td>73.03</td><td>64.54</td><td>48.96</td><td>62.18</td><td>3.94</td></tr>
      <tr><th scope="row">Piccolo 1.0 9B</th><td>69.58</td><td>62.04</td><td>42.95</td><td>58.19</td><td>5.22</td></tr>
      <tr><th scope="row">Piccolo-1.5 9B</th><td>74.43</td><td>63.52</td><td>46.49</td><td>61.48</td><td>3.33</td></tr>
      <tr><th scope="row">Piccolo 1.0 27B</th><td>76.42</td><td>72.31</td><td>57.30</td><td>68.68</td><td>8.00</td></tr>
      <tr><th scope="row">GLiDE v1.2.1 Loop</th><td>79.75</td><td>70.33</td><td>67.78</td><td>72.62</td><td>5.00</td></tr>
      <tr><th scope="row">Piccolo-1.5 27B</th><td>79.69</td><td>72.79</td><td>67.28</td><td>73.25</td><td>4.00</td></tr>
    </tbody>
  </table>
</div>

先按能力聚合，每个领域六项能力，最后 18 项等权。平均名次是在规模组内按各能力排位再取平均。用表中显示的两位小数相减，27B 比 GLiDE 的文本少 0.06，安全决策少 0.50，多模态多 2.46。论文第 10 页给出的文本和多模态两项差分别为 0.07 和 2.45，和展示值的差都在 0.01 分。按三列展示值相加再除以三得到约 +0.63。把多模态权重降为零，另两项各占一半，差距会变成 −0.28。这个改权演算和[图 14](https://arxiv.org/pdf/2611.24651v2#page=15)逐个去掉一项时仍领先可以同时成立。

<div id="open-question" class="reading-point"></div>

**如果应用只读截图，下一步先选哪组实验？** 固定真实候选集合，在同一硬件上比较单遍与循环，按目标大小分别报告框命中、完整动作和尾部时延。再加入“以上皆不合适”并抽掉部分正确选项，检查模型在候选不完整时能否拒答。以上为待做实验，本文只核对了论文、发布配置和表中计算。

</div>
