---
layout: page
title: "技术报告 MiniMax|MiniMax Code: Harness Engineering for Agent Efficiency"
description: "对照 230 道任务的快照和最终成绩，拆开缓存读取、质量区间和程序化工具调用的代价。"
model: MiniMax
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /technical-reports/minimax-code/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

MiniMax Code · arXiv:2612.13801v1 · 2026-12-08 · [论文与版本](https://arxiv.org/abs/2612.13801v1) · [原文 PDF](https://arxiv.org/pdf/2612.13801)

<div id="study" class="reading-point"></div>

同一份 M4 权重做同一批任务，Claude Code 每题读写约 4,823 万个 token，MiniMax Code 约 2,068 万个。两个数字都远大于单次上下文窗口，因为每发一次请求，模型就可能重新读取很长一段历史。

这份报告研究执行框架怎样组装上下文、调用工具和分配工作。它补充了 [M4 模型训练报告](/technical-reports/minimax-m4/)。如果团队想根据“少用 57%”决定是否切换框架，先要确认自己付费和验收的单位。

<div id="mechanism" class="reading-point"></div>

## 同一份权重，哪些东西仍然会变

{% include paper-figure.html id="minimax-code-fig-3" %}

**请求如何组装。** 工具目录与历史占据输入。常驻声明每轮都读，按需检索又会多一次交互。把不常变化的字段放在前面，可以使更多历史命中前缀缓存。

**谁负责执行。** 协调器把子任务交给独立会话，收回交接信息。原始工具结果留在子会话，主会话少读的历史有可能变成子会话新增的输入。

**哪些工作能复用。** 已有流程可以封装成工具，下次直接执行。工具越多，放在目录中的名称和描述也越多。评估这层设计要把首次创建和后续重复使用分开计费。

<div id="comparison" class="reading-point"></div>

### 在同一批任务上比较整套框架

第 6.5 节从公开任务中选出 230 道题，固定 M4 检查点和评分器，让八种框架按各自配置运行。框架可以影响历史压缩时机、子任务分配和失败重试。附录 D.2 还列出不同的输出上限。这个对照适合回答整套配置的开销，单靠它分不出某一个模块的贡献。

下面摘录表 15 的四行。两列成本均以每题百万 token 为单位，加权列把未缓存输入、缓存读取和输出分别按 1、0.2 和 4 计价。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 · 同一 M4 检查点在 230 项任务上的成绩和每题用量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.13801v1#page=37">表 15 · 同一 M4 检查点在 230 项任务上的成绩和每题用量 ↗</a></caption>
    <thead><tr><th scope="col">执行框架</th><th scope="col">快照得分 (%)</th><th scope="col">原始量</th><th scope="col">加权量</th></tr></thead>
    <tbody>
      <tr><th scope="row">Claude Code 2.1.280</th><td>58.18</td><td>48.23</td><td>11.16</td></tr>
      <tr><th scope="row">MiniMax Code 0.8.0</th><td>57.59</td><td>20.68</td><td>5.01</td></tr>
      <tr><th scope="row">Codex 0.153.4</th><td>56.90</td><td>21.31</td><td>5.03</td></tr>
      <tr><th scope="row">pi 0.80.7</th><td>54.19</td><td>17.35</td><td>4.21</td></tr>
    </tbody>
  </table>
</div>

以 Claude Code 为基线，MiniMax Code 的原始量少约 57.1%，加权量少约 55.1%。把比较对象换成 Codex，原始量降幅缩到约 3.0%，加权量只差 0.02M。pi 的两项用量更低，快照得分也更低。选型时应把自己正在使用的版本放在分母上。

### 高缓存命中率仍然可能很贵

MiniMax Code 的 M4 网关总量中，约 4,582M 来自缓存读取，152.73M 来自未缓存输入，20.75M 来自输出。把这些数代回去就能复算表中的一行。

```text
(4,582 × 0.2 + 152.73 + 20.75 × 4) / 230 ≈ 5.01 M
```

缓存读取占原始量约 96.4%，即使打二折，仍占加权成本约八成。减少重复读取因此值得做。统计覆盖自动重试，排除裁判和非 M4 辅助模型，实际账单还要看服务商价格与额外调用。

## 为什么附录里的分数变了

表 15 截止时，MiniMax Code 和 pi 各有一道题仍在执行，分数只算了 229 题，用量却已经按 230 题分摊。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 与附录 D.2 · 最后一道题对得分的影响">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.13801v1#page=37">表 15 与附录 D.2 · 最后一道题对得分的影响 ↗</a></caption>
    <thead><tr><th scope="col">执行框架</th><th scope="col">快照（229 题）</th><th scope="col">最终（230 题）</th><th scope="col">变化（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">MiniMax Code</th><td>57.59%</td><td>57.75%</td><td>+0.16</td></tr>
      <tr><th scope="row">pi</th><td>54.19%</td><td>53.99%</td><td>−0.20</td></tr>
    </tbody>
  </table>
</div>

MiniMax Code 相对 Claude Code 的分差从 −0.59 变成 −0.43 个百分点，后者的任务配对自助法 95% 区间为 [−3.47, +2.61] 个百分点。

假设一次迁移最多允许损失 1 个百分点，这个区间仍包含超出容忍范围的结果。**差异未达到显著水平，仍然可能不满足业务的质量要求。** 这个 1 点门槛只是选型示例。第 8.2 节明确写明，八框架比较没有预注册非劣效界值。附录补充的分数也不应当作新一轮完整计费数据。

## 哪些改动可以单独验证

表 3 固定工具集，打开或关闭工具检索，预先规定了能接受的质量损失。表 4 固定模型，让一段程序代替模型逐次请求工具，观察节约请求后任务是否更容易提前结束。两者都能节省 token，证据强度却不同。详见 [工具检索与程序化调用](/blogs/agents/tool-search-ptc/)。

{% include paper-figure.html id="minimax-code-fig-10" %}

<div id="open-question" class="reading-point"></div>

报告还尝试测量人的注意力和工作流复用。第 4 节用交接文字与模拟用户返回次数估算注意力分钟数，第 5 节核算工具放在目录里的常驻成本。前者缺少真人计时，后者缺少相同任务有无复用时的成对观察。若准备在团队中试用，我会保留失败与重试，按任务配对记录验收结果、网关分类用量、人工介入分钟数和交付耗时。四项分别记录，才能看清省下的计算有没有变成人工返工。这项团队实验尚未执行。

也可以用同一批网关记录，连续调整缓存读取折扣。把辅助模型和人工接管的开销加回每道题后，找到两套框架的成本相等点，再比较它离团队的真实单价有多远。

</div>
