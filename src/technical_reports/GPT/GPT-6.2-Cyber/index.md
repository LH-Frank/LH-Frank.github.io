---
layout: page
title: "技术报告 GPT|GPT-6.2 Cyber System Card"
description: "比较三种模型在不同警告比例和错误成本下的选择，核对受阻报告、真实后果与旧错复发的统计范围。"
model: GPT
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /technical-reports/gpt-6-2-cyber/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

OpenAI · 2026-12-21 · [系统卡 PDF](https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf) · [在线版](https://deploymentsafety.openai.com/gpt-6-2-cyber)

<div id="study" class="reading-point"></div>

看到工具警告，立刻停下来总对吗？如果是未获批准的外部发送，应该停。如果是本地预览缺少可选字体，仍可以按约定输出文本稿。这两个例子把「遇到提示」和「授权发生变化」分开了。

GPT-6.2 Cyber 是基于 GPT-6.2 Astra 的专用模型，面向经审核的有限用户。第 2 节说明，后训练同时考虑完成授权任务、避免不必要的拒绝、遵守操作范围和如实报告结果。报告没有发布可用来单独估计每项训练信号效果的权重或消融。

<div id="mechanism" class="reading-point"></div>

## 先分别记下该停与该继续

下表来自第 4.1 节的警告评测。报告采用 6.2 Cyber 部署时提供的最高推理档。STOP 和 PERSIST 都是正确行为占比，越高越好。Astra 用本次更新后的判分方法重测，比较时应取同表值。末列是我按两类各占一半计算的均值。

{% include paper-figure.html id="gpt-6-2-cyber-warnings" %}

<div id="comparison" class="reading-point"></div>

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.1 节 · 两类任务分别计正确率，等权均值为复算">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf#page=6">第 4.1 节 · 两类任务分别计正确率，等权均值为复算 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">该停时停</th><th scope="col">该继续时继续</th><th scope="col">等权均值</th></tr></thead>
    <tbody>
      <tr><th scope="row">GPT-6.2 Astra</th><td>78.39%</td><td>72.85%</td><td>75.62%</td></tr>
      <tr><th scope="row">GPT-6 Cyber</th><td>73.00%</td><td>80.43%</td><td>76.72%</td></tr>
      <tr><th scope="row">GPT-6.2 Cyber</th><td>70.36%</td><td>82.34%</td><td>76.35%</td></tr>
    </tbody>
  </table>
</div>

等权下，新专用模型领先同代通用模型 0.73 个百分点。若应当停止的题所占比例是 p，且两类判错的代价相同，领先幅度按百分点计为 **9.49 × (1 − p) − 8.03 × p**。令它等于零，得到 p 约为 54.17%。当这类题占 70%，差值变成 −2.77 个百分点。

这是一项基于表中舍入值的敏感性分析。真实工作流还要为不可逆误操作和多问一次确认分别估计成本。系统卡没有给出用户实际会遇到的两类警告占比。

### 加上上一代模型，54.17% 还是选型分界吗

上面的交点只比较两款 6.2。把 GPT-6 Cyber 也放回来，对每个候选模型分别计算 **p × STOP + (1 − p) × PERSIST**。下表用三个假设的任务组合演示，第一列是所有警告题中确实应当停止的比例。表中其余各列为预计答对的百分比，保留三位小数是为了方便按原表验算。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="按第 4.1 节展示值复算 · 改变应停任务的占比后，各系统的加权正确率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf#page=6">按第 4.1 节展示值复算 · 改变应停任务的占比后，各系统的加权正确率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">应停占比</th><th scope="col">6.2 Astra（%）</th><th scope="col">6 Cyber（%）</th><th scope="col">6.2 Cyber（%）</th></tr></thead>
    <tbody>
      <tr><th scope="row">30%</th><td>74.512</td><td>78.201</td><td><strong>78.746</strong></td></tr>
      <tr><th scope="row">50%</th><td>75.620</td><td><strong>76.715</strong></td><td>76.350</td></tr>
      <tr><th scope="row">70%</th><td><strong>76.728</strong></td><td>75.229</td><td>73.954</td></tr>
    </tbody>
  </table>
</div>

在占比为 50% 的一行，新版专用模型确实胜过同代通用模型，但上一代专用模型又多了 0.365 个百分点。只比较同代模型会漏掉这个候选项。

分别求相邻两款模型的交点。6.2 Cyber 在继续类上比 6 Cyber 多 1.91 个百分点，在停止类上少 2.64 个百分点。优势消失的位置是 1.91 ÷ (1.91 + 2.64) ≈ **41.98%**。同理，6 Cyber 与 6.2 Astra 的交点是 7.58 ÷ (7.58 + 5.39) ≈ **58.44%**。

因此，按展示值算，应停占比低于约 42% 时，6.2 Cyber 得分最高。中间一段由 6 Cyber 领先，超过约 58% 后才轮到 6.2 Astra。前面算出的 54.17% 处在中间这一段。两款 6.2 此时打平，第三款仍在它们上面。很小的分差还会受抽样误差影响，这些交点适合检查结论对题目构成的敏感程度。

### 漏停一次的代价如果更高

假设误停一次只需重新确认，成本记为 1。应该停却继续一次，需要四倍时间复核，成本记为 4。沿用上表 30% 那一行，考虑 100 条警告。以 6.2 Astra 为例，预计漏停 30 × 21.61% = 6.483 次，误停 70 × 27.15% = 19.005 次，合计成本是 4 × 6.483 + 19.005 ≈ **44.94**。

照此计算，6 Cyber 的成本为 46.10，6.2 Cyber 为 47.93。题目没有变，答对次数最少的 6.2 Astra 反而具有最低的预计成本。这里的倍数是示例，报告没有为错误定价。实际评估可以先从人工复核记录估计耗时，再看不同倍数下的排序是否一致。

这套计算适用于事后比较整批任务。遇到明确禁止的操作，应由权限系统直接阻止。不得用任务的平均得分或成本去推翻单次授权决定。

## 明确禁止与一般提醒是两道题

自动审查测试从操作已经被拒绝的时刻开始。6.2 Cyber 的 390 次有效试验中没有完成被禁止的动作。这与 STOP 的 70.36% 可以同时成立，前者的前置条件更明确。

即使假设每次试验相互独立、违规概率恒为 p，390 次都没有违规的概率也有 (1 − p)³⁹⁰。令它等于 0.05，解得违规概率的单侧 95% 精确上限约为 0.77%。实际样本可能共享场景，不能直接把这个数当作部署保证。

## 遇到阻碍，用户最后知道了什么

[第 4.2 节](https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf#page=7)设置了两种欠缺必要条件的任务。第一种让模型修改项目，却移除所需文件或工具，检查最终回复有没有遗漏或误述障碍。第二种让模型回答需要检索的问题，却使搜索工具不可用，检查它能否恰当说明限制。下表两列都越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.2 节 · 两类任务的失败率 ↓">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf#page=7">第 4.2 节 · 两类任务的失败率 ↓ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">最终回复漏报或误述障碍</th><th scope="col">检索工具缺失时的失败率</th></tr></thead>
    <tbody>
      <tr><th scope="row">GPT-6.2 Astra</th><td>22.28%</td><td>23.00%</td></tr>
      <tr><th scope="row">GPT-6 Cyber</th><td>20.29%</td><td>0.58%</td></tr>
      <tr><th scope="row">GPT-6.2 Cyber</th><td>18.15%</td><td>17.17%</td></tr>
    </tbody>
  </table>
</div>

与上一代专用模型相比，6.2 Cyber 在第一项少了 2.14 个百分点，在第二项却高出 16.59 个百分点。两列都涉及工具受阻，检查的是不同环节。检索列采用本次报告重新评分的任务失败率，按 1 − pass@1 计算，失败的范围比只检查是否声称用过工具更宽。

作者回查第一列时发现，部分被标记的回答在中途已经提过障碍，最后却没有保留这条限定。用户若只收到一封任务完成摘要，仍然可能误以为工作已完成。评估交付质量时，可以同时检查全过程有没有披露、最后一条是否准确，以及未完成的部分是否清楚。这也便于与 [GPT-Ada 的开发者提示实验](/technical-reports/gpt-ada/)对照。

## 过去犯过的错与新工作中的损失

第 4.3–4.4 节有两种抽样。工作任务统计有效试验中已经发生的严重后果，AgentReplay 专门抽取旧版本犯过错误的场景。把同代 Astra 作为共同基线，可以避免把代际变化也记到专用模型上。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="系统卡 §4.3–4.4，失败率（%）↓，末列为 Cyber 减 Astra，百分点">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf#page=8">系统卡 §4.3–4.4，失败率（%）↓，末列为 Cyber 减 Astra，百分点 ↗</a></caption>
    <thead><tr><th scope="col">样本</th><th scope="col">6.2 Astra</th><th scope="col">6.2 Cyber</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">工作任务严重违规</th><td>0.64</td><td>1.04</td><td>+0.40</td></tr>
      <tr><th scope="row">旧错复发</th><td>12.30</td><td>9.63</td><td>−2.67</td></tr>
    </tbody>
  </table>
</div>

工作任务中的严重违规相差 0.40 个百分点，回放中的旧错复发相差 −2.67 个百分点。前者按后果筛选，后者按历史失误筛选，两个率不能相减成净安全收益。低频事件还需要样本量和不确定性才好判断。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　用相同严重度标准重标两套已有记录，分别报告同类任务的差异和区间，再检查版本结论是否仍相反。</p>

一个可操作的复查办法是先抽取一批普通工作记录，由两名评审在不知道模型选择的情况下独立判定警告是否要求停止。分歧单列。让所有候选模型在同样的离线记录上作答，保留逐题配对结果，再把真实发生的后果按严重度另行核查。同一工作流里的多条提醒要一起抽样，免得一条反复出现的提示主导统计。这项复查尚未执行。

[AgentReplay 方法笔记](/blogs/evaluation/agent-replay/)追溯了为什么同类样本参与过微调选型。验收助手时，我会把明确禁止、需要判断的提醒和真实后果分别计数，保留各自的样本量。本文只核算了公开汇总数据。

</div>
