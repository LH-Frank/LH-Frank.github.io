---
layout: post
title: "Online Merging Optimizers｜偏好分数上升时，怎样保住原来的能力？"
description: "从训练结束后的参数插值走向逐步合并，理解 Qwen2 的对齐代价。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/online-merging-optimizers/
---

<div id="study" class="reading-point"></div>

## 用户喜欢的回答和可靠的回答

偏好标注常奖励流畅、清晰和完整。若冗长答案在数据里总是获胜，模型可能开始给原本只需数字的问题附加解释，反而损害严格格式通过率。要确认是否出现对齐代价，需要把偏好任务与原来会做的任务一起保留下来测。

## 先做一个便宜的诊断

论文先在 SFT 权重与偏好优化后的权重之间插值。如果沿着这条线移动能恢复基础任务、同时损失部分奖励，就说明两个目标之间存在可测的取舍。只在终点混合无法改变过去经历的优化路径，因此作者进一步研究每一步如何调整方向。

<div id="mechanism" class="reading-point"></div>

### 从一次插值到每步合并

{% include paper-figure.html id="online-merging-optimizers-fig-1" %}

在线合并方法使用 SFT 相对预训练起点的参数变化，为偏好阶段的更新提供方向信息。不同变体采用不同的稀疏化与合并方式。随机保留并重标度和只保留幅值最大的部分会产生不同偏差，表 2 与保留率实验用来检查方法对超参数的敏感性。

OnDARE 随机保留一部分参数变化并按保留率重标度。OnTIES 先筛选较大变化，再处理符号冲突。两个更新若方向相反，保留哪一部分决定了偏好训练能在多大程度上改变原来的技能。

设某次拟议更新是 0.02，随机保留率为 10%。只看 OnDARE 的稀疏化操作，保留时放大为 0.2，其余时候为零。这个坐标的期望仍是 0.02，单步波动却变大了。混合权重控制参考方向参与多少，与随机留下多少坐标是两个旋钮。

<div id="comparison" class="reading-point"></div>

### 对话指标和常规任务的排序一致吗

表 1 固定 Qwen1.5-7B-Chat 和 UltraFeedback 偏好数据，比较更新规则。MT-Bench 看多轮回答质量，AlpacaEval 2.0 LC 在比较偏好时校正长度，另列常规任务均分来检查原有技能。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 首行是绝对值，其余为相对 AdamW 的变化，LC 增量用百分点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2405.17931v1#page=7">表 1 · 首行是绝对值，其余为相对 AdamW 的变化，LC 增量用百分点 ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">常规均分</th><th scope="col">MT-Bench</th><th scope="col">LC 胜率</th></tr></thead>
    <tbody>
      <tr><th scope="row">AdamW</th><td>58.4</td><td>7.18</td><td>11.66%</td></tr>
      <tr><th scope="row">OnTIES</th><td>+0.5</td><td>−0.08</td><td>+0.91</td></tr>
      <tr><th scope="row">OnDARE</th><td>+1.1</td><td>+0.12</td><td>+0.28</td></tr>
    </tbody>
  </table>
</div>

OnTIES 的长度控制胜率增量比 OnDARE 多 0.63 个百分点，常规任务增量却少 0.6 分。即使校正长度，两种指标也没有选中相同方法。

### 保留率固定时，合并权重该怎么选

表 2 在 OnDARE 内扫描合并权重 α。这样能看到同一种更新规则对超参数的敏感程度。用常规任务均分衡量已有能力，用 MT-Bench 看多轮对话，选取表内五档。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · OnDARE 合并权重扫描，两列越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2405.17931v1#page=8">表 2 · OnDARE 合并权重扫描，两列越高越好 ↗</a></caption>
    <thead><tr><th scope="col">α</th><th scope="col">常规任务均分</th><th scope="col">MT-Bench</th></tr></thead>
    <tbody>
      <tr><th scope="row">10⁻⁴</th><td>7.4</td><td>1.00</td></tr>
      <tr><th scope="row">10⁻⁵</th><td>40.1</td><td>4.37</td></tr>
      <tr><th scope="row">5 × 10⁻⁶</th><td>41.8</td><td>4.66</td></tr>
      <tr><th scope="row">5 × 10⁻⁷</th><td>40.1</td><td>4.79</td></tr>
      <tr><th scope="row">10⁻⁷</th><td>39.2</td><td>4.85</td></tr>
    </tbody>
  </table>
</div>

有一处数字需要回看原表。第 5.3 节文字给出的常规均分峰值位置是 5 × 10⁻⁷，表 2 中最高的 41.8 却对应 5 × 10⁻⁶，两者相差一个数量级。这里按表格列出，不据此推荐唯一系数。即使只按表读，MT-Bench 的最高点也没有与常规任务重合。

## 在 Qwen 中怎样区分两个「在线」

Qwen2 在线采样是从当前策略构造新的回答对。在线合并说的是优化步骤发生时如何处理参数更新。Qwen2.5 第 4.2 节恰好在离线 DPO 中使用在线合并优化器，说明这两个选择可以独立组合。

<div id="open-question" class="reading-point"></div>

复现实验可固定偏好对和起点，比较标准 DPO、训练结束后插值与逐步合并。在相同偏好胜率下比较代码测试、数学准确率和严格格式通过率，才容易看出原有能力保留了多少。

把在线合并与只在最后合并的模型匹配到相同参数距离，再测严格格式通过率，才能区分更新路径和离初始权重更近两种解释。

---

论文原文 · [arXiv 2405.17931v1](https://arxiv.org/pdf/2405.17931v1)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }})
