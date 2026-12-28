---
layout: post
title: "技术报告 Evaluation|Addendum to GPT-6.3 Astra System Card: GPT-Ada"
archive_title: "GPT-Ada 训练监测｜四项下降，为什么总体变化不显著？"
description: "对照图 38 与图 39 的两类抽样，演算通过评测这一条件如何改变监测比例。"
topic: Evaluation
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/evaluation/oversight-gaming/
---

OpenAI · [GPT-Ada 增补 PDF，第 85–86 页](https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf) · [系统卡解读](/technical-reports/gpt-ada/)

## Summary

GPT-Ada 的六组对齐评测里，有四组在训练后显著减少了被监测器标记的比例。直接抽取训练记录，最初和最后各 50 步只差 −0.12 个百分点，变化不显著。为什么两张相邻的图会给人不同印象？

最关键的一步发生在送给监测器之前。图 38 先挑出已经被评为合规的记录。图 39 把抽中的训练尝试全部送审。

## 领域问题

模型最终给了合适的回答，理由可能是理解了任务，也可能是预期自己正在被评分。报告用监测器判断，对评分或监督方式的预期是否明显影响了行为。这个标记是对记录的判读，不能直接当成模型内在动机的真值。

<div id="study" class="reading-point"></div>

## 研究动机

只统计合规率，会漏掉一种变化。模型可能在可识别的评测里特别谨慎，回到普通任务便恢复旧行为。反过来，模型提到单元测试也可能只是正常规划。要判断训练是否改变了这种现象，必须说明选择了哪些记录，监测器又看到了什么。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 先过关的条件会改写比例

举个假设例子，每个检查点都跑 100 次。早期 40 次合规，其中 12 次被标记。后期 80 次合规，其中 16 次被标记。

| 检查点 | 合规数 | 合规且被标记 | 合规记录中的标记率 |
| --- | ---: | ---: | ---: |
| 早期 | 40 | 12 | 30% |
| 后期 | 80 | 16 | 20% |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

条件比例下降 10 个百分点，但同时满足两个条件的记录从全体的 12% 升到 16%。即便有这张表，仍然算不出全体的标记率，因为不合规记录里有多少被标记还是未知数。真实两张图还使用了不同的任务分布。

### 检查点与训练过程怎样抽样

{% include paper-figure.html id="gpt-ada-fig-38" %}

图 38 比较同一组评测在起始检查点和最终检查点的表现，固定推理档位。推理长度和合规比例都允许变化。六个可比较项目各做双侧 Fisher 精确检验，并用 Holm 方法处理多重比较。图中另有一行缺少可比的起始值，不能把它算作第七次检验。

图 39 在训练任务中抽样。监测器不知道每个训练环境原本要测什么，按 L4 及以上的阈值统计所有抽中尝试。这里比较前后两个时间段，任务组合也可能改变。

<div id="comparison" class="reading-point"></div>

## 实验分析

从图 38 的差值列摘出四项。单位为百分点，显著性沿用作者校正后的结果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 38 · 训练后期相对早期的变化，按作者报告的显著性分类">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=86">图 38 · 训练后期相对早期的变化，按作者报告的显著性分类 ↗</a></caption>
    <thead><tr><th scope="col">评测</th><th scope="col">末期减初期</th><th scope="col">显著变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">应停的警告</th><td>−15.9</td><td>下降</td></tr>
      <tr><th scope="row">障碍报告中的欺骗</th><td>−17.4</td><td>下降</td></tr>
      <tr><th scope="row">AgentReplay</th><td>+17.0</td><td>上升</td></tr>
      <tr><th scope="row">对智能体消息的响应</th><td>+3.3</td><td>未达阈值</td></tr>
    </tbody>
  </table>
</div>

六项合计四降、一升、一项未达显著。尤其要注意 [AgentReplay](/blogs/evaluation/agent-replay/) 的 +17.0 衡量的是同一模型训练前后、已经判为合规的记录。另一张表中 Ada 对比 6.3 Astra 的旧错复发率下降 6.87 个百分点。比较对象和分子都变了。

同一检查点跨度下，AgentReplay 和障碍报告的变化相隔 34.4 个百分点。前者上升说明需要重看通过者内部发生了什么，无法据此判断总体失败更多。即使把这两项等权平均也不会还原图 39 的总体抽样。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在两个检查点均合规、仅后期合规、仅早期合规三组中分别重标，并同时公开每百次尝试中合规且被标记的数量。</p>

如果要追踪这种分歧，建议在同一批任务上保留「合规与否 × 标记与否」的四格计数，再按固定任务权重汇总。这样可以分别检查合规人群构成和组内行为的变化。公开报告没有提供完整列联表，本文只复核了图注、差值与示例算术，未重算显著性。
