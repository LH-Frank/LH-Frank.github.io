---
layout: post
title: "技术报告 Agents|QwenPaw-Data 2.0: An Agentic Data System for Reliable and Adaptive Enterprise Analytics"
description: "把一次纠错拆成业务规则、通用检查与临时要求，再看 DataSpace 的提升如何验证。"
archive_title: "经验复用｜上周纠正过的口径，这周还该沿用吗？"
topic: Agents
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/agents/experience-reuse/
---

QwenPaw-Data Team · 阿里巴巴与香港科技大学（广州） · [arXiv v2](https://arxiv.org/abs/2612.20375v2) · [报告原文](https://arxiv.org/pdf/2612.20375v2)

## Summary

“这次只看线上渠道。”如果助手记得这句话，下周问全渠道销售时，反而可能漏掉门店。值得复用的经验是汇总前检查渠道范围。线上限定只在本次任务有效。QwenPaw-Data 第 5 节为这两类信息设计了不同去处。

## 领域问题

同样一句“数字错了”，可能来自三处。查询把一张订单连接到多条物流记录，金额翻倍了。业务方改变了已退款订单的定义。或者评审器只检查报告有没有图，从来没核过图底下的数字。把这三种修正都追加进通用提示，无法说明下一次该在什么时候用它们。

<div id="study" class="reading-point"></div>

## 研究动机

论文把跨任务改进分成修复既有行为、更新可复用资料、改善分析系统本身。区分三者会改变验收办法。修好一条查询，可以对照明细重算。改动通用评审器却会影响许多任务，必须另外检查它会不会放过旧错误。只用促成这次改动的那一份报告测试，很容易高估转移能力。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="qwenpaw-data-2-fig-3" caption="关注图的下半部。执行结束后的经验提取、候选更新和复核要与上方当前会话内的数据处理区分开。" %}

设一张 80 元订单拆成两个包裹。按包裹连接后直接加总，得到 160 元。把金额按订单去重还原为 80 元，是这次任务的修复。若把规则简写成“相同金额只算一次”，再来一张 80 元订单，答案又会从应有的 160 元变回 80 元。

| 从失败中提取的内容 | 放在哪里 | 用什么反例检查 |
| --- | --- | --- |
| 按订单键核对连接前后总额 | 通用分析步骤 | 两笔订单同价 |
| 哪个字段代表有效订单 | 有范围的业务定义 | 换一套订单系统 |
| 仅本周、仅线上 | 当前任务记录 | 明确要求全渠道 |
| 评审器需校验连接粒度 | 待评估的共享改动 | 正确的一对多明细 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

最后一行的反例很重要。按包裹统计配送次数时，一对多连接完全合理。论文第 5.2 至 5.4 节要求把候选改动与正式采用分开，记录来源、适用任务、验证结果和版本。对 Self-Judge 的改动还要找独立评判，不能让新版自己决定是否合格。

<div id="comparison" class="reading-point"></div>

## 实验分析

[技术报告](/technical-reports/qwenpaw-data-2/)中的 DataSpace 要在多种文件和数据源之间找到证据，交付包含所需行的结果表。图 14 中 Qwen4-Max 的准确率从 92.44% 提高到 93.90%。

{% include paper-figure.html id="qwenpaw-data-2-fig-14" %}

如果用户关心的是修复了多少原来的错误，可以把两组结果都换成错误率，再用原错误率作分母。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2、图 13–14，错误率按 100% 减准确率复算，行内固定底座">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.20375v2#page=33">表 2、图 13–14，错误率按 100% 减准确率复算，行内固定底座 ↗</a></caption>
    <thead><tr><th scope="col">评测与底座</th><th scope="col">无经验 ↓</th><th scope="col">加入经验 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">DataSpace，Qwen4-Max</th><td>7.56%</td><td>6.10%</td></tr>
      <tr><th scope="row">DAComp-DA 英文，Qwen3.7-Max</th><td>37.62%</td><td>36.84%</td></tr>
    </tbody>
  </table>
</div>

DataSpace 要求跨文件找到证据并交付正确结果。固定 Qwen4-Max 后，错误率从 7.56% 降到 6.10%，相对减少约 19.3%。若换到 DAComp-DA，按同样公式只少约 2.1%。两个任务底座不同，这一差别提示要核对迁移条件。 即便净错误率下降，也可能有原本正确的任务被改错，只有逐题配对才能分清修复和新增失败。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　为每条经验配一个适用任务和一个边界反例，统计修复、误改与未触发三类结果，并按原始报告来源切分训练和验证。</p>

我会按原始报告来源划分提取经验用的开发集和独立评估集，避免同一报告的不同追问跨组。固定模型、工具和执行预算，比较不复用、复用完整旧轨迹、仅复用带范围的步骤。分别记录旧错减少多少、原本正确的任务被误改多少。这个实验尚未运行，论文第 6.6 节也将按来源隔离的迁移验证列为待做事项。
