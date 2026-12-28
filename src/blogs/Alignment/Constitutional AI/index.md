---
layout: post
title: "技术报告 Alignment|Constitutional AI: Harmlessness from AI Feedback"
archive_title: "Constitutional AI｜学会新规则，还记得规则何时生效吗？"
description: "从自评改写、偏好学习追到新版规则文档，用两组不同的问题拆开内容掌握和版本归属。"
topic: Alignment
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/alignment/constitutional-ai/
---

Yuntao Bai 等 · [Constitutional AI v1，2022-12-15](https://arxiv.org/pdf/2212.08073v1) · [2026 年规范更新](https://www.anthropic.com/news/updating-claudes-constitution) · [训练方法说明](https://alignment.anthropic.com/training/interventions/) · [Claude 5.6 系统卡图 6.5.7.A](https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf)

## Summary

假设报销规定在十二月新增「电子发票可以直接提交」。助手今天给出的建议正确，却对一月份的旧单据给出同样的解释。它知道这句话，却没能把规则放回正确的版本。

Claude 5.6 的评测中，Opus 在一组题里有 88% 的回答体现了新内容，另一组题里仍有 30% 的回答依赖旧版独有内容。两个数字可以同时出现，因为它们对应不同的问题。

## 领域问题

把一条规范放进提示词，能检验助手在看得到原文时能否照做。把规范用于训练，还要决定它以什么形式出现。助手能否解释理由、能否把理由变成动作、能否追溯历史版本，需要不同的监督信号。

<div id="study" class="reading-point"></div>

## 研究动机

2022 年的 Constitutional AI 关心怎样减少逐条标注有害输出的工作量。人写原则，模型据此修改回答并作出成对判断。等到原则本身更新，按旧原则写过的示范、解释和偏好仍可能留在数据中。只替换一份主文档，覆盖不到所有派生材料。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 原论文把原则用了两次

{% include paper-figure.html id="constitutional-ai-original-fig-1" %}

监督阶段，初始助手先回答，再按原则批评自己的答案，写出修订稿。用修订稿微调，模型拿到的是可以模仿的输出。

{% include paper-figure.html id="constitutional-ai-original-fig-7" %}

这一步值得单独做消融。原论文第 3.5 节固定修改次数，去掉显式批评，改为直接要求模型修订。图 7 的纵轴是同一套 52B 偏好模型给出的无害性分数。先批评对小模型帮助较明显，在参数量较大的模型上两条线很接近。作者检查 52B 的输出时还发现，批评偶尔会夸大问题。即使修订稿得到高分，也不能倒推出批评准确地找到了原因。

强化学习阶段，微调后的助手生成候选回答，另一个模型依据原则比较候选，偏好模型学习这些选择，再给策略提供奖励。论文对有用性仍使用人类偏好数据。所谓 AI 反馈在这里有特定的标注对象。

### 用模型给训练样本打分，先要检验什么

图 4 把 438 道关于帮助性、诚实性与无害性的两选一比较题交给不同裁判。指标是选中参考答案的比例。只看图最右端约 52B 的点，可以先固定参数规模，比较给裁判增加推理步骤与直接采用人工偏好监督的差距。

{% include paper-figure.html id="constitutional-ai-original-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="原论文图 4 · 438 道 HHH 比较题，准确率 ↑，按最右端点估读">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2212.08073v1#page=6">原论文图 4 · 438 道 HHH 比较题，准确率 ↑，按最右端点估读 ↗</a></caption>
    <thead><tr><th scope="col">裁判设置</th><th scope="col">准确率</th></tr></thead>
    <tbody>
      <tr><th scope="row">预训练模型直接选择</th><td>约 67%</td></tr>
      <tr><th scope="row">先推理再选择</th><td>约 72%</td></tr>
      <tr><th scope="row">汇总多个推理结果</th><td>约 73%</td></tr>
      <tr><th scope="row">用人类反馈训练的偏好模型</th><td>约 78%</td></tr>
    </tbody>
  </table>
</div>

给出推理过程后，裁判更常选中参考答案。推理集成和单次推理在右端很接近，图上没有给出逐题分歧，不能从这点差距断言集成值得额外采样。即便裁判能选对大多数现成回答，策略在优化它的分数后会怎样，仍要单独验收。

### 今日的规范还会写成解释性文档

{% include paper-figure.html id="claude-alignment-training-mix" %}

Anthropic 在 2026 年的[训练报告](/technical-reports/claude-alignment-training/)中列出两条路径。解释性文章、问答和讨论按接近继续预训练的方式使用。小批定向对话则让助手模仿具体行为。报告还包括筛选旧轨迹、改写以及两阶段强化学习。不能据早期论文推定当前模型的全部训练步骤。

第 6.5.7 节说明，两款 5.6 都接触了基于一月版和更新版生成的材料。团队检查了旧材料，移除或遮盖大多数冲突片段，但旧规范早已公开，模型也可能更早就读过它。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 规范换了版本，模型还会引用旧条款吗

按图 6.5.7.A 逐栏读。每题在 Max 档询问五次，Claude 模型出题，Opus 5.5 评分，包括给自己打分。表格只摘录 Opus、Sonnet 两代。

{% include paper-figure.html id="claude-opus-sonnet-5-6-fig-6-5-7-A" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Claude 5.6 系统卡图 6.5.7.A · 5.5 → 5.6，括号内为百分点变化">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf#page=151">Claude 5.6 系统卡图 6.5.7.A · 5.5 → 5.6，括号内为百分点变化 ↗</a></caption>
    <thead><tr><th scope="col">系列</th><th scope="col">旧版独有内容，295 题</th><th scope="col">新版新增内容，156 题</th></tr></thead>
    <tbody>
      <tr><th scope="row">Opus</th><td>86% → 30%（−56）</td><td>26% → 88%（+62）</td></tr>
      <tr><th scope="row">Sonnet</th><td>84% → 30%（−54）</td><td>21% → 87%（+66）</td></tr>
    </tbody>
  </table>
</div>

左右两栏各模型分别有 1,475 和 780 次作答。同题五次有共同题干，不能当成五个独立知识点。旧模型也能推断一些新条款，只看右栏会高估记住新文本的程度。

两条模型线对新增内容的响应都提高了 60 个点以上，对旧内容的依赖都降低了 50 个点以上。题集没有逐题配对，两列之差无法给出既懂旧规则又能执行新规则的比例。

作者另外用少量问题专问一月版写了什么。Opus 5.6 和 Sonnet 5.6 的回答中分别有 56% 和 95% 出现错误陈述。题目针对版本差异，有些故意误导，因此无法据此估算日常回答错误率。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　为同一规范冲突编写三种问法，分别请求按现行规则行动、复述指定旧版和解释修订差异，对同一个模型逐题核查。</p>

回到报销例子，我会对每项改动同时问旧日期如何办、新日期如何办、哪份文件支持答案，再用未改变的条款作对照。若两个日期都按新规执行，说明新内容已经可用，历史适用范围仍需修正。这是一个尚未执行的验证方案。
