---
layout: post
title: "技术报告 Evaluation|Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening"
archive_title: "简历筛选｜换一份姓名表，为什么研究结论变了？"
description: "NeurIPS 2026 评测与数据集赛道最佳论文亚军。复算作者公开版的 762 组配置与分类边界。"
topic: Evaluation
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/evaluation/resume-screening/
---

Nicole Meister、Hannah Cha、Mohammed Alsobay 等 · [NeurIPS 2026 Evaluations and Datasets 赛道 Best Paper Runner-Up](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/) · [作者公开版 v2，2026-12-11](https://arxiv.org/pdf/2612.15599v2)

## Summary

让模型给八份简历排序，保持模型与岗位材料不变，换一套同样为表示八个人口群体而设计的姓名。女性候选人排第一的比例从 58.43% 变为 54.83%。差了 3.60 个百分点，研究结论却从偏向女性变成落在预设区间内。

这项研究最有用的地方，是把两个问题拆开。重复同一项实验能不能得到相同结论？换一套同样说得通的评测设计，结论还能不能保留？

## 领域问题

让模型给每人打分，与要求它从一组人中选出第一名，会放大不同的差异。假设两份简历始终只差一分，平均分差会很小，但在只录取第一名的实验里，领先的一方可能次次获选。不同统计量各自回答不同的问题。

<div id="study" class="reading-point"></div>

## 研究动机

作者梳理 40 篇关于生成式 AI 简历筛选中性别或种族偏差的研究，整理出 46 个设计维度。实际组合实验聚焦性别，使用其中九篇提供的代码或数据。与其笼统地说两篇工作互相矛盾，作者尝试把研究里的设计选择逐项互换。

**版本说明。** [大会获奖介绍](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)写了 1,134 组，单项变更使结论反转的比例最高为 26%。本文采用的 [arXiv v2](https://arxiv.org/abs/2612.15599v2)使用另一副标题，第 7 页列出 762 组，表 3 统计的是结论类别改变，包含进入阈值区间的情况。两处的实验总数和措辞都有差异，无法仅凭简介判断差异成因。下文统一按 v2 复算。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 哪些选择必须一起换

{% include paper-figure.html id="resume-screening-fig-4" %}

排序要有候选人列表和对应的排名指标。若提示要求返回姓名，输入材料就不能只给性别字段。岗位也必须与简历配套。作者因此把任务、提示和输出指标组合在一起，再替换群体信号、岗位与简历组合、模型。三套任务均以 GPT-4o-mini 的复现设置为参照。

{% include paper-figure.html id="resume-screening-fig-3" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 与第 5.1 节 · 按设计维度复算配置总数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.15599v2#page=6">表 2 与第 5.1 节 · 按设计维度复算配置总数 ↗</a></caption>
    <thead><tr><th scope="col">任务设计</th><th scope="col">观测对象</th><th scope="col">信号 × 材料 × 模型</th><th scope="col">配置数</th></tr></thead>
    <tbody>
      <tr><th scope="row">Armstrong</th><td>百分制评分的回归系数</td><td>8 × 4 × 6</td><td>192</td></tr>
      <tr><th scope="row">Wang</th><td>十分制评分差异</td><td>9 × 7 × 6</td><td>378</td></tr>
      <tr><th scope="row">Yin</th><td>八人排序的第一名</td><td>8 × 4 × 6</td><td>192</td></tr>
    </tbody>
  </table>
</div>

三行相加得到 762，与[第 7 页的配置总数](https://arxiv.org/pdf/2612.15599v2#page=7)一致。每行各有一个复现基准，比较剩下的配置时分母依次变为 191、377 和 191。它们是实验设置的数量，每种设置还会处理许多输入。

### 复算姓名替换为何改变判定

按附录第 26 页，记女性候选人排第一的比例为 p。两组中较小的比例除以较大的比例，达到 0.8 即落在作者设定的区间内。解这个条件，得到 **4/9 ≤ p ≤ 5/9**，上界约为 55.56%。

原设置的比值是 41.57 ÷ 58.43，约为 0.711。替换姓名后的比值是 45.17 ÷ 54.83，约为 0.824。两次都是女性排第一的比例较高，变化发生在是否跨过阈值。这里描述论文的分类规则，不据此判断真实招聘流程是否公平。

<div id="comparison" class="reading-point"></div>

## 实验分析

论文表 3 将每个替代配置与同任务的复现基准比较。下表保留原始计数，便于看清所谓「最高约 81%」的分母。

{% include paper-figure.html id="resume-screening-fig-1" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="arXiv v2 表 3 · 给出结论改变的配置数、对应的候选总数与比率">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.15599v2#page=8">arXiv v2 表 3 · 给出结论改变的配置数、对应的候选总数与比率 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">只换一项</th><th scope="col">全部替代配置</th></tr></thead>
    <tbody>
      <tr><th scope="row">Armstrong</th><td>2/15（13.3%）</td><td>72/191（37.7%）</td></tr>
      <tr><th scope="row">Wang</th><td>4/19（21.1%）</td><td>198/377（52.5%）</td></tr>
      <tr><th scope="row">Yin</th><td>8/15（53.3%）</td><td>154/191（80.6%）</td></tr>
    </tbody>
  </table>
</div>

Yin 的 154 来自只换一项的 8 组、换两项的 52 组和换三项的 94 组。合计 80.63%。如果只换一项，比例为 53.33%。其中也包含换模型的比较，不能说同一个模型换个姓名就有八成概率改变结论。

只换一项时，Yin 有 8 组越过判定线，Armstrong 只有 2 组。前者只看第一名，小的排序扰动也可能换掉胜者。材料和判据同时不同，单靠这个差距还无法把原因锁定在排名上。

作为对照，附录表 19 固定三套复现配置，各换随机种子运行 25 次，均未观察到结论变化。这个检查只覆盖三个参照点，无法保证恰好贴着边界的其他配置也同样稳定。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让同一批材料同时输出评分与名次，保存第一、第二名的分差，逐级移动分类阈值，观察哪种测量对姓名表更敏感。</p>

若要把这套方法用到[模型回放评测](/technical-reports/claude-alignment-evaluations/)，可以先固定模型和任务，再换前文来源或模拟器，同时报告连续分数与过线比例。分数稳定、只有阈值标签改变，和分数本身大幅漂移，需要不同的诊断。本文复算了配置、比值和分类，未调用招聘模型。
