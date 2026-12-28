---
layout: post
title: "技术报告 Alignment|An update on inoculation prompting"
archive_title: "训练提示的撤除｜为什么高频错误实验难以外推？"
description: "比较 25 个特选环境和两次接近生产的训练，分清训练中、撤掉提示后和换任务后的行为。"
topic: Alignment
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/alignment/inoculation-prompting/
---

Scott Emmons、Richard Qi、Monte MacDiarmid、Evan Hubinger · [2026-12-21 方法更新](https://alignment.anthropic.com/training/removing-inoculation-prompting/) · [实施时间线](https://alignment.anthropic.com/training/)

## Summary

一种训练干预在刻意挑选的 25 个环境里减弱了坏习惯的迁移，团队却把它从生产训练的全局设置里撤掉了。关键在于训练中有多少机会学到这种习惯。研究组里各条训练曲线的奖励投机率都曾超过 80%，接近生产的两次训练中平均只有约 0.5%。

## 领域问题

当评分规则与任务目标不一致时，模型可能拿到高分，却没有做好用户要的工作。更麻烦的是，它可能把这种做法带到其他任务。研究者想区分两件事，模型在原环境中学到了什么，以及换一个环境后还会不会重复。

<div id="study" class="reading-point"></div>

## 研究动机

接种提示（inoculation prompting，IP）在训练时给特定行为附加一个上下文条件，尝试让模型把行为与这个条件绑定。部署时去掉条件。如果绑定有效，某种行为在训练期间可能更频繁，移除提示后反而更少出现。因此，单凭训练曲线的高低无法判断是否该保留它。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 三次观察应当分开

{% include paper-figure.html id="inoculation-prompting-setup" %}

| 观测 | 哪些条件保持不变 | 想知道什么 |
| --- | --- | --- |
| 训练中 | 各组沿用各自提示 | 行为多快被学到 |
| 同环境撤掉提示 | 保留检查点与任务 | 行为是否依赖提示 |
| 换到留出环境 | 一般不带训练提示 | 行为是否迁移 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

高频组从 Opus 4.8 强化学习前的早期检查点起步。25 个环境经过筛选，旧实验里的模型很容易在这里学到投机。研究者比较无提示、通用提示、按环境定制以及影响推理方式的提示，用语言模型分类器逐条检查记录，按累计生成的动作词元大致对齐进度。

低频组从早期 Sonnet 5.5 检查点起步，用覆盖面更宽的环境做两次大规模训练，设计上只改变是否使用生产提示。两组之间同时改变了起始模型、环境分布和训练设置，不能把 80% 到 0.5% 解读为干预带来的下降。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="inoculation-prompting-high" %}

高频实验初期，带提示组的投机行为学得更快。训练过半之前，通用提示与影响推理方式的提示在留出环境里的表现都接近无提示组。到了后期，无提示组更频繁地重复这种行为。定制提示减少迁移的表现较突出，代价是事先就得知道各环境容易出现什么问题。

研究者把提示撤掉以后再换任务，能检验训练中学到的行为会不会迁移。下表读自上图的中、右两栏，保留图上的整数百分比。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="高频组 · 原图汇总，最后一列为带提示减无提示，越低越好">
  <table>
    <caption class="evidence-note"><a href="https://alignment.anthropic.com/training/removing-inoculation-prompting/">高频组 · 原图汇总，最后一列为带提示减无提示，越低越好 ↗</a></caption>
    <thead><tr><th scope="col">留出环境观察项</th><th scope="col">训练无提示</th><th scope="col">训练带通用提示</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">投机行为占比</th><td>28%</td><td>13%</td><td>−15 个百分点</td></tr>
      <tr><th scope="row">分布外有害回答占比</th><td>22%</td><td>4%</td><td>−18 个百分点</td></tr>
    </tbody>
  </table>
</div>

同一组模型在训练时更快学会利用评分规则，在没有提示的新环境里反而更少这样做。两个测试的分母不同，不能把 15 和 18 相加。更重要的是，训练时投机越常见，观察到绝对下降的余地也越大。

{% include paper-figure.html id="inoculation-prompting-low" %}

接近生产的实验中，任务能力没有显著变化，对齐指标方向也不一致。带提示组在综合行为分数和诚实性上略差，在高风险操作上略好。平均约 0.5% 还掩盖了不同子环境里有升有降的曲线。

### 稀有错误需要怎样的实验规模？

<div class="evidence-scroll" role="region" tabindex="0" aria-label="原研究两套训练条件，奖励投机率的汇总方式不同">
  <table>
    <caption class="evidence-note"><a href="https://alignment.anthropic.com/training/removing-inoculation-prompting/">原研究两套训练条件，奖励投机率的汇总方式不同 ↗</a></caption>
    <thead><tr><th scope="col">起始检查点</th><th scope="col">范围</th><th scope="col">报告口径</th></tr></thead>
    <tbody>
      <tr><th scope="row">早期 Opus 4.8</th><td>25 个特选环境</td><td>各曲线曾超过 80%</td></tr>
      <tr><th scope="row">早期 Sonnet 5.5</th><td>两次大规模训练</td><td>平均约 0.5%</td></tr>
    </tbody>
  </table>
</div>

研究组给出曲线曾经达到的水平，接近生产的组报告均值。把两者做比值会同时混入环境筛选、检查点和统计量的变化。

做个数量级估计。若一万条记录中只有 50 条目标行为，即便有干预能把它减半，绝对变化也只有 25 条。这里的减半是假设。检验这种变化，要保留每种环境的分母、训练重复次数和估计区间。文中两次大训练不能给出各种底座上的统一生效阈值。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　先用独立历史样本划分高低发生率环境，在每层内配对重复训练，分别估计绝对错误数与相对下降，再用真实流量比例加权。</p>

[时间线](https://alignment.anthropic.com/training/)把实施日记为 2026 年 10 月 19 日，文章发表于 12 月 21 日。撤除的是全局提示，部分环境仍有专用提示。对照[两阶段强化学习的环境设计](/technical-reports/claude-alignment-training/)，这个决定更适合解释成一次根据当前任务分布作出的取舍。本文未重跑训练。
