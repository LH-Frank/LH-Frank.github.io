---
layout: post
title: "技术报告 Alignment|Kimi K2.5: Visual Agentic Intelligence"
archive_title: "Toggle｜模型刚学会难题时，先别催它写短"
description: "复算 K2 Thinking 的六项长度与成绩变化，分析固定预算、组内正确率和阶段切换如何共同决定奖励。"
topic: Alignment
lang: zh-CN
date: 2026-12-21 00:00:00 +0800
permalink: /blogs/alignment/toggle/
---

Kimi Team · [Kimi K2.5 报告 v2，第 4.4.2 节、图 5 与表 5](https://arxiv.org/pdf/2602.02276) · [技术报告解读](/technical-reports/kimi-k2-5/)

## Summary

一道数学题刚开始每八次只能答对一次，唯一正确的那次写得很长。此时若把超长答案的奖励直接清零，整组就没有正确示范可供区分。Kimi 的 Toggle 允许困难题暂时保留这个信号，等模型能稳定做对，再有选择地鼓励短答案。

## 领域问题

无论题目难度一律缩短输出，容易把冗余检查和必要推理一起删掉。即使按题设置不同长度上限，始终用同一个预算训练，也可能让模型在推理时拿到更多时间却不会利用。作者称这个现象为长度过拟合。

<div id="study" class="reading-point"></div>

## 研究动机

第 9 页把两个决定分开。第一，什么长度对这道题算长？第二，这个训练阶段是否需要惩罚超长？前者由训练开始时的正确回答估计，后者既看迭代阶段，也看当前模型对这道题的掌握程度。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 先定预算，训练中再切换奖励

训练开始时，对同一问题采样多次，取正确回答长度分布的某个分位数作为预算，此后保持固定。每隔 m 次迭代切换阶段。受限阶段先看同题回答的平均原始奖励。若低于阈值，所有回答保留原奖励。否则只有不超预算的回答保留原奖励。常规阶段恢复原始奖励，仍遵守系统的最大生成长度。

{% include paper-figure.html id="kimi-k2-5-eq-2" %}

用一道预算为 500 词元的题演算。假设初始正确样本长度为 300、500、900，取中位数。当前组有 4 条回答，阈值取 0.6，关注其中一条长 800 词元的正确回答。这里的分位数、阈值与样本数均为演算设定。

| 当前答对数 | 阶段 | 800 词元回答所得奖励 |
| --- | --- | ---: |
| 1 / 4 | 受限 | 1 |
| 3 / 4 | 受限 | 0 |
| 3 / 4 | 常规 | 1 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

如果第二行另两条正确回答都在预算内，调整后奖励是 1、1、0、0。用式 1 的组均值作基线，长答案的中心化奖励是 −0.5。虽然它原本答对了，这一轮更新会偏向短答案。若所有正确回答都超长，整组奖励会变成零，组内相对奖励无法再提供方向。切回常规阶段给了模型再次学习长解的机会。

式 2 附近有两个实现细节值得核对。公式用「平均奖励小于阈值」豁免，文字说「超过阈值」才施加限制，恰好相等时结果可能不同。若初始采样没有正确答案，分位数也无从计算。报告没有给出这个空集合的处理规则。

<div id="comparison" class="reading-point"></div>

## 实验分析

图 5 的模型是 **K2 Thinking**。左右两幅雷达图每根轴的范围都不同。按图中箭头标注读取前后差值，不能拿多边形面积相除。

{% include paper-figure.html id="kimi-k2-5-fig-5" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 5 · K2 Thinking 开启 Toggle 前后的成绩与平均输出长度变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v2#page=10">图 5 · K2 Thinking 开启 Toggle 前后的成绩与平均输出长度变化 ↗</a></caption>
    <thead><tr><th scope="col">基准</th><th scope="col">成绩变化，百分点</th><th scope="col">平均输出少写的词元</th></tr></thead>
    <tbody>
      <tr><th scope="row">AIME 2025</th><td>+1.1</td><td>6,179</td></tr>
      <tr><th scope="row">HMMT 2025 年 2 月</th><td>+0.6</td><td>7,967</td></tr>
      <tr><th scope="row">HMMT 2025 年 11 月</th><td>+0.8</td><td>8,127</td></tr>
      <tr><th scope="row">GPQA Diamond</th><td>−1.0</td><td>4,912</td></tr>
      <tr><th scope="row">MMLU-Pro</th><td>−2.0</td><td>817</td></tr>
      <tr><th scope="row">LiveCodeBench v6</th><td>+2.2</td><td>745</td></tr>
    </tbody>
  </table>
</div>

六个任务等权平均，少写约 **4,791** 个词元，成绩变化约 **+0.28** 个百分点，与图中的 Overall 相符。图下注的五升二降把汇总轴也数进去了。只看六个独立任务，是四升两降。作者另述输出平均减少约 25% 至 30%，仅有绝对差值无法独立复原这个百分比。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="由图 5 六项等权复算，分数变化相对 K2 Thinking 对照，单位为百分点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v2#page=10">由图 5 六项等权复算，分数变化相对 K2 Thinking 对照，单位为百分点 ↗</a></caption>
    <thead><tr><th scope="col">任务分组</th><th scope="col">数量</th><th scope="col">平均分差</th><th scope="col">平均少写词元</th></tr></thead>
    <tbody>
      <tr><th scope="row">成绩上升</th><td>4</td><td>+1.175</td><td>5754.5</td></tr>
      <tr><th scope="row">成绩下降</th><td>2</td><td>−1.500</td><td>2864.5</td></tr>
    </tbody>
  </table>
</div>

按得分增减事后分组，两个回退任务平均少写 2,864.5 个词元，四个上升任务的均值却是 5,754.5。任务原始长度没有归一化，分组本身又用到了成绩，无法据此断言少写越多就越准确。

图里最值得对照的是 MMLU-Pro 和 LiveCodeBench。两者都只省下约八百个词元，成绩变化却一负一正。若线上任务以知识问答为主，用六项平均决定默认预算就会掩盖这个代价。表 5 跨代比较 K2.5 与 K2 Thinking，同时改变了模型和训练，不能把跨代差距都记到 Toggle 名下。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同最终平均长度下比较固定限长、仅门槛、仅轮换和完整方法，单列初始正确率最低四分位题目的解题率。</p>

本文复算了图中六项均值和奖励示例。若继续做消融，我会固定每题初始预算，分别去掉阶段切换和正确率门槛，再按初始难度分组，测短预算成绩和扩大上限后的收益。该训练对照未执行。
