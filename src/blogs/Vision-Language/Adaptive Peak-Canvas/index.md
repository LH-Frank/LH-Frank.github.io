---
layout: post
title: "技术报告 Vision-Language|LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence"
description: "按编码开销重算七张画布的去向，再用三帧小例子区分空间覆盖、事件覆盖和时序信息。"
archive_title: "APC｜为什么同一片树叶会占掉十三个位置？"
topic: Vision-Language
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/vision-language/adaptive-peak-canvas/
---

Yin Xie 等，Glint Lab、MVP Lab · [arXiv:2612.38897v1](https://arxiv.org/abs/2612.38897v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.38897v1)

## Summary

[OV2.5](/technical-reports/llava-onevision-2-5/) 的 Adaptive Peak-Canvas（APC）改了两次排序。先决定哪一段视频值得多给几个时间窗，再让每个空间位置只在自己的时间窗里选一帧。第二步牺牲了同一位置的运动过程，换来小区域进入视觉编码器的机会。

## 领域问题

设三帧画面里只有树叶、手和墙三个区域。下表是我构造的归一化分数。数值大表示视频编码花在这块上的比特较多。问的是手何时抬起。

| 帧 | 树叶 | 手 | 墙 |
| --- | ---: | ---: | ---: |
| 甲 | 0.94 | 0.08 | 0.04 |
| 乙 | 0.99 | 0.74 | 0.02 |
| 丙 | 0.91 | 0.10 | 0.03 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

只有三个名额。对九个数全局排序，前三名都在树叶这一列。逐列取最大值会保留乙帧的树叶和手、甲帧的墙。即使墙从来没有动过，它也得到一个名额。若问题改成“树叶往返摆了几次”，旧选择反倒留下了更多可用的时序线索。

<div id="study" class="reading-point"></div>

## 研究动机

视频码流已经为运动向量和预测残差付过编码开销。这个信号取得方便，却不知道观众在问什么。第 2.1 节先把开销汇总到 16 × 16 像素的小块，取 log(1+x)，按帧内第 99 百分位归一化并截断。相邻 3 × 3 小块取最大值，得到一个 48 × 48 区域的分数。再按窗口内第 1 和第 99 百分位拉开局部差异。

归一化能缓和个别尖峰，却无法知道题目关心的是手还是树叶。码流中的高开销区域常是反复摆动的背景。全局选最高分会重复花费预算，逐位置取峰能扩大空间覆盖，但同一地点的多次动作可能只剩一次。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="llava-onevision-2-5-fig-2" %}

离线时先留整帧，再分配拼图。图 2 有三段视频、七张画布。每段首帧各用一张，剩四张。三段活动量分别为 1、5、2。按式 1，在下限为零的设置中，每次比较“活动量 ÷（已分配张数 + 1）”。

| 次序 | 第一段 | 第二段 | 第三段 | 得到画布 |
| --- | ---: | ---: | ---: | --- |
| 1 | 1 | 5 | 2 | 二 |
| 2 | 1 | 2.5 | 2 | 二 |
| 3 | 1 | 1.67 | 2 | 三 |
| 4 | 1 | 1.67 | 1 | 二 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

### 单个窗口如何取峰

所以三段各有 0、3、1 张额外画布。第二段除首帧外的候选帧按顺序均分成三个窗口，分别做上面的逐列选择。论文把每段额外画布上限设为七张。在线时不能预先比较整段视频的活动量，每秒固定给一张首帧和一张拼图。

当名额 K 等于网格数 Q 时，每个位置恰好出现一次。第 6 页另写了 K 小于 Q 的分支，以 0.85 为折扣累积各位置的分数，选种子、扩展相邻位置、再补齐名额。此时不能保证每个位置出现。

### 拼成一张图以后，时间去了哪里？

不同帧选出的块按原帧号、行、列排序，拼成一张图。视觉编码器以原帧和原小块坐标做三维旋转位置编码。语言模型收到合并后的块坐标，帧号按出现顺序压紧。原帧号 0、30、60 可变成 0、1、2，真实秒数还要靠时间文本传递。

<div id="comparison" class="reading-point"></div>

## 实验分析

第 5.2 节从 QVHighlights 挑出 239 道短事件问题，限定两种策略的完整首帧都错过了标注区间。这样，能否保留手势就更依赖拼图。Readiness 允许高分位置重复入选，APC 改变了位置之间的竞争方式。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="§5.2 短事件子集，平均事件网格覆盖率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38897v1#page=13">§5.2 短事件子集，平均事件网格覆盖率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">选块方式</th><th scope="col">覆盖率</th></tr></thead>
    <tbody>
      <tr><th scope="row">Readiness</th><td>38.3%</td></tr>
      <tr><th scope="row">APC</th><td>54.9%</td></tr>
    </tbody>
  </table>
</div>

平均覆盖率多了 16.6 个百分点。逐题检查有 182 题提高，占 76.2%，余下 57 题没有严格提高。这个指标统计事件时段的网格保留情况，没有要求模型答对问题或复原动作方向。

{% include paper-figure.html id="llava-onevision-2-5-fig-7" %}

拼图可以覆盖整张网格，为什么结果只有 54.9%？逐列取峰只保证在窗口里找过这个位置。某一列最高分若落在手抬起来之前，它在拼图里有位置，却没留下事件发生时的那一块。图 7 的树叶回放把同一格的 13 次选择减到一次，说明了空间重复的来源。239 个问题的平均值仍提醒我们，完整的空间网格不能还原完整动作。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把短事件分成只需看见一次和必须区分先后两组，固定总块数，对照逐格单峰、保留两个相隔的峰和缩短窗口。单列同一格内重复动作的召回率。</p>

本文只复算分配和选择。静态图像上的相似问题见 [Molmo 的计数对照](/blogs/vision-language/molmo-and-pixmo/)。
