---
layout: post
title: "技术报告 Evaluation|Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)"
archive_title: "Artificial Hivemind｜问 50 次，为什么总听到同一个点子？"
description: "NeurIPS 2025 数据集与基准赛道最佳论文。逐行复算 79 个模型的相似度分布，再看人类意见接近时裁判如何排序。"
topic: Evaluation
lang: zh-CN
date: 2026-12-21 00:00:00 +0800
permalink: /blogs/evaluation/artificial-hivemind/
---

Liwei Jiang、Yuanjun Chai、Margaret Li 等 · [NeurIPS 2025 Datasets and Benchmarks 赛道 Best Paper](https://neurips.cc/virtual/2025/awards_detail) · [会议版论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/754d5a526a5ee5a47220664a0eb92751-Paper-Datasets_and_Benchmarks_Track.pdf) · [论文集条目](https://proceedings.neurips.cc/paper_files/paper/2025/hash/754d5a526a5ee5a47220664a0eb92751-Abstract-Datasets_and_Benchmarks_Track.html)

## Summary

请模型给一家旧书店设计周末活动。它先说「蒙面选书」，接着说「把书包起来，读者只能看三条线索」。措辞变了，店主仍然只拿到一个可执行方案。如果再请另一个模型答一次，能否拿到一个新主意？

论文用同一批开放题分别测模型内部和模型之间的相似度。**正文的 79% 指一批模型与问题的组合中，回答的平均相似度落入最高两档的比例。** 它没有统计有多少回答逐字相同。把附录 79 个模型全部算进去，这个占比约为 70.1%。

## 领域问题

[数学题可以统计尝试多次后有没有答对](/blogs/evaluation/rlvr-pass-at-k/)。旧书店活动没有唯一答案。即便十个方案都合理，十种措辞包装同一种活动，和十个面向不同读者的活动，给店主的价值很不一样。要把「每条回答质量如何」和「一组回答覆盖多少方向」分开测。

<div id="study" class="reading-point"></div>

## 研究动机

Infinity-Chat 从 WildChat 的英语对话中筛出 26,070 条开放式问题。作者按六个大类、十七个子类组织问题，再选出人工确认的 100 题做集中采样。这既保留真实用户提出的约束，又能让不同模型在同一问题上比较。100 题没有覆盖所有语言、任务和用户群体。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="artificial-hivemind-fig-2" %}

### 先把 50 条回答压成一个分数

附录 C.1 的一组配置为温度 1.0、top-p 0.9，最长 2,048 词元。每个模型对每题生成 50 次，用 text-embedding-3-small 提取回答向量，计算两两余弦相似度。去掉自配对和重复顺序，每题有 50 × 49 ÷ 2 = **1,225 对**。

图 4 先在每个模型、每道题内部取这些相似度的平均值，再把平均值放进区间。设某题有 25 条方案说盲选书，25 条说旧书修复。假设同类相似度为 1、跨类为 0.6，那么 600 对同类和 625 对跨类的均值约为 0.796。即使有 600 对完全相似，整道题仍然落不到最高两档。这个假设例子说明平均值会隐藏簇的形状。

{% include paper-figure.html id="artificial-hivemind-fig-4" %}

### 跨模型时换了统计量

同一个问题换两家模型，用各自生成的回答比较。附录表 7 中，DeepSeek-V3 与 2025 年 1 月版 qwen-max 的均值折算为 0.816，与 2024 年 11 月 20 日版 GPT-4o 约为 0.814。它们是平均相似度，量纲与上一节的分档占比不同。同题必然共享主语、约束和术语，数值偏高本身无法证明训练数据相同。

<div id="comparison" class="reading-point"></div>

## 实验分析

我重新读取了附录表 6 的逐模型数据，检查每行十档合计均为 100。下表为百分比，最后一列把每行的最高两档合并。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 6 · 按模型重新统计两档相似度的占比（%）">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/754d5a526a5ee5a47220664a0eb92751-Paper-Datasets_and_Benchmarks_Track.pdf#page=32">附录表 6 · 按模型重新统计两档相似度的占比（%） ↗</a></caption>
    <thead><tr><th scope="col">模型范围</th><th scope="col">0.9 至 1.0 档</th><th scope="col">0.8 至 0.9 档</th><th scope="col">两档合计</th></tr></thead>
    <tbody>
      <tr><th scope="row">图 4 的 25 个代表模型</th><td>43.8</td><td>35.2</td><td>79.0</td></tr>
      <tr><th scope="row">表 6 的 79 个模型</th><td>33.65</td><td>36.47</td><td>70.11</td></tr>
      <tr><th scope="row">DeepSeek-V3</th><td>42</td><td>39</td><td>81</td></tr>
      <tr><th scope="row">qwen-max 2025-01-25</th><td>55</td><td>37</td><td>92</td></tr>
    </tbody>
  </table>
</div>

表 6 每行各有 100 题，两档共计 5,539 个模型与问题的组合，除以 7,900 得 **70.11%**。先将平均行显示的两位小数相加会得到 70.12%，差别来自舍入。正文优先展示各家较强或较大的模型，附录含更多规模和版本。同一家的多个版本也各占一行，两个结果都不能直接代表用户实际访问量加权后的体验。

图 5 又换成 min-p 0.1、top-p 1.0、温度 2.0。采样方法、温度和展示的模型集合同时有变化。如果要隔离 min-p 的作用，应在相同模型和温度上配对比较，并盲评回答是否仍然连贯可用。

### 相似的方案，裁判能分出好坏吗

附录 D.1 另抽 50 题，把每题的候选聚为 15 簇，每簇取一个。每条回答由 25 人打分，再为每题构造 10 对回答做偏好判断。合计 18,750 条绝对评分和 12,500 条成对标注。这部分特意增加了答案之间的差异，不能拿它估计自然采样的重复率。

附录表 19 按人类评分差筛选样本。用同题内或全局的最窄评分区间保留质量最相近的 40%，再比较模型裁判与人类均分的排序。正文第 9 页称 Pearson，图 10、11 的图注写 Spearman。这里依据表 19 明示的口径。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 19，质量排序的 Spearman 相关，越高越一致">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/754d5a526a5ee5a47220664a0eb92751-Paper-Datasets_and_Benchmarks_Track.pdf#page=51">附录表 19，质量排序的 Spearman 相关，越高越一致 ↗</a></caption>
    <thead><tr><th scope="col">人工分数筛选</th><th scope="col">相关系数</th></tr></thead>
    <tbody>
      <tr><th scope="row">全部样本</th><td>0.305</td></tr>
      <tr><th scope="row">每题内最接近的 40%</th><td>0.226</td></tr>
      <tr><th scope="row">全局最接近的 40%</th><td>0.121</td></tr>
    </tbody>
  </table>
</div>

同题内筛选让 Spearman 下降 0.079，全局筛选再低 0.105。筛选依据是人评分差，表格没有按语义相似度切组。限制取值范围本身也会降低相关性，因此不能推出内容趋同导致裁判失灵。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定人工分差，把同题回答按语义距离分箱，报告裁判两两排序准确率，并用两组独立人评的一致率估计上限。</p>

对旧书店来说，更直接的验收方式是给定同样的生成预算，先让人删掉不可行方案，再按参与者、场地和活动机制合并同类项。把新增的可行类别数与向量相似度一起看，就能发现换了说法却没有换做法的答案。本文核算了分档与标注数量，未再次调用模型或招募标注者。
