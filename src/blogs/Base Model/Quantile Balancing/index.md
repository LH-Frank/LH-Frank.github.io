---
layout: post
title: "技术报告 Base Model|Kimi K3: Open Frontier Intelligence"
archive_title: "Quantile Balancing｜两个专家都缺一个 token，偏置该加多少？"
description: "用四个路由分数推导 Kimi K3 的分位数更新，解释下一批次才生效的原因。"
topic: Base Model
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /blogs/base-model/quantile-balancing/
---

Kimi K3 第 2.3.3 节 · arXiv 2607.24653v2 · [原文 PDF](https://arxiv.org/pdf/2607.24653v2)

## Summary

Kimi K3 用候选分数距离入选门槛有多远来估算偏置。这个估计能适应不同的分数分布，但不能保证下一批恰好均分。

## 领域问题

把两个专家想成两列候选分数。它们这轮都只接到一个 token，目标都是两个。第一列有好几个候选只差 0.01 就能入选，第二列大部分差了 0.3。按缺额的正负给两个专家各加同一个常数，第一列可能立刻过载，第二列却还得等几十步。

<div id="study" class="reading-point"></div>

## 研究动机

[Kimi K3](/technical-reports/kimi-k3/) 的 Quantile Balancing（QB）保留了用偏置调整派发的想法，改为估算一个更具体的量。**要让某个专家接近目标负载，它的分数需要跨过多少条入选线？**

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 路由先多取一名

{% include paper-figure.html id="kimi-k3-fig-5" %}

式 13 中每个专家有一个原始分数和一项偏置。选人看两者之和，入选后分配输出权重只归一化入选者的原始分数。偏置可以改变有哪些人入选，集合固定时不会再把某个专家的输出放大一遍。

若每个 token 选 k 人，路由时多取第 k+1 名的带偏置分数，记作该 token 的门槛。实际执行仍然只用前 k 名。对某个专家，把自己在每个 token 上的**原始分数减去该 token 的门槛**，就得到一列余量。旧偏置已经参与决定门槛，不能再给这一列重复加一次。

### 四个 token 的手算

下面是我构造的简化例子。四个 token 分给两个专家，每个只选一个，目标是每个专家两次。假定当前偏置为零，表中只列专家 A 的计算。

| token | A 原始分 | B 原始分 | 第二名门槛 | A 余量 |
| --- | ---: | ---: | ---: | ---: |
| 甲 | 0.80 | 0.50 | 0.50 | 0.30 |
| 乙 | 0.70 | 0.60 | 0.60 | 0.10 |
| 丙 | 0.55 | 0.52 | 0.52 | 0.03 |
| 丁 | 0.40 | 0.90 | 0.40 | 0.00 |

旧分配是 A 三次、B 一次。先把门槛固定，目标为二时就看第三大余量 0.03。把它取负，作为 A 尚未居中的新偏置，严格大于门槛的只剩甲和乙。B 的余量为 0、0、0、0.50，门槛处存在并列，给它的候选偏置是 0。两列去均值后为 −0.015 和 +0.015。丙的新分数恰好相等，最终派给谁取决于并列处理。

这个卡在边界的例子说明，固定门槛下的计数并不保证同时更新所有列后恰好均衡。报告图 5 的八个 token 恰好得到每个专家两个，式 14 的推导则需要留意严格不等号和无并列假设。训练时还是用本批估计、下一步才生效，推理时冻结最终偏置。

### 在 896 个路由专家上怎么算

K3 的配置可以从每个词元选择多少专家，换算到每个专家应接收多少词元。这里假设入选位置平均分给各专家。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 与式 14 · K3 路由配置及目标分位复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2607.24653v2#page=11">表 1 与式 14 · K3 路由配置及目标分位复算 ↗</a></caption>
    <thead><tr><th scope="col">量</th><th scope="col">数值</th><th scope="col">含义</th></tr></thead>
    <tbody>
      <tr><th scope="row">路由专家</th><td>896</td><td>可选择的专家总数</td></tr>
      <tr><th scope="row">每词元入选</th><td>16</td><td>每次实际派发数</td></tr>
      <tr><th scope="row">目标接收占比</th><td>16/896 ≈ 1.79%</td><td>每个专家期望接收的词元比例</td></tr>
      <tr><th scope="row">余量分位</th><td>55/56 ≈ 98.21%</td><td>上方约保留 1.79%</td></tr>
    </tbody>
  </table>
</div>

各设备把余量落到相同的直方图区间，只把计数求和，就能从全局累计计数找出分位所在区间。先各自求分位再平均，遇到不同设备上的样本分布不同时会算出另一个数。

<div id="comparison" class="reading-point"></div>

## 实验分析

报告给出的最小对照是图 5 的八个词元，每个只派给一个专家。把两侧的连线逐个计数，再除以平均负载 2，可以复核均衡前后的峰值。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 5 · 示意算例，最后一列按每列最大值除以均值复算 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2607.24653v2#page=8">图 5 · 示意算例，最后一列按每列最大值除以均值复算 ↓ ↗</a></caption>
    <thead><tr><th scope="col">分派</th><th scope="col">专家 1</th><th scope="col">专家 2</th><th scope="col">专家 3</th><th scope="col">专家 4</th><th scope="col">峰均比</th></tr></thead>
    <tbody>
      <tr><th scope="row">原 Top-1</th><td>4</td><td>3</td><td>1</td><td>0</td><td>2.0</td></tr>
      <tr><th scope="row">分位数校正</th><td>2</td><td>2</td><td>2</td><td>2</td><td>1.0</td></tr>
    </tbody>
  </table>
</div>

这里看见的是一次重新分派恰好消除了空载。若希望外推到真实训练，还需确认下一批的分数分布是否延续，以及跨设备统计多久才更新一次。

举一个能暴露差别的极端例子。两台设备各有 56 个余量，甲全为 0，乙全为 10。按最近秩定义，合并后的第 110 个值为 10，而两个本地分位数的均值为 5。这是本文构造的反例。相同分数如何打破平局仍会影响实际派发数。

<div id="open-question" class="reading-point"></div>

要比较 QB 与固定步长，建议固定路由器、数据顺序和并行布局，分别记录最大负载除以均值、连续空载步数、训练步耗时的高分位数和验证损失。这组实验尚未执行。负载更加平均只说明调度改善，还要确认[专家分工](/blogs/base-model/deepseek-moe/)和最终预测没有一起变差。

固定同一批词元，改变按设备分片的方式。比较全局直方图与局部分位平均在下一批产生的最大专家负载。
