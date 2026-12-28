---
layout: post
title: "技术报告 Alignment|Group Sequence Policy Optimization"
description: "把两个词元的概率比设为 2 和 0.5，手算前向值与梯度，再对读两份新模型报告里的裁剪方式。"
archive_title: "GSPO-token｜每个位置的比值相同，梯度为何还能不同？"
topic: Alignment
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/alignment/gspo-token/
---

Chujie Zheng 等，Qwen Team · [arXiv:2507.18071v2](https://arxiv.org/abs/2507.18071v2)，第 4.1–4.3 节 · 应用见 [arXiv:2612.37240v1](https://arxiv.org/abs/2612.37240v1) 第 2.4 节、[arXiv:2612.37199v1](https://arxiv.org/abs/2612.37199v1) 第 5.1 节

## Summary

GSPO-token 把整条回答的概率变化压成一个数，在各个位置共用。它仍然能给两个位置相反方向的训练信号。关键在于，式 14 里有个前向恒等于 1 的分式，反向求导时只有分子参与。

## 领域问题

多人转写里，模型可能把整句文字抄对，却把说话人记错。给整份 JSON 一个分数很自然，但若要单独调整说话人位置的监督强度，还得知道训练目标有没有给每个位置留下单独的权重。

考虑某个固定输入和一条采样回答。把每步已选词元在新策略和采样策略下的条件概率相除。第一步从 0.2 变成 0.4，第二步从 0.6 变成 0.3。两步的概率比是 2 和 0.5，整条回答在两套策略下的概率都是 0.12。

<div id="study" class="reading-point"></div>

## 研究动机

逐词元计算时，两个比值都可能离开裁剪区间。GSPO 对每步的对数概率差取均值，再取指数，相当于计算几何平均。上面的序列比值为 1。按回答长度归一，便于把不同长度的回答放在同一套阈值下比较。同时，朝相反方向变化的概率可以抵消。这个例子里整段没变，内部两次决策已经有明显变化。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="gspo-eq-14" %}

记序列比值为 s，某位置选中词的当前概率为 p，`sg` 表示保留数值并切断梯度。式 14 把每个位置的权重写成 `sg(s) × p / sg(p)`。直接算值会得到 s。固定其他位置、对该位置的 log p 求导，分母保持常量，结果仍为 s。如果把分式直接约掉，只留下 `sg(s)`，这条梯度会消失。

下面算两词元均值目标对各自 log p 的局部导数。使用最大化目标，忽略额外的 KL 惩罚，取 s = 1 且未发生裁剪。这里把两个 log p 看作独立变量，模型内的共享参数还会把它们的梯度合并。

| 两个位置的优势 | 第一步导数 | 第二步导数 | 目标均值 |
| --- | ---: | ---: | ---: |
| 1，1 | 0.5 | 0.5 | 1 |
| 1，−1 | 0.5 | −0.5 | 0 |
| 2，0 | 1 | 0 | 1 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

第一行与原始 GSPO 一致。第二行的标量目标恰好为零，仍然存在训练方向。第三行把信号集中到一个位置。后两行仅演示公式允许的行为。若改变前向概率来做数值差分，必须固定被切断梯度的副本，否则每次重算都会把分式重新化成 1。

<div id="comparison" class="reading-point"></div>

## 实验分析

Qwen 论文第 5 节比较 GSPO 和 GRPO，采用 Qwen3-30B-A3B-Base，并分别设置裁剪区间。图 1 没有把上面的三种逐位置优势拿去做对照。公式证明了何时等价，实际收益要看优势如何构造。

[dots.scribe](/technical-reports/dots-scribe/) 在 GSPO-token 上加入参考策略约束、路由重放和截断重要性修正。AMI Long 的持续重叠召回率按满足覆盖条件的事件数计分，适合检验补入强化学习后，转录器会不会仍把同时发言写成先后两句。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="应用证据取自 dots.scribe 表 2，公式见正文所引 GSPO 式 14">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v1#page=12">应用证据取自 dots.scribe 表 2，公式见正文所引 GSPO 式 14 ↗</a></caption>
    <thead><tr><th scope="col">AMI Long</th><th scope="col">持续重叠召回率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">完整监督微调</th><td>26.48%</td></tr>
      <tr><th scope="row">加入强化学习</th><td>82.00%</td></tr>
    </tbody>
  </table>
</div>

dots.scribe 在 AMI Long 上的持续重叠召回率提升 55.52 个百分点，说明成套强化学习方案找回了更多重叠语音。对照组停在监督微调，奖励、路由与稳定化措施一同改变。GSPO 原论文的算法对比也未直接测试说话人字段加权。 第 2.4 节还把完整奖励和优势设计留给后续论文。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定轨迹和裁剪区间，只切换共享优势、字段优势和随机打乱字段优势，联合记录重叠召回、误报和逐人词错率。</p>

[Mi:dm K 3.0 Pro](/technical-reports/midm-k-3-pro/) 遇到另一个问题。重复生成的长轨迹即使被扣分，若整段落在裁剪目标的平坦部分，惩罚也可能没有策略梯度。KT 保留一部分受裁剪序列的梯度，未给出保留系数或独立量化对照。它改变的是越界后的处理。检查一套实现时，我会先固定整段优势复核等价性，再单独改变一个位置，最后检查越过上下界后哪些位置仍有梯度。本文核算了两步示例，未重训模型。
