---
layout: post
title: "技术报告 Long Context|Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models"
archive_title: "Lightning Attention-2｜分块之后如何保留因果顺序"
description: "把四个位置拆成两块，检查跨块衰减和未来信息泄漏，再看长序列训练的吞吐与显存上限。"
topic: Long Context
lang: zh-CN
date: 2026-12-17 00:00:00 +0800
permalink: /blogs/long-context/lightning-attention-2/
---

Zhen Qin 等 · 2024-01-15 · [arXiv:2401.04658v2](https://arxiv.org/abs/2401.04658v2) · [原文 PDF](https://arxiv.org/pdf/2401.04658v2)

## Summary

把四个位置分成两块，算第三个位置的输出时，有哪些信息已经可用？前两个位置全部可见，后一块只有第三个位置自己可见。Lightning Attention-2 利用这个差别，在块内显式遮住未来，在块间传递一个累积矩阵。顺序依赖从每个位置一次，变成每个块一次。

## 领域问题

先忽略归一化。在线性注意力里，位置 i 的查询 q 要把每个历史位置的键 k 和值 v 组合起来。可以先算查询与所有键的匹配，再用匹配分数加权求和值。也可以先把键和值的外积相加，最后才用查询读取。

第二种顺序省去了整张位置配对表。自回归训练还有一道限制。每个位置只能看见到自己为止的内容。如果先把整篇文章的键值都加起来，第三个位置会提前读到第四个位置的答案。逐个位置维护前缀和能解决这个问题，却会引入很长的串行依赖。

<div id="study" class="reading-point"></div>

## 研究动机

分块以后，同一个块内的查询共享一段已经完整结束的历史。只要把那一段的状态保存好，就能让整块查询同时读取。当前块内部还有先后之分，留给较小的下三角矩阵处理。块越大，跨块更新次数越少，块内配对越多。选块大小要同时考虑两者和片上存储容量。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="lightning-attention-2-fig-2" %}

按论文图 2 和算法 1，设衰减系数为 λ。单步状态更新是把旧状态乘 λ，再加当前键值外积。位置 i 用自己的查询读更新后的状态。分块时，块内第 r 个位置对旧状态乘 λ 的 r 次方，块内已有的每个位置则按相对距离衰减。

用一个标量例子逐项检查。让所有查询和键都等于 1，值依次为 2、4、8、16，λ 取 0.5，每块两个位置。第一块结束时保存的状态是 2 × 0.5 + 4 = 5。

| 位置 | 来自旧块 | 当前块的可见项 | 输出 |
| --- | ---: | ---: | ---: |
| 1 | 0 | 2 | 2 |
| 2 | 0 | 2 × 0.5 + 4 | 5 |
| 3 | 5 × 0.5 | 8 | 10.5 |
| 4 | 5 × 0.25 | 8 × 0.5 + 16 | 21.25 |

第三行恰好能检查两类实现错误。直接读 5 会漏乘一次衰减系数，得到 13。先用第四个值更新状态再读又会让未来信息进入第三个输出。正确的计算可以让两个分支并行，合并本块输出以后，再把块尾状态交给下一块。

我用 NumPy 做了一个小检查。以随机种子 17 生成 16 行、4 列的标准正态 Q、K、V，分别取 λ 为 0.5、0.95、1，块长取 1、2、4、8、16。把完整下三角求和与上述分块算法逐项比较，15 组双精度计算的最大绝对差低于 3 × 10⁻¹⁵。这个检查覆盖前向等式，GPU 内核和反向传播没有重跑。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 1 用两张 A100 80G 测每卡每秒处理的 token 数。为了少混入模型架构变化，下面只列 TransNormerLLM 的两个实现。OOM 表示这套配置显存不足。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 两张 A100 上的单卡词元吞吐 ↑，倍数仅在同一规模内计算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2401.04658v2#page=7">表 1 · 两张 A100 上的单卡词元吞吐 ↑，倍数仅在同一规模内计算 ↗</a></caption>
    <thead><tr><th scope="col">参数量与实现</th><th scope="col">1,024</th><th scope="col">32,768</th><th scope="col">65,536</th></tr></thead>
    <tbody>
      <tr><th scope="row">1B LA1</th><td>21,195</td><td>8,848</td><td>5,611</td></tr>
      <tr><th scope="row">1B LA2</th><td>20,052</td><td>19,691</td><td>20,077</td></tr>
      <tr><th scope="row">1B LA2 / LA1</th><td>0.95×</td><td>2.23×</td><td>3.58×</td></tr>
      <tr><th scope="row">3B LA1</th><td>8,001</td><td>3,512</td><td>OOM</td></tr>
      <tr><th scope="row">3B LA2</th><td>7,524</td><td>7,545</td><td>OOM</td></tr>
    </tbody>
  </table>
</div>

短序列时，老实现还稍快。到 32,768，1B 的 LA2 吞吐约为 LA1 的 2.23 倍。即便吞吐几乎保持不变，序列长度翻倍，每条样本仍要处理两倍的 token。训练还要保存激活，所以 3B 两个实现都没能在表中跑完 65,536。

表 2 另用 0.4B 模型、2K 上下文训练十万步，两版损失分别为 2.229 和 2.228。这给短序列实现替换提供了质量检查，长文检索还需要独立验证。[MiniMax-01](/technical-reports/minimax-01/) 在混合架构中保留完整注意力层，并把滑窗基线放到接近的吞吐下比较，回答的是另一个问题。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在固定总词元量下改变块长，记录内核耗时和激活峰值。最优块长是否随隐藏维度移动？</p>
