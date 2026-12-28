---
layout: post
title: "技术报告 Alignment|MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention"
archive_title: "CISPO｜概率比越过上限后，梯度还在吗？"
description: "用正负优势各算一步，核对 M1 的重要性权重裁剪怎样延续到 M4 的专家训练与蒸馏。"
topic: Alignment
lang: zh-CN
date: 2026-12-17 00:00:00 +0800
permalink: /blogs/alignment/cispo/
---

MiniMax · 2025-06-16 · [arXiv:2506.13585v1](https://arxiv.org/abs/2506.13585v1) · [原文 PDF](https://arxiv.org/pdf/2506.13585v1) · 第 3.1 节

## Summary

某个 token 在生成答案时概率是 1%，训练时已经涨到 2%。如果这条答案的优势为正，概率比上限取 1.2，继续复用这批答案还能鼓励这个 token 吗？PPO 式裁剪目标在这里的局部梯度已经为零。CISPO 把权重限制在 1.2，仍然让这个动作参与更新。

## 领域问题

[GRPO](/blogs/alignment/deepseekmath/) 在同一道题的多条答案之间比较奖励。假设某条高分答案先沿错误方向解题，中途写出“重新检查”，最后修正了答案。这个转折在基础模型里可能极少出现。概率从 1% 涨到 2% 只差一个百分点，重要性比值 r 却已经到了 2。

如果每次更新完马上重新生成，这批样本很快就会被替换。MiniMax 在第 3.1 节描述的一组训练中，每批生成数据要做 16 轮离策略更新。第一个更新之后变得更常见的转折，接下来还会被反复拿来计算损失。

<div id="study" class="reading-point"></div>

## 研究动机

PPO 式目标比较 rA 和裁剪后的概率比乘优势 A，取较小者。A 为正且 r 超过上限时，较小者已经变成常数。A 为负时方向反过来，r 低于下限会进入平坦区。提高上限能推迟进入平坦区，但同一批数据使用得越久，当前策略离采样策略可能越远。

CISPO 将两个问题分开处理。一次更新可以给某个 token 多大权重？这个 token 在接下来的梯度里是否仍有贡献？前者可以有上限，后者不必随之归零。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="minimax-m1-eq-4-5" %}

按 [MiniMax-M1](/technical-reports/minimax-m1/) 式 (4) 和 (5)，先以当前概率除以采样概率，再裁剪比值，并在这个权重上停止梯度。最后将权重、优势和当前对数概率相乘。式 (5) 写出了上下两侧，作者在实际实验里放开下界，只调上界。组内所有轨迹按有效 token 总数归一化。

下面只看一个位置，暂时省略所有行共享的归一化项。令 s 为当前对数概率，取最大化目标对 s 的导数。PPO 示例区间为 [0.8, 1.2]，CISPO 示例只设 1.2 的上限。这些阈值用来演算。

| r | A | PPO 式局部导数 | CISPO 局部导数 |
| ---: | ---: | ---: | ---: |
| 2 | +1 | 0 | +1.2 |
| 2 | −1 | −2 | −1.2 |
| 0.5 | −1 | 0 | −0.5 |
| 0.5 | +1 | +0.5 | +0.5 |

第二行尤其重要。坏动作变得更常见，PPO 仍会把它压回去。CISPO 对这一方向也设了权重上限，因此在这里反而给出更小的纠正量。保留越界样本带来的是一组不同的取舍，不能概括成所有梯度都变大。

我用中心差分核对了四行。扰动 s 的步长为 10⁻⁶，PPO 分支每次重算概率比，CISPO 分支先在中心点固定权重，再对两侧求差。若扰动时同时重新计算后者的权重，就会额外引入权重对 s 的导数，漏掉实现中的停止梯度操作。

<div id="comparison" class="reading-point"></div>

## 实验分析

第 3.1 节图 2 在 **Qwen2.5-32B-base** 上用数学数据做零起点强化学习，对比 GRPO、DAPO 和 CISPO。图中 AIME 2024 的 avg@32 对每题的 32 次采样求平均，避免用只要猜对一次就算成功的口径。沿同一得分水平向左读，可以估计训练进度差多少。

{% include paper-figure.html id="minimax-m1-fig-2" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="M1 图 2，同等表现处相对训练步数，按图估读">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2506.13585v1#page=6">M1 图 2，同等表现处相对训练步数，按图估读 ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">相对步数</th></tr></thead>
    <tbody>
      <tr><th scope="row">DAPO</th><td>1</td></tr>
      <tr><th scope="row">CISPO</th><td>约 0.5</td></tr>
    </tbody>
  </table>
</div>

每步的序列长度、有效样本数和耗时可能不同。约一半的更新步数不能换算成一半 GPU 小时，也无法直接折算为完整 M1 的训练费用。

[M4 的官方补充文章](https://www.minimax.io/blog/m4-rl-mopd)把同一更新形式用于两步。领域专家训练用任务优势，蒸馏时则换成教师与采样学生对所选 token 的对数概率差。后者还有自己的双侧裁剪。先看[师生差的例子](/blogs/alignment/multi-teacher-on-policy-distillation/)，再看本页的 r，就能区分教师对这个动作有多认同，以及学生自采样后已经改变了多少。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同采样词元预算内，按优势符号和概率比分桶记录非零梯度比例，检查保留下来的更新是否来自少数长答案。</p>

若想验证“保留转折 token”是否解释了收益，可以按采样时概率分桶，跟踪各桶中正优势动作越界的比例和实际梯度贡献，再在等生成预算下对比最终解题率。这里的差分只验证局部公式，这组训练对照尚未执行。
