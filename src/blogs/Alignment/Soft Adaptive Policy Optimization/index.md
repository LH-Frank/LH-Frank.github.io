---
layout: post
title: "SAPO｜为什么对负优势 token 的更新要更谨慎？"
description: "从策略概率比和软门控出发，拆解 Qwen3-VL 的可验证任务训练。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/soft-adaptive-policy-optimization/
---

<div id="study" class="reading-point"></div>

## 采样的时候和更新的时候，模型已经不一样

一批较长的回答生成完以后，训练可能复用这些轨迹做多步更新。对某个已采样 token，把当前策略给出的概率除以采样时的概率，得到重要性比率。比率接近 1 表示变化小，远离 1 则表示这条经验与当前模型的行为已有距离。

<div id="mechanism" class="reading-point"></div>

## 正负两侧为什么要分开调

{% include paper-figure.html id="soft-adaptive-policy-optimization-fig-1" %}

常用硬裁剪在目标的某些区间使梯度直接归零。SAPO 用平滑函数调节更新，在比率接近 1 时保留信号，偏离越远则逐渐减弱。负优势意味着这次采样的行为相对较差，并不等于该词在所有语境下都错误。

对一条最终答错的推理，整条路径的优势可能为负，开头的公式却是对的。如果对已经偏离旧策略的词仍持续施加强负更新，正确片段也会被压低。因此正、负侧各有一个温度，分别决定远离采样策略时还留多少梯度。

读右图还得分清两种比值。横轴比较的是同一个词在新旧策略下的概率，纵轴关心该位置还能推动多大更新。若某个词已经从概率 0.01 升到 0.03，比值为 3。另一个词从 0.50 升到 0.52，同样多了 0.02，比值却只有 1.04。按照相对变化调节更新，两者受到的抑制就会相差很大。

<div id="comparison" class="reading-point"></div>

## 温度实验在排除哪种解释

图 4 从 Qwen3-30B-A3B-Base 的同一冷启动点比较 GSPO、GRPO-R2 与 SAPO。AIME25 等验证题每题采样 16 次估计单次答对率。两条基线提前失稳，终点还混入了有效训练步数的差别。图 5 固定正侧温度，再单独动负侧。

{% include paper-figure.html id="soft-adaptive-policy-optimization-fig-5" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 5 · 同一冷启动模型，稳定性按曲线及原文描述归纳">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2511.20347v2#page=8">图 5 · 同一冷启动模型，稳定性按曲线及原文描述归纳 ↗</a></caption>
    <thead><tr><th scope="col">正侧温度</th><th scope="col">负侧温度</th><th scope="col">相对稳定性</th></tr></thead>
    <tbody>
      <tr><th scope="row">1.00</th><td>0.95</td><td>较低</td></tr>
      <tr><th scope="row">1.00</th><td>1.00</td><td>居中</td></tr>
      <tr><th scope="row">1.00</th><td>1.05</td><td>较高</td></tr>
    </tbody>
  </table>
</div>

较高的负侧温度对应更稳定的训练。偏离采样策略时，负侧更新衰减得更快。这里的温度控制更新函数形状，与改变生成多样性的采样温度不同。交换两侧强弱的对照，比两种算法的最终分数更能定位不稳定来源。

### 验证分领先是否只因对照提前崩溃

图 6 换用 Qwen3-VL-30B-A3B 的早期冷启动检查点，给三种算法相同计算预算。右图平均了 AIME25、LiveCodeBench v6、ZebraLogic 与 MathVision，覆盖竞赛数学、代码、逻辑和图文数学。前两项分别用 32 次和 8 次采样估计一次成功率。

{% include paper-figure.html id="soft-adaptive-policy-optimization-fig-6" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6 右图 · 四项综合验证分 ↑，按曲线位置估读，仅作量级比较">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2511.20347v2#page=9">图 6 右图 · 四项综合验证分 ↑，按曲线位置估读，仅作量级比较 ↗</a></caption>
    <thead><tr><th scope="col">算法</th><th scope="col">约 300 步</th><th scope="col">约 500 步</th></tr></thead>
    <tbody>
      <tr><th scope="row">SAPO</th><td>约 0.745</td><td>约 0.758</td></tr>
      <tr><th scope="row">GSPO</th><td>约 0.736</td><td>约 0.749</td></tr>
      <tr><th scope="row">GRPO-R2</th><td>约 0.735</td><td>约 0.749</td></tr>
    </tbody>
  </table>
</div>

三条训练奖励曲线都在上升，约 300 步时 SAPO 已经领先。即使对照没有早早失稳，验证集仍出现差距。能否把这不到一个百分点的变化归给视觉推理，需要再看四项分数和重复训练之间的波动。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　将不同种子首次失稳前的共同步数截齐。若此时验证分相同而失稳次数减少，就应把收益归入训练可靠性。</p>

## Qwen3-VL 还处理了另一种没有信号的情况

报告第 4.4.1 节在训练前过滤几乎总是做对或根本做不对的题，留下更容易产生不同奖励的候选。题目筛选改变能观察到的反馈，SAPO 改变已有反馈怎样进入梯度。若想分离两者贡献，可固定每题采样数和总生成预算，分别开关难度过滤与软门控，比较组内奖励方差、梯度尖峰和保留测试集准确率。

---

论文原文 · [arXiv 2511.20347v2](https://arxiv.org/pdf/2511.20347v2)

相关报告 · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }})
