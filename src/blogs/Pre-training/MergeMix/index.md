---
layout: post
title: "技术报告 Pre-training|MergeMix: Optimizing Mid-Training Data Mixtures via Learnable Model Merging"
description: "从一次梯度更新看代理实验何时成立，比较 12 次实训排序、粗细粒度配方和 KT 的实际选择。"
archive_title: "MergeMix｜合并模型排出的顺序，能用来选择训练数据吗？"
topic: Pre-training
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/pre-training/mergemix/
---

Jiapeng Wang 等 · [arXiv:2601.17858v1](https://arxiv.org/abs/2601.17858v1)，第 3–4 节、表 1–3、表 6 · [Mi:dm K 3.0 Pro](/technical-reports/midm-k-3-pro/) 第 4.1 节，[arXiv:2612.37199v1](https://arxiv.org/abs/2612.37199v1)

## Summary

MergeMix 先让同一底座分别学习不同领域，再按候选比例合并参数，用合并模型给数据配方排序。作者额外做了 12 次真实混合训练，整体排序的 Spearman 相关系数为 **0.92**，语言这一项为 **0.72**。若只关心一种能力，要看对应那一列。

## 领域问题

有一份固定预算，加入更多代码就得删掉一部分数学或通用文本。每个配比完整训练一次，搜索本身可能比最后一轮训练还贵。更便宜的办法需要满足一个条件，即它能把值得实训的配方排到前面，即使分数本身存在偏移。

<div id="study" class="reading-point"></div>

## 研究动机

从同一个标量参数 0 出发，先用最简单的梯度下降。设两类数据的损失分别为 `(w−2)²/2` 和 `(w+1)²`，步长 0.1。第一步两边独立训练得到 0.2 和 −0.2，各半合并是 0。直接对两类损失各半加权，第一步也停在 0。

再走一步，独立训练的参数分别是 0.38 和 −0.36，平均为 0.01。混合训练仍停在 0。两个领域的曲率不同，第二次求梯度时看见的参数已经不同。这是一个手算例子，说明要用真实训练检验排序。论文附录进一步分析了领域内曲率和交叉项。

<div id="mechanism" class="reading-point"></div>

## 方法分析

原文从相同起点得到领域专家，用非负且总和为一的系数线性合并模型。作者通过粗网格与经验选择 40 组初始配比，在合并出的模型上评估数学、代码等能力，再为每类分数训练一个 LightGBM 回归器。这样可以先搜索权重空间，再将选出的比例交给数据采样器。

{% include paper-figure.html id="mergemix-fig-2" %}

表 6 按参数量、训练词元和运行次数估算搜索开销。人工基线为 8B × 200B × 10，MergeMix 的专家训练为 8B × 5B × 4。两者相除得到 100。这个比较没有把每个候选的推理成本逐项计入，也不意味着最终选定配方的训练时间缩短了一百倍。

<div id="comparison" class="reading-point"></div>

## 实验分析

用相同预算真正按候选配方混训，再看合并模型对这批配方的排序能否重现。图 2 是数学和代码两个切面，综合分与语言单项还要分开检查。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="论文配方排序验证，合并预测对照真实混训，Spearman 越接近 1 越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.17858v1#page=7">论文配方排序验证，合并预测对照真实混训，Spearman 越接近 1 越好 ↗</a></caption>
    <thead><tr><th scope="col">打分范围</th><th scope="col">秩相关</th></tr></thead>
    <tbody>
      <tr><th scope="row">综合</th><td>0.92</td></tr>
      <tr><th scope="row">语言</th><td>0.72</td></tr>
    </tbody>
  </table>
</div>

12 次实训的综合秩相关达到 0.92，单看语言降到 0.72。Spearman 看所有配方的相对顺序，前两名对调可能只造成很小变化。若最终只能训练一个模型，选错第一名会损失多少，和整体相关同样重要。

表 3 固定粗粒度方案，再换领域内部的比例。下表是作者的综合得分，分数越高越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 粗粒度与细粒度的配比组合，综合分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.17858v1#page=8">表 3 · 粗粒度与细粒度的配比组合，综合分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">大类配比</th><th scope="col">大类内配比</th><th scope="col">综合分</th></tr></thead>
    <tbody>
      <tr><th scope="row">人工</th><td>人工</td><td>57.9</td></tr>
      <tr><th scope="row">MergeMix</th><td>均匀</td><td>57.6</td></tr>
      <tr><th scope="row">MergeMix</th><td>人工</td><td>58.4</td></tr>
      <tr><th scope="row">MergeMix</th><td>MergeMix</td><td>58.2</td></tr>
    </tbody>
  </table>
</div>

表 1 中标为 MergeMix 的 58.4，与表 3 中“大类自动、内部人工”这一行相同。全部自动化得到 58.2，比全人工高 0.3 分。若已有可靠的领域内配比，这个实验支持先保留它。四行没有给出重复训练区间，0.2 分之差能否稳定重现仍待确认。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　以语言能力设最低门槛，比较综合排名第一与语言达标后排名第一的真实得分，报告前两名命中率及距最优配方的损失。</p>

KT 把这一思路用到了监督微调。它先按语言分组，再分八个领域，用 Nano 做试验，细分子领域没有看到明确收益。原论文验证的是中期训练，两者的任务和优化阶段不同。实际迁移时，我会给高分候选留一个预算相同的人工基线，再在目标规模上复核最在意的能力。本文只运行了两步标量算例。
