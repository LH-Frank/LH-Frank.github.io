---
layout: post
title: "技术报告 Pre-training|Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises"
description: "分开看新词选择和参数初始化，再把词元吞吐换算成读者能看到的字符速度。"
archive_title: "韩语扩词表｜少切 21.1% 的候选为何落选？"
topic: Pre-training
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/pre-training/korean-vocabulary/
---

Korea Telecom · [arXiv:2612.37199v1](https://arxiv.org/abs/2612.37199v1)，第 2.2 节、表 1、图 1 · [Mi:dm K 3.0 Pro](/technical-reports/midm-k-3-pro/)

## Summary

两个方案都加 20,480 个韩语词元。按韩语 FineWeb2 测试集，一个让词元数减少 21.1%，另一个减少 18.3%。KT 选了后者，因为它的每个新增词元都能找到参考模型中的表示。压得更短和让新增参数有合适的起点，是两个不同的目标。

## 领域问题

把一段常见表达从三个词元变成一个，训练序列就短了两步。与此同时，输入嵌入矩阵要知道这个新编号表示什么，输出层也要学会什么时候给它较高概率。只修改分词器，不能让这两行自动获得原来三个词元的能力。

<div id="study" class="reading-point"></div>

## 研究动机

KT 保留原先 131,072 个词元的编号和对应权重，扩展后词表为 151,552。BPE 的合并规则决定一个新词元能不能真的从输入中产生。即使切分成功，新加的那行嵌入如果还没有合适的起点，模型也可能读不懂它。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 旧词元已经能拼出这个词，为什么还要参考模型

{% include paper-figure.html id="fast-vocabulary-transfer-fig-1" %}

[FVT 原论文](https://aclanthology.org/2022.emnlp-industry.41/)先用旧分词器把新词切开，再平均组成部分的已有嵌入。假设一次切分产生三段，三行向量各占三分之一。好处是不用再找一个认识整词的模型，代价是切分顺序与各段的重要性没有直接写进这个均值。

### OMP 在两个向量空间之间传递什么

{% include paper-figure.html id="tokenizer-transplantation-omp-algorithm-1" %}

[OMP 原论文第 3.2 节](https://arxiv.org/pdf/2506.06607v1#page=4)先找两个词表共有的词元，在参考模型内用少数共享词元近似新词的表示。每轮选中一个与当前残差相关性高的向量，再对已经选中的向量一起重估系数。最后保留词元身份与系数，用目标模型自己的嵌入做加权和。这样，两边隐层维度不同也可以迁移。

这条路径依赖两件事。参考模型要有这个新词，共享词元之间的关系也得能迁移到目标模型。KT 披露了前一项的覆盖数量，报告没有逐词给出拟合误差或迁移后的语义变化。

表 1 使用 Nemotron 3 Nano 30B-A3B，测量发生在继续预训练之前。按语料选词时，14,122 个新词能用 OMP，其余 6,358 个用 FVT。按内部参考分词器的合并规则选词时，20,480 个都能用 OMP。

这里的覆盖率有一个容易遗漏的后果。第一组约 31% 的新行走了回退路径，第二组每一行都能映射。若第二组在罕见词上更稳，可能是这些词本身更好切，也可能是起始向量更接近所需语义。把同一个新词在两种初始化下的前几次更新记录下来，才能区分两条解释。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 哪些收益来自换词表

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 继续预训练前的分词压缩幅度和韩语任务准确率">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37199v1#page=2">表 1 · 继续预训练前的分词压缩幅度和韩语任务准确率 ↗</a></caption>
    <thead><tr><th scope="col">新词来源</th><th scope="col">语料</th><th scope="col">参考分词器</th></tr></thead>
    <tbody>
      <tr><th scope="row">测试文本词元降幅</th><td>21.1%</td><td>18.3%</td></tr>
      <tr><th scope="row">HAE-RAE</th><td>44.82</td><td>41.06</td></tr>
      <tr><th scope="row">KMMLU</th><td>36.62</td><td>41.62</td></tr>
      <tr><th scope="row">CLIcK</th><td>39.50</td><td>39.25</td></tr>
      <tr><th scope="row">三项平均</th><td>40.31</td><td>40.64</td></tr>
    </tbody>
  </table>
</div>

均分只差 0.33，但 KMMLU 和 HAE-RAE 分别朝两个方向移动了 5.00 和 3.76 分。表中同时换了候选词和初始化覆盖率。作者还提到固定语料候选后，用部分 OMP 优于全部 FVT，但这张表里没有那组逐项分数。不能用 0.33 估计 OMP 的独立贡献。

### 相同的文章能少用多少个词元

{% include paper-figure.html id="midm-k-3-pro-fig-1" %}

换到 100 篇韩语维基文章，词元总数由 81,768 减至 69,041，减少 **15.56%**。同一段文字平均每词元承载的内容则变为原来的 81,768 / 69,041，约 **1.184 倍**。两个百分比使用的分母不同。这个样本也不同于上面的 FineWeb2。

图 1b 在 H200 上用 vLLM、批量 1 和贪心解码。把同一模型扩词前的韩语字符吞吐作为基线，可以把分词变化和用户实际等待联系起来。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="KT 图 1b，vLLM 批量 1，韩语字符每秒 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37199v1#page=3">KT 图 1b，vLLM 批量 1，韩语字符每秒 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">原设置</th><th scope="col">扩词后</th></tr></thead>
    <tbody>
      <tr><th scope="row">Nano</th><td>433.6</td><td>558.2</td></tr>
      <tr><th scope="row">Super</th><td>185.6</td><td>221.9</td></tr>
    </tbody>
  </table>
</div>

H200 单请求贪心解码下，Nano 字符吞吐提高约 28.7%，Super 约 19.6%。两者词元吞吐都只提高约 6%，可见生成内容的单位长度会影响体验。部署对比同时改变多项条件，不能用它判定哪套新词初始化更优。

对同一批输出，字符每秒等于词元每秒乘以每词元字符数。若直接套用维基语料的比例，1.06 × 1.184 约为 1.26，落在两个观察值之间。生成的内容会变化，不能用固定语料的比例精确还原吞吐。若要比较面向用户的速度，可同时测固定文本的编码长度和相同任务下合格答案的交付时间。这里只重算了图表数字。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定候选词和训练步数，对有参考表示的同一批新词分别使用旧词均值和参考映射，按频率追踪损失下降与首次正确生成。</p>
