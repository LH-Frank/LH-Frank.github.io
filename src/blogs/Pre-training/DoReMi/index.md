---
layout: post
title: "DoReMi｜语料里损失最高的领域，最值得多采样吗？"
description: "用参考模型估计还能学到多少，再把代理模型学出的领域比例迁移给大模型。"
topic: Pre-training
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/pre-training/doremi/
---

<div id="study" class="reading-point"></div>

## 难以预测和有学习价值是两件事

一批网页包含随机编号，另一批数学教材反复出现还没学会的推导。随机编号的下一词损失可能更高。如果只给高损失领域加权，模型会花很多预算尝试预测本身没有规律的内容。

<div id="mechanism" class="reading-point"></div>

## 参照模型如何滤掉难以预测的噪声

{% include paper-figure.html id="doremi-fig-2" %}

DoReMi 先训练参考模型，观察代理模型相对参考模型的额外损失。假设两者在编号上的损失分别为 8.1 和 8.0，在教材上为 3.5 和 2.1。两项差距是 0.1 和 1.4。后者显示，至少存在一种模型能在这里做得相当好。参考模型若也没学会某个领域，这种估计就可能低估它的潜力。

## 代理训练究竟交付什么

优化时提高额外损失较高领域的权重，让代理模型缩小最落后领域的差距。汇总训练过程中的权重，按新比例重新采样数据，再训练更大的目标模型。迁移给大模型的是配比，代理模型的权重不需要成为大模型的初始化。

参考模型与代理模型的差值还会受训练进度影响。假如教材在初期比参考多损失 1.4，学到后期只多 0.1，而另一领域一直多 0.5，只取最后一批权重就会抹掉先学教材的过程。对权重随时间取平均，保留了早期分配的份额。

<div id="comparison" class="reading-point"></div>

### 最终都训练 8B，只改变配比从哪里来

原论文用 280M 代理模型为 8B 模型选比例。在 The Pile 上相对默认配比，平均少样本任务准确率提高 6.5 个百分点。单独查看各领域困惑度也很重要。某一领域即使被降权，也可能从其他领域共享的知识中获益。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · The Pile，22 个域的对数困惑度 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2305.10429v4#page=10">表 3 · The Pile，22 个域的对数困惑度 ↓ ↗</a></caption>
    <thead><tr><th scope="col">数据配比来源</th><th scope="col">最差域</th><th scope="col">各域均值</th><th scope="col">优于默认的域数</th></tr></thead>
    <tbody>
      <tr><th scope="row">默认配比</th><td>1.71</td><td>1.64</td><td>—</td></tr>
      <tr><th scope="row">70M 代理</th><td>1.63</td><td>1.53</td><td>22/22</td></tr>
      <tr><th scope="row">150M 代理</th><td>1.56</td><td>1.52</td><td>22/22</td></tr>
      <tr><th scope="row">280M 代理</th><td>1.46</td><td>1.40</td><td>22/22</td></tr>
      <tr><th scope="row">1B 代理</th><td>1.58</td><td>1.54</td><td>22/22</td></tr>
    </tbody>
  </table>
</div>

280M 代理把最差域的对数困惑度降低 0.25，1B 代理只降低 0.13。所有方案都在 22 个域胜过默认配比，单看获胜个数却看不到差距的大小。更大的代理未必给出更适合目标模型的比例。

### 验证困惑度降低，下游任务是否都受益

附表 5 固定目标模型为 8B，用一个示例提示模型生成答案。按答案精确匹配计分，LAMBADA 要补出文末词，Natural Questions 与 TriviaQA 要回答事实问题，SQuADv2 还包含材料无法回答的问题。最后一列是包含 WebQuestions 在内的五项均分。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附表 5 · 8B 模型，单示例精确匹配率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2305.10429v4#page=20">附表 5 · 8B 模型，单示例精确匹配率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">配比来源</th><th scope="col">LAMBADA</th><th scope="col">Natural Questions</th><th scope="col">SQuADv2</th><th scope="col">TriviaQA</th><th scope="col">五项均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">默认</th><td>20.10</td><td>4.35</td><td>44.43</td><td>24.55</td><td>20.03</td></tr>
      <tr><th scope="row">70M 代理</th><td>26.20</td><td>5.10</td><td>40.99</td><td>26.30</td><td>21.11</td></tr>
      <tr><th scope="row">280M 代理</th><td>29.19</td><td>7.73</td><td>51.89</td><td>34.86</td><td>26.56</td></tr>
      <tr><th scope="row">1B 代理</th><td>22.55</td><td>6.01</td><td>42.22</td><td>32.25</td><td>22.35</td></tr>
    </tbody>
  </table>
</div>

70M 代理在 22 个域都降低了预测损失，SQuADv2 却低 3.44 个百分点。1B 代理的均分也没能超过 280M。给代理更多参数不会自动找到最适合目标模型的配比，最差域损失和业务任务准确率都值得单列。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定代理训练总成本，比较一个大代理与多个小代理平均权重。如果种子间波动大，组合估计可能比增大代理更合算。</p>

## 从领域走到单条文档

Qwen2 用较小模型试验来源配比，Qwen2.5 加入领域分类与重采样，Qwen3 第 3.1 节引用 DoReMi 作为领域级参照，并进一步按样本标注优化。要检验细粒度标签是否有效，可以保持每个领域的总 token 量不变，只改变领域内选择哪些文档。这样能排除数学或代码总体占比变化带来的混淆。

---

论文原文 · [arXiv 2305.10429v4](https://arxiv.org/pdf/2305.10429v4)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
