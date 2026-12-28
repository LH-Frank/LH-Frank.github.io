---
layout: post
title: "GQA｜七个查询头共享键值，为什么仍能看向不同地方？"
description: "从 KV 缓存到 T5 转换实验，区分查询自由度、内存流量和解码速度。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/gqa/
---

<div id="study" class="reading-point"></div>

## 历史要读几遍

逐个生成 token 时，每一步都要访问过去的键和值。假设 28 个头各存自己的历史，新增一个位置就要多存 28 份 K 和 V。多查询注意力 MQA 把所有查询头压到一份共享历史上，存储最省，却要求所有查询共用同一种键值表达。

<div id="mechanism" class="reading-point"></div>

## 查询怎样分组，哪些投影继续共享

{% include paper-figure.html id="gqa-fig-2" %}

GQA 将查询分组。某组内两个头即便用同一组 K 和 V，各自的查询向量仍不同。一个查询可以匹配表头，另一个可以匹配最后一行。共享的是被查找的内容，分数和加权结果仍由各头独立计算。

## 为什么从已有检查点转换

Ainslie 等人将组内 K、V 投影权重取平均，再用原始预训练计算量的 5% 继续训练。图 4 还比较保留一个头、随机初始化和均值池化。这样能检验节省成本时应保留多少已有表示，避免把转换造成的突然损失误判成分组的能力上限。

**读一次缓存需要多少数据。** 假设解码器有 64 个查询头，每头宽 128，序列长 8,192，缓存用两字节精度。单层、单条序列的 K 和 V 共占 2 × 8,192 × 键值头数 × 128 × 2 字节。64 个键值头是 256 MiB，8 组是 32 MiB，单组是 4 MiB。头数减少没有消去 64 个查询与历史位置的打分，耗时不会等比例缩短。

<div id="comparison" class="reading-point"></div>

### 省下的时间换走了多少问答质量

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · T5-XXL，原文测试硬件与批量下的平均单样本耗时">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2305.13245v3#page=3">表 1 · T5-XXL，原文测试硬件与批量下的平均单样本耗时 ↗</a></caption>
    <thead><tr><th scope="col">方案</th><th scope="col">七项均分 ↑</th><th scope="col">TriviaQA F1 ↑</th><th scope="col">秒 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">MHA</th><td>47.2</td><td>81.9</td><td>1.51</td></tr>
      <tr><th scope="row">GQA-8</th><td>47.1</td><td>81.6</td><td>0.28</td></tr>
      <tr><th scope="row">MQA</th><td>46.6</td><td>81.3</td><td>0.24</td></tr>
    </tbody>
  </table>
</div>

T5-XXL 的 GQA-8 相对 MHA 每样本耗时缩短约 81%，七项均分只差 0.1。进一步缩到 MQA 只省 0.04 秒，却又损失 0.5 分。不同任务的指标被一起平均，单看 TriviaQA 的 F1 有助于核对问答损失。

TriviaQA 的 F1 同时考虑答案词元的精确率和召回率。GQA-8 比完整多头低 0.3 分，继续共享到一组又低 0.3 分。单样本耗时的变化只对应论文的 TPU 与批量配置。

### 保留哪部分旧权重，恢复训练要花多少

{% include paper-figure.html id="gqa-fig-4" %}

图 4 用同一个 T5-Large 转成 MQA。把旧头取平均略优于只留第一个头，两种做法都高于重新初始化。横轴起点在 54 附近，只看条形长度会夸大差距。这组实验只检验初始化。

{% include paper-figure.html id="gqa-fig-5" %}

图 5 换成 T5-XXL，比较恢复训练量占原预训练计算量的比例。纵轴来自 CNN/Daily Mail、MultiNews 与 TriviaQA 三项的抽样评测。没有继续训练时，MQA 落后 GQA-8 最明显。到 5% 时差距已明显变小。表 1 是七项平均，不能把图上的纵轴数值直接填回表里。

表 1 还能检验一个更实际的问题。如果延迟预算只容许较小的多头模型，改用大模型加分组查询会怎样？论文使用 8 个 TPU v4，批量取每芯片可容纳且不超过 32 的最大值，分别优化并行设置。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 模型容量与共享方式，按原文平均每样本耗时">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2305.13245v3#page=3">表 1 · 模型容量与共享方式，按原文平均每样本耗时 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">耗时（秒）↓</th><th scope="col">CNN/Daily Mail R1 ↑</th><th scope="col">PubMed R1 ↑</th><th scope="col">WMT BLEU ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">MHA-Large</th><td>0.37</td><td>42.9</td><td>46.2</td><td>27.7</td></tr>
      <tr><th scope="row">MHA-XXL</th><td>1.51</td><td>43.8</td><td>47.5</td><td>28.4</td></tr>
      <tr><th scope="row">GQA-8-XXL</th><td>0.28</td><td>43.5</td><td>47.7</td><td>28.4</td></tr>
      <tr><th scope="row">MQA-XXL</th><td>0.24</td><td>43.0</td><td>46.9</td><td>28.5</td></tr>
    </tbody>
  </table>
</div>

摘要的 ROUGE-1 看单词重合，翻译的 BLEU 看一组短语的匹配。GQA-8-XXL 相对 MHA-Large 每样本少 0.09 秒，三项得分都更高。这支持在该硬件配置下比较两个部署方案。要估计共享本身的代价，则应回到同为 XXL 的后三行。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定解码长度逐步增大批量，看速度差是否随缓存流量扩大。若短输入上也同比加速，应再查算子实现。</p>

## 对 Qwen 的含义

Qwen2-7B 有 28 个查询头和 4 个 KV 头，Qwen3-235B-A22B 为 64 和 4。两者每组分别有 7 和 16 个查询头。固定其他配置时，KV 存储可按头数比例缩小，但每个查询仍需计算分数。要测实际收益，应分开报告长输入的预填充时间和逐步解码时间。

---

论文原文 · [arXiv 2305.13245v3](https://arxiv.org/pdf/2305.13245v3)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
