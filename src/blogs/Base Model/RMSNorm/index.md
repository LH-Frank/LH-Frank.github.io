---
layout: post
title: "RMSNorm｜去掉减均值之后，归一化保留了什么？"
description: "从一个两维例子区分缩放与平移，再看前置归一化和 QK-Norm 的不同位置。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/rmsnorm/
---

<div id="study" class="reading-point"></div>

## 两个向量就能看出差别

为什么可以省去中心化，要看希望表示对什么变化不敏感。所有通道一起放大和所有通道加上同一常数，会引起不同的方向变化。

<div id="mechanism" class="reading-point"></div>

### 分母只看均方根时，还能消去哪种变化

{% include paper-figure.html id="rmsnorm-eq-4" %}

忽略可学习缩放和数值稳定项。向量 (3,4) 的均方根是 √12.5，除以它以后方向不变。把向量翻倍，归一化后的结果相同。若给两个分量都加 10，得到 (13,14)，再做 RMSNorm 就不再是原来的方向。

LayerNorm 会先减去均值。上面两个向量中心化后都是 (−0.5,0.5)，因此它对这种共同平移不敏感。RMSNorm 保留了对正比例缩放的不变性，同时允许整体偏移留在表示中。

一个极端输入是 (3, 3)。只除以均方根时，两维约为 (1, 1)。若还减去均值，两维都变成零。相反，对 (3, −3) 两种方法的归一化结果相同。忽略可学习缩放和数值稳定项，这两组向量把删除均值和调整幅度的效果分开了。

<div id="comparison" class="reading-point"></div>

## 为什么作者还测试只看一部分通道

论文将无归一化、LayerNorm、RMSNorm 和部分通道估计的 pRMSNorm 放在多个任务和实现里比较。如果只用部分维度仍能估出合适的尺度，就有机会减少统计开销。但若少数通道格外大，固定子集可能失去代表性。

{% include paper-figure.html id="rmsnorm-fig-1" %}

表 2 和表 3 同时列出翻译质量与耗时，并在不同框架下重复测量。运行时间依赖融合内核和设备。早期循环网络的节省比例不能直接套到现代 Transformer。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · TensorFlow 版 RNNSearch，英德翻译，时间按每千步计">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1910.07467v1#page=6">表 2 · TensorFlow 版 RNNSearch，英德翻译，时间按每千步计 ↗</a></caption>
    <thead><tr><th scope="col">归一化</th><th scope="col">Test14 ↑</th><th scope="col">Test17 ↑</th><th scope="col">秒 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">无</th><td>21.7</td><td>23.4</td><td>399 ± 3.40</td></tr>
      <tr><th scope="row">LayerNorm</th><td>22.6</td><td>23.6</td><td>665 ± 32.5</td></tr>
      <tr><th scope="row">RMSNorm</th><td>22.4</td><td>23.7</td><td>501 ± 11.8</td></tr>
      <tr><th scope="row">pRMSNorm</th><td>22.6</td><td>23.1</td><td>493 ± 10.7</td></tr>
    </tbody>
  </table>
</div>

英德翻译用 SacreBLEU 衡量译文与参考译文的重合。LayerNorm 换成 RMSNorm，每千步省 164 秒。只采样 6.25% 通道再省 8 秒，Test17 却少 0.6 分。后一次时间差也小于两行各自列出的波动数值，需重复计时才能判断是否稳定。

### 同一类网络换框架，节省比例还一样吗

表 3 在 Theano 版 Nematus 和另一份 PyTorch 实现中做相同的英德翻译比较。比较时只在同一框架内用 LayerNorm 作时间基线，Test17 仍然看 SacreBLEU。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · RNNSearch 每千步训练用时，按框架配对">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1910.07467v1#page=7">表 3 · RNNSearch 每千步训练用时，按框架配对 ↗</a></caption>
    <thead><tr><th scope="col">实现</th><th scope="col">归一化</th><th scope="col">Test17 ↑</th><th scope="col">秒 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">Theano</th><td>LayerNorm</td><td>23.8</td><td>988 ± 1.10</td></tr>
      <tr><th scope="row">Theano</th><td>RMSNorm</td><td>23.2</td><td>652 ± 24.1</td></tr>
      <tr><th scope="row">PyTorch</th><td>LayerNorm</td><td>24.3</td><td>857 ± 17.2</td></tr>
      <tr><th scope="row">PyTorch</th><td>RMSNorm</td><td>24.5</td><td>763 ± 16.2</td></tr>
    </tbody>
  </table>
</div>

去掉中心化，Theano 的单段时间少约 34%，PyTorch 只少约 11%。同一个公式在两套实现上并没有固定的加速常数。Test17 在第一组低 0.6，第二组高 0.2，要比较达到相同翻译质量的总时间，还得知道收敛需要多少步。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在激活离群值集中的层轮换采样通道，测尺度估计误差和翻译分数。固定子集可能恰好错过少数大值。</p>

## 为什么 Qwen3 又加一次归一化

Qwen2 与 Qwen3 的前置归一化控制进入子层的表示尺度。Qwen3 还在查询和键经过各自投影后施加 QK-Norm。输入的均方根即使稳定，某个投影方向仍可能被权重放大。若观察到注意力突然集中，应分别查看残差流、投影后向量和点积分数，才能定位异常出现的位置。

---

论文原文 · [arXiv 1910.07467v1](https://arxiv.org/pdf/1910.07467v1)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
