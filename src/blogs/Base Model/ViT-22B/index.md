---
layout: post
title: "ViT-22B｜QK-Norm 为什么要放在点积之前？"
description: "借视觉模型的发散实验，解释 Qwen3 对注意力分数尺度的控制。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/vit-22b/
---

<div id="study" class="reading-point"></div>

## 一个分数变大，其他位置就消失了

假设注意力里只有两个位置，分数分别为 2、1。softmax 后第一项约占 73%。如果两个分数同比扩大到 20、10，第一项超过 99.99%。内容排序没变，第二项几乎得不到权重。训练中如果许多头都这样变尖，模型就很难利用其他位置。

注意力已经除以头维度的平方根，但它修正的是维度相关的典型尺度。投影权重随训练增长，查询和键的范数仍然可能漂移。输入残差流已经归一化，也不保证经过两次不同的线性投影后尺度依旧合适。

<div id="mechanism" class="reading-point"></div>

## 两条计算支路在哪里汇合

{% include paper-figure.html id="vit-22b-fig-2" %}

输入先经过归一化，注意力与前馈从同一表示并行计算，再一起加回残差。注意力侧额外处理投影后的 Q、K，限制点积的尺度。并行连接关心的是矩阵运算能否合并，QK 归一化关心的是训练中分数会不会失控。

**为什么保留 V。** 注意力先把 Q 和 K 的点积变成权重，再用这组权重汇总 V。只改前两条投影，可以直接观察权重是否仍过度集中，同时保留承载图像内容的值向量。若把 V 也一起归一化，输出尺度同时改变，训练恢复后便很难定位起作用的步骤。

<div id="comparison" class="reading-point"></div>

## 先在 8B 上检查失稳，再看 22B 的迁移

{% include paper-figure.html id="vit-22b-fig-1" %}

ViT-22B 团队在约 8B 的视觉模型上观察到数千步后训练发散。原文图 1 将大幅增长的注意力分数和接近零的注意力熵联系起来。在点积前分别对投影后的 Q、K 施加 LayerNorm，改变了这条失稳路径。缩小模型做压力试验的好处是，可以在可承担的预算下复现失败和对照。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 冻结视觉骨干，224 像素，线性分类准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2302.05442v1#page=6">表 2 · 冻结视觉骨干，224 像素，线性分类准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">骨干</th><th scope="col">ImageNet</th><th scope="col">ImageNet-v2</th><th scope="col">ObjectNet</th></tr></thead>
    <tbody>
      <tr><th scope="row">ViT-G/14</th><td>88.98</td><td>81.32</td><td>69.55</td></tr>
      <tr><th scope="row">ViT-e/14</th><td>89.26</td><td>82.51</td><td>71.54</td></tr>
      <tr><th scope="row">ViT-22B</th><td>89.51</td><td>83.15</td><td>74.30</td></tr>
    </tbody>
  </table>
</div>

22B 比 e/14 在 ObjectNet 多 2.76 个百分点，在 ImageNet 只多 0.25。改变视角和背景的测试更能拉开差距。两者模型规模和训练方案都不同，这张表检验最终表示能否迁移，无法把增量归给 QK 归一化。

### 只把静态表示交给时间模型

表 6 把每帧送进冻结的视觉骨干，另训一个小型 Transformer 汇总帧表示。Kinetics-400 与 Moments in Time 都要求识别视频中的动作或事件。选 ViT-e 作参照，是因为它同样在 JFT 上预训练，也冻结了逐帧提取器。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · 视频分类准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2302.05442v1#page=11">表 6 · 视频分类准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">视觉骨干</th><th scope="col">Kinetics-400</th><th scope="col">Moments in Time</th></tr></thead>
    <tbody>
      <tr><th scope="row">ViT-e</th><td>86.5</td><td>43.6</td></tr>
      <tr><th scope="row">ViT-22B</th><td>88.0</td><td>44.9</td></tr>
      <tr><th scope="row">CoCA</th><td>88.0</td><td>47.4</td></tr>
    </tbody>
  </table>
</div>

与 ViT-e 相比，两项分别提高 1.5 和 1.3 个百分点。CoCA 在第二项上高出 2.5 个百分点，但它还保留了池化前的空间特征，并使用更高分辨率。若要判断瓶颈是视觉主干还是逐帧汇总时丢了空间信息，应在同一骨干上分别输入池化前后的特征。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同规模下控制 QK 归一化，记录首次低熵头出现的步数。再用存活至同一步的模型比较迁移，避免只比较幸存者。</p>

## 迁移到语言模型时要保留哪些限定

Qwen3 报告引用这篇论文解释 QK-Norm，同时移除了 QKV 偏置。视觉实验支持干预的位置和动机，具体归一化算子与偏置收益必须看各自实现。可在同一语言主干上交叉开关偏置和 QK-Norm，观察最大分数、各头熵、梯度尖峰与验证损失的先后变化。这样才有机会区分训练稳定性与最终能力。

---

论文原文 · [arXiv 2302.05442v1](https://arxiv.org/pdf/2302.05442v1)

相关报告 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
