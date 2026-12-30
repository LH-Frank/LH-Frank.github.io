---
layout: post
title: "技术报告 Computer Vision|Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
description: "从 56 × 56 的特征图算到 7 × 7，把固定窗口、填充移窗、循环移窗和逐点滑窗放回各自的对照。"
archive_title: "Swin Transformer｜移窗提高精度，13% 的加速又从哪里来？"
topic: Computer Vision
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /blogs/computer-vision/swin-transformer/
---

Ze Liu 等 · [ICCV 2021 最佳论文](https://iccv2021.thecvf.com/iccv-2021-paper-awards) · [作者实现](https://github.com/microsoft/Swin-Transformer) · [arXiv:2103.14030v2](https://arxiv.org/abs/2103.14030v2) · [原文 PDF](https://arxiv.org/pdf/2103.14030v2)

## Summary

Swin-T 从固定分窗换成交替移窗，ImageNet-1K 分类准确率从 80.2% 升到 81.3%，V100 吞吐却从每秒 770 张变成 755 张。论文同时说加速了 13%。分母换成每秒 670 张的填充移窗实现，这两件事就能同时成立。

这篇 ICCV 2021 最佳论文由 Ze Liu 等提出。下文按作者 2021 年 8 月 17 日的 v2 版核对架构、表格和实验设置。

## 领域问题

一辆车横跨两块窗口时，固定窗左侧能看到车头，右侧能看到车尾。同一分辨率下反复使用同一组局部窗口，这两侧无法通过窗内注意力直接交换信息。让每个位置都读全图能解决这个问题，但长宽翻倍会让全局注意力分数项增加到原来的十六倍。

<div id="study" class="reading-point"></div>

## 研究动机

检测既需要精细边缘，也要知道一组部件是否属于同一物体。Swin 分两个尺度处理这个需求。在同一级内，用下一层的窗口连接上一层被分开的邻居。到级与级之间，再把邻近位置并成一个更粗的表示，供多尺度检测头使用。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="swin-fig-3" %}

**从像素到四级特征。** 第一层把每个 4 × 4 的 RGB 图块展成 48 个数，在 Swin-T 中投影为 96 维。每次降采样先拼接相邻 2 × 2 个位置，把 4C 维映射到 2C 维。因此位置数变成四分之一，通道翻倍。分类时在末级做全局平均和线性分类，检测或分割可以取多级特征。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="据图 3a 和第 3.3 节复算 · Swin-T，输入 224 × 224，窗口边长 7">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2103.14030v2#page=4">据图 3a 和第 3.3 节复算 · Swin-T，输入 224 × 224，窗口边长 7 ↗</a></caption>
    <thead><tr><th scope="col">级别</th><th scope="col">空间尺寸</th><th scope="col">通道</th><th scope="col">块数</th><th scope="col">每层窗口数</th></tr></thead>
    <tbody>
      <tr><th scope="row">1</th><td>56 × 56</td><td>96</td><td>2</td><td>64</td></tr>
      <tr><th scope="row">2</th><td>28 × 28</td><td>192</td><td>2</td><td>16</td></tr>
      <tr><th scope="row">3</th><td>14 × 14</td><td>384</td><td>6</td><td>4</td></tr>
      <tr><th scope="row">4</th><td>7 × 7</td><td>768</td><td>2</td><td>1</td></tr>
    </tbody>
  </table>
</div>

**一个块里先做什么。** 归一化后计算窗内多头自注意力，再接残差。第二次归一化之后通过两层带 GELU 的感知机，再做一次残差相加。连续两个块分别使用规则分区 W-MSA 和移位分区 SW-MSA。第一层的 3,136 个位置在全局注意力下每头产生 9,834,496 个分数。64 个窗口各做 49 × 49，只剩 153,664 个。分数项缩小 64 倍，线性投影和感知机仍要处理所有位置。

**移窗如何接通两侧。** 以一行 14 个位置为例，编号从 0 开始。原窗口覆盖 0–6、7–13。移位 3 个位置后，中间的窗口覆盖 3–9，原先相隔一道边界的 6 与 7 现在可以直接注意到彼此。二维情形同时沿行列移动。末级 7 × 7 已经只剩一个窗口，跨窗问题主要发生在前面几级。

{% include paper-figure.html id="swin-fig-4" %}

**循环移位与掩码。** 直接按新边界切会得到许多尺寸不齐的小窗。对 14 × 14 特征图，直接补齐要算 3 × 3 个窗口，原先只有 2 × 2 个。循环移位把左上角移出的部分放回另一侧，再按四个规整窗口批量计算。对于被拼在一起、原图却不相邻的位置，注意力掩码在 softmax 前排除它们。计算结束再反向移回。拿上面的一维例子说，13 和 0 被拼到一起，也不能直接互看。

**相对位置偏置。** 在内容相似度 `QKᵀ/√d` 上加一项由行、列位移查得的偏置。7 × 7 窗口每轴位移从 −6 到 6，共 13 × 13 = 169 种。每头用这些参数生成 49 × 49 的偏置矩阵。两个不同位置对只要方向和距离相同，就共享一项。它解决的是相对位置如何影响打分，前面的掩码解决的是这对位置能否相连。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 只改变跨窗连接

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · Swin-T，同一任务列内比较，ImageNet-1K top-1 %、COCO AP 与 ADE20K mIoU 均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2103.14030v2#page=8">表 4 · Swin-T，同一任务列内比较，ImageNet-1K top-1 %、COCO AP 与 ADE20K mIoU 均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">分区</th><th scope="col">分类</th><th scope="col">框 AP</th><th scope="col">掩码 AP</th><th scope="col">mIoU</th></tr></thead>
    <tbody>
      <tr><th scope="row">固定窗口</th><td>80.2</td><td>47.7</td><td>41.5</td><td>43.3</td></tr>
      <tr><th scope="row">交替移窗</th><td>81.3</td><td>50.5</td><td>43.7</td><td>46.1</td></tr>
    </tbody>
  </table>
</div>

分类用最高分标签是否正确评分。COCO 接 Cascade Mask R-CNN，在多个 IoU 阈值上评估框和实例掩码的平均精度。ADE20K 接 UperNet，对语义类别分别算交并比再平均。移窗使分类高 1.1 个百分点、框高 2.8 AP、掩码高 2.2 AP、分割高 2.8 mIoU。四列都朝同一方向变化，但量纲不同，不能把 2.8 除以 1.1 当成检测收益是分类的几倍。

### 内容分数和相对位置各自贡献什么

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 其余行 · 保留移窗，指标与上表相同，均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2103.14030v2#page=8">表 4 其余行 · 保留移窗，指标与上表相同，均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">位置方案</th><th scope="col">分类</th><th scope="col">框 AP</th><th scope="col">掩码 AP</th><th scope="col">mIoU</th></tr></thead>
    <tbody>
      <tr><th scope="row">无位置项</th><td>80.1</td><td>49.2</td><td>42.6</td><td>43.8</td></tr>
      <tr><th scope="row">绝对位置</th><td>80.5</td><td>49.0</td><td>42.4</td><td>43.2</td></tr>
      <tr><th scope="row">绝对与相对并用</th><td>81.3</td><td>50.2</td><td>43.4</td><td>44.0</td></tr>
      <tr><th scope="row">相对偏置，去掉内容点积</th><td>79.3</td><td>48.2</td><td>41.9</td><td>44.1</td></tr>
      <tr><th scope="row">相对偏置与内容点积</th><td>81.3</td><td>50.5</td><td>43.7</td><td>46.1</td></tr>
    </tbody>
  </table>
</div>

只用绝对位置比完全不加位置项多 0.4 个分类点，三个密集预测指标却略低。最后两行固定相对偏置，恢复内容点积后，框 AP 高 2.3。相邻位置通常相关，但同样的相对方向也可能横跨物体边界，内容仍然能帮助决定该向谁取信息。

### 加速的分母是什么

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · V100，前两列为 Swin-T 各阶段注意力耗时毫秒 ↓，后三列为整网每秒图像数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2103.14030v2#page=8">表 5 · V100，前两列为 Swin-T 各阶段注意力耗时毫秒 ↓，后三列为整网每秒图像数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">实现</th><th scope="col">第一级</th><th scope="col">第四级</th><th scope="col">Tiny</th><th scope="col">Small</th><th scope="col">Base</th></tr></thead>
    <tbody>
      <tr><th scope="row">逐点滑窗，朴素</th><td>122.5</td><td>7.6</td><td>183</td><td>109</td><td>77</td></tr>
      <tr><th scope="row">逐点滑窗，专用内核</th><td>7.6</td><td>1.8</td><td>488</td><td>283</td><td>187</td></tr>
      <tr><th scope="row">固定窗口</th><td>2.8</td><td>0.9</td><td>770</td><td>444</td><td>280</td></tr>
      <tr><th scope="row">移窗，填充</th><td>3.3</td><td>2.2</td><td>670</td><td>371</td><td>236</td></tr>
      <tr><th scope="row">移窗，循环移位</th><td>3.0</td><td>1.0</td><td>755</td><td>437</td><td>278</td></tr>
    </tbody>
  </table>
</div>

固定窗口对循环移窗，`755 / 770 − 1 ≈ −1.95%`，可用于估计换取跨窗连接的吞吐代价。两种移窗实现对比，`755 / 670 − 1 ≈ 12.69%`，这才是论文中约 13% 的来源。和专用滑窗内核比，吞吐约为 1.55 倍。逐点滑窗让每个查询各有邻域，分窗则让一组查询共享相同的键和值。

[表 6](https://arxiv.org/pdf/2103.14030v2#page=9) 还报告逐点滑窗的分类为 81.4%，略高于移窗的 81.3%，框 AP 为 50.2，略低于移窗的 50.5。若两种局部连接的质量都够用，硬件上哪一种能够高效批处理就很重要。V100 的吞吐数值需要在目标设备上重新量。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定权重、输入批量和数值精度，先逐元素比对填充与循环移位的输出，再分别计时移位、掩码构造、注意力和整网。额外测一组边长不能整除窗口大小的输入。本文检查了窗口数量、邻接关系和吞吐比，未执行 GPU 测速。</p>

与 [MAE 的可见图块编码](/blogs/computer-vision/mae/) 对读时要留意时间单位。MAE 测整次预训练的小时数，Swin 表 5 测每秒通过网络的图片数。
