---
layout: post
title: "技术报告 Computer Vision|Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"
description: "用三个尺度推演残差量化，对读表 1 与表 3，检查拒绝采样和最后一行的差值。"
archive_title: "VAR｜十轮生成一张图，1.73 的 FID 还用了什么？"
topic: Computer Vision
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/computer-vision/var/
---

Keyu Tian 等 · [NeurIPS 2024 主赛道最佳论文](https://blog.neurips.cc/2024/12/10/announcing-the-neurips-2024-best-paper-awards/) · [会议版原文](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a24e284b187f662681440ba15c416fb-Paper-Conference.pdf) · [作者预印本备用入口](https://arxiv.org/abs/2404.02905)

## Summary

VAR 让模型一轮预测同一尺度的整张词元图。论文在 ImageNet 256 × 256 上只用十轮就完成了生成。读成绩时要再看模型名末尾的两个字母。表 1 中 VAR-d30 得到 **1.92**，带 `-re` 的版本用了拒绝采样，得到 **1.73**。

## 领域问题

把 16 × 16 的词元图从左到右排成一行，自回归模型要做 256 次连续决策。第一行最右侧和第二行最左侧在序列里紧挨着，在图里却相隔很远。反过来，竖直相邻的两个位置要隔 16 步才能轮到下一行。顺序既限制并行，也给图像引入了一个人为的方向。

<div id="study" class="reading-point"></div>

## 研究动机

一张小图已经可以看出天空在上、地面在下。若先把这个结构传给所有位置，下一轮可以同时细化各处，而不必等待左邻先画完。难点在于下一张图该预测什么。每个尺度都独立画一次原图，容易反复描述同一块背景。算法 1 让细尺度主要编码前面还没解释掉的部分。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="var-fig-2" %}

第一阶段训练多尺度量化自编码器。把编码特征缩到当前尺度，在共享的 4096 项码本中查找离散表示。查回向量后，将它放大到最终特征图的大小，经过对应卷积，再从当前残差中减去。下个尺度处理剩余部分。解码时按算法 2 逐层加回各次贡献，最后交给图像解码器。

假设某个位置的目标特征是一维的 0.83。粗层重建 0.60，剩 0.23。中层补 0.20，细层补 0.02，最终得到 0.82。这里用标量演算残差，真实模型在整张特征图上进行向量量化和卷积。

第二阶段沿用这些离散表示，训练自回归 Transformer。图 4 用三张小图说明输入和预测如何错开。类别向量提供起点，已知的粗尺度表示插值到下一尺度作为输入。块状因果掩码阻断未来尺度，同一块里的位置能交换已知输入，训练目标用交叉熵。它们没有拿到本轮要预测的真实标签。

| 第几轮 | 已经生成的内容 | 这一轮同时预测 |
| --- | --- | ---: |
| 1 | 类别条件 | 1 × 1 |
| 2 | 第一层粗图 | 2 × 2 |
| 3 | 前两层累计表示 | 3 × 3 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

这个教学例子共预测 14 个位置，多于只预测最后一层的 9 个位置，却只需等待 3 轮。实际十轮设置同理。它减少了串行依赖，单轮工作量仍随分辨率变化。

<div id="comparison" class="reading-point"></div>

## 实验分析

论文表 3 的前两行都没有使用 AdaLN。以标准逐词元生成作基线，先看不依赖后续筛选时，整套多尺度表示和生成顺序能改变多少。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 起始对照，ImageNet 类别生成，不含后续筛选">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/9a24e284b187f662681440ba15c416fb-Paper-Conference.pdf#page=34">表 3 起始对照，ImageNet 类别生成，不含后续筛选 ↗</a></caption>
    <thead><tr><th scope="col">生成方式</th><th scope="col">参数量</th><th scope="col">FID ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">逐词元</th><td>227M</td><td>18.65</td></tr>
      <tr><th scope="row">VAR-d16</th><td>207M</td><td>5.22</td></tr>
    </tbody>
  </table>
</div>

表 3 前两行都未使用引导与 Top-k，FID 相差 13.43。这个比较比直接引用 1.73 更接近生成顺序问题，但同时替换了量化表示与规模。FID 衡量图像特征分布，无法证明十轮就比其他方案快相同倍数。

表 1 把规模扩大和生成后筛选列得更清楚。下表均为类别条件生成，FID 越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · ImageNet 256×256 类别条件生成，FID ↓、召回率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/9a24e284b187f662681440ba15c416fb-Paper-Conference.pdf#page=7">表 1 · ImageNet 256×256 类别条件生成，FID ↓、召回率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">轮数</th><th scope="col">FID</th><th scope="col">召回率</th></tr></thead>
    <tbody>
      <tr><th scope="row"><a href="/blogs/computer-vision/dit/">DiT-XL/2</a></th><td>250</td><td>2.27</td><td>0.57</td></tr>
      <tr><th scope="row">VAR-d16</th><td>10</td><td>3.30</td><td>0.51</td></tr>
      <tr><th scope="row">VAR-d30</th><td>10</td><td>1.92</td><td>0.59</td></tr>
      <tr><th scope="row">VAR-d30-re</th><td>10</td><td>1.73</td><td>0.60</td></tr>
    </tbody>
  </table>
</div>

普通 d30 与带拒绝采样的版本相差 0.19。表 3 最后一行只写扩大模型规模，却给出了 1.73。引用该数字时我采用表 1 明示的筛选条件。还有一处算术出入，表 3 和相邻正文把相对 18.65 的降幅写成 16.85，按印出的两端重算为 **16.92**。这个差异不改变排序。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在同一量化器上固定尺度总数与参数量，只切换尺度内并行或顺序预测。成对记录局部纹理一致性、FID 与单图耗时。</p>

若系统只能返回第一次生成的样本，应先看没有额外筛选的行。若允许多次生成后筛选，则要把所有候选的生成和选择时间计入每张交付图的成本。十轮描述的是单条生成路径的深度，无法独自回答这一成本问题。本文复核了会议版表格和算例，没有复测速度。
