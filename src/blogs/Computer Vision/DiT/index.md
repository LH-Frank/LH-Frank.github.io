---
layout: post
title: "技术报告 Computer Vision|Scalable Diffusion Models with Transformers"
description: "从 32 × 32 的潜变量算起，对照 12 个模型，分清单步计算、采样步数和引导强度。"
archive_title: "DiT｜同样的参数量，切小图块为什么能改善生成？"
topic: Computer Vision
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/computer-vision/dit/
---

William Peebles、Saining Xie · ICCV 2023 · [CVF 会议版](https://openaccess.thecvf.com/content/ICCV2023/papers/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.pdf) · [作者实现](https://github.com/facebookresearch/DiT)

## Summary

一张图给小模型算 1000 步，给大模型算 128 步，哪边更省？DiT 论文第 5.2 节给出一组容易猜错的对照。训练同为 40 万步时，L/2 需要 80.7 TFLOPs，XL/2 只用 15.2 TFLOPs，后者的 FID-10K 还低 2.2。判断生成成本，得把每次前向的开销和需要执行几次放在一起。

这是此次按社区影响力选读的 ICCV 论文。作者公开了代码、权重和采样流程。三年后的 [Ideogram 4.0](/technical-reports/ideogram-4/)仍沿用把潜变量切块、用时间调节 Transformer 的思路，文本条件和训练目标则有变化。

## 领域问题

潜空间扩散先把图像压缩到一张较小的特征图。在不同噪声水平下，去噪网络需要结合类别信息预测该如何还原图像。原有 U-Net 通过多次下采样和上采样混合不同尺度。Peebles 和 Xie 想知道，若主干始终在同一长度的图块序列上计算，怎样花更多算力才值得。

<div id="study" class="reading-point"></div>

## 研究动机

只加宽主干，很难分开“参数变多”和“计算变多”。论文多选了一个可以调的量，即每个词元覆盖的潜空间面积。改变它时，大部分 Transformer 权重形状保持不变。这样就能在近似相同的参数规模下，观察给模型更多空间位置会发生什么。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dit-fig-3" %}

把 256 × 256 的图像编码为 32 × 32 × 4 的潜变量。按边长 p 划分不重叠图块，投影后加入位置编码。若 p 从 4 降到 2，每个词元的原始输入从 64 个数缩到 16 个数，词元总数从 64 增至 256。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.2 节和表 1 · 图块边长与前向开销，位置对数按词元数复算">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/ICCV2023/papers/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.pdf#page=5">第 3.2 节和表 1 · 图块边长与前向开销，位置对数按词元数复算 ↗</a></caption>
    <thead><tr><th scope="col">XL 主干</th><th scope="col">词元数</th><th scope="col">每头位置对</th><th scope="col">单次前向 GFLOPs</th></tr></thead>
    <tbody>
      <tr><th scope="row">XL/4</th><td>64</td><td>4,096</td><td>29.1</td></tr>
      <tr><th scope="row">XL/2</th><td>256</td><td>65,536</td><td>118.6</td></tr>
    </tbody>
  </table>
</div>

前两列根据第 3.2 节计算，末列来自表 1 和第 5.1 节。注意力位置对扩大 16 倍，整网计算量只到约 4.08 倍。线性投影和逐词元前馈层随词元数增长，不能把注意力矩阵的增长率直接套到整网。

时间和类别怎样进来？图 3 比较了加条件词元、交叉注意力、普通 adaLN 和 adaLN-Zero。最后一种让条件向量产生归一化后的平移、缩放，以及两条残差支路的门值。门值从零开始，每个块初始近似原样传递输入，再逐渐学会每一步该写入多少信息。图 5 在 XL/2 上固定主干规模，对比四条 FID 曲线，作者据此选用 adaLN-Zero。

<div id="comparison" class="reading-point"></div>

## 实验分析

图 6 把小、中、大和超大四档主干与三种图块大小交叉成 12 个模型。固定图块时，更宽更深的主干通常更好。固定主干时，缩小图块也改善了 FID。比较相同训练步数时，后者花了更多总算力。图 9 进一步按累计计算量比较，XL/2 需要训练到一定预算后才超过 XL/4。

图 10 改问能否用更多采样步弥补小主干的差距。下表在相同训练步数的检查点上比较生成一张图所需的计算量。FID 越低，生成样本与真实样本在所用特征空间中的分布越接近。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 10 · 固定训练进度后，单张图的采样计算量与 FID-10K ↓">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/ICCV2023/papers/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.pdf#page=9">图 10 · 固定训练进度后，单张图的采样计算量与 FID-10K ↓ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">采样步数</th><th scope="col">TFLOPs／张</th><th scope="col">FID-10K</th></tr></thead>
    <tbody>
      <tr><th scope="row">L/2</th><td>1000</td><td>80.7</td><td>25.9</td></tr>
      <tr><th scope="row">XL/2</th><td>128</td><td>15.2</td><td>23.7</td></tr>
    </tbody>
  </table>
</div>

前者约花了后者 5.31 倍的计算量。这是特定采样器与检查点的比较，不能直接换算成延迟。实践中还要看大模型能否放进显存，以及相同批量下的吞吐量。

### 从 3.22 降到 2.27，丢了哪些样式？

表 2 改用训练 700 万步的 XL/2，在 256 × 256 类别生成上固定 250 步采样，把评测规模扩大到五万张。这里只在这份表内调整引导强度。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2，ImageNet 256 × 256，生成五万张，250 步采样">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/ICCV2023/papers/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.pdf#page=9">表 2，ImageNet 256 × 256，生成五万张，250 步采样 ↗</a></caption>
    <thead><tr><th scope="col">引导强度</th><th scope="col">FID ↓</th><th scope="col">召回率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">1.25</th><td>3.22</td><td>0.62</td></tr>
      <tr><th scope="row">1.50</th><td>2.27</td><td>0.57</td></tr>
    </tbody>
  </table>
</div>

固定 DiT-XL∕2 和采样步数，ImageNet 的 FID 降低 0.95，召回率也下降 0.05。前者偏好生成与真实特征分布接近，后者检查真实样本有多少落在生成分布覆盖范围内。这种取舍与缩小图块增加计算是不同问题。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　用同一批初始噪声扫描引导强度，分别计算常见与罕见视角的召回，并在相同召回水平上比较不同图块大小的 FID。</p>

[VAR 的实验](/blogs/computer-vision/var/)把等待次数压到十轮，做法是改变一次预测的单位。对比两篇文章时，先把图像分辨率、条件类型、采样和筛选策略放回数字旁边。本文复核原表与计算量，未重新训练或生成样本。
