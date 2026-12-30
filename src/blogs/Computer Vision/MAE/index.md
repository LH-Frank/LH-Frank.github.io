---
layout: post
title: "技术报告 Computer Vision|Masked Autoencoders Are Scalable Vision Learners"
description: "按 196 个图块复算编码器和解码器的工作量，再用冻结、部分微调和全量微调解释相反的模型排序。"
archive_title: "MAE｜遮掉四分之三的图块，训练为什么只快了 2.8 倍？"
topic: Computer Vision
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /blogs/computer-vision/mae/
---

Kaiming He 等 · [CVPR 2022 最佳论文入围名单](https://cvpr2022.thecvf.com/sites/default/files/CVPR2022-ChairsOpeningMessages.pdf#page=63) · [作者实现](https://github.com/facebookresearch/mae) · [arXiv:2111.06377v3](https://arxiv.org/abs/2111.06377v3) · [原文 PDF](https://arxiv.org/pdf/2111.06377v3)

## Summary

在 128 核 TPU-v3 上训练 ViT-L 800 轮，保持八层解码器不变，把遮挡标记移到编码器之后，耗时从 42.4 小时降至 15.4 小时。若进一步只留一层解码器，11.6 小时就能训练完。两者在 ImageNet 上全量微调只差 0.1 个百分点，冻结特征做分类却差 8.0 个点。决定该不该省下这 3.8 小时，得先知道下游会开放哪些层。

本文选读 CVPR 2022 最佳论文入围作品，图号、数字和附录按作者 2021 年 12 月 19 日的 v3 版本。

## 领域问题

文字里缺一个词，往往要理解句意。图像里缺一个小块，旁边的颜色和边缘有时就足以猜出大半。若保留太多像素，网络容易靠局部连续性过关。遮得很重又引出另一个问题，深编码器是否还要花大部分时间处理那些根本没有内容的位置？

<div id="study" class="reading-point"></div>

## 研究动机

预训练结束后，识别任务保留的是编码器。恢复像素必须知道每个缺口在哪里，编码器却只需理解可见内容及其空间关系。将两件事分开，就能让昂贵的部分先处理短序列，把恢复整幅网格的工作推迟。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="mae-fig-1" %}

**图块与采样。** 224 × 224 的 RGB 图像按 16 × 16 切成 14 × 14 = 196 块，每块有 768 个颜色值。加上与原图位置对应的编码后，打乱图块顺序，按 75% 遮挡率留下 49 块，保存逆排列。保留原坐标很关键，否则两块在序列中相邻，无法判断原来是否隔着整片背景。

**编码器。** ViT-L 使用 24 个宽度 1,024 的块。只数图块，不计类别标记，单头每层注意力分数矩阵从 196² = 38,416 项缩到 49² = 2,401 项。分数矩阵缩小 16 倍。逐位置做的线性投影和前馈层只缩小 4 倍，后面还有完整解码器。

**恢复位置。** 假设四块的打乱顺序为 [2, 0, 3, 1]，为了演算只留两块。把编码结果投到解码宽度后，序列为 [z₂, z₀, M, M]。逆排列 [1, 3, 0, 2] 把它变回 [z₀, M, z₂, M]。两个 M 共享可学习向量，再加各自位置编码才表示不同缺口。整个过程可以用普通的索引操作完成。

**解码与监督。** 默认解码器有八个宽度 512 的块，在全长序列里把可见信息传给遮挡处。最后逐块回归 RGB 值，均方误差只在被遮挡的 147 块上平均。归一化版本在每块内部按均值和方差处理目标。下游移除解码器，用完整图像训练或评估编码器。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 总算量和墙钟时间为什么不成比例

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1a、1c 和表 2 对齐 · ViT-L/16，800 轮，75% 遮挡，ImageNet-1K 验证集 top-1 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2111.06377v3#page=5">表 1a、1c 和表 2 对齐 · ViT-L/16，800 轮，75% 遮挡，ImageNet-1K 验证集 top-1 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">编码器输入</th><th scope="col">解码层</th><th scope="col">微调</th><th scope="col">线性探测</th><th scope="col">训练小时 ↓</th><th scope="col">原表加速</th></tr></thead>
    <tbody>
      <tr><th scope="row">含遮挡标记</th><td>8</td><td>84.2</td><td>59.6</td><td>42.4</td><td>1.0× 基准</td></tr>
      <tr><th scope="row">仅可见块</th><td>8</td><td>84.9</td><td>73.5</td><td>15.4</td><td>2.8×</td></tr>
      <tr><th scope="row">仅可见块</th><td>1</td><td>84.8</td><td>65.5</td><td>11.6</td><td>3.7×</td></tr>
    </tbody>
  </table>
</div>

第一行和第二行只改遮挡标记进入网络的位置。表 1c 的训练算量比是 3.3，时间比是 42.4 / 15.4 ≈ 2.75。两者不必相等，实际运行还涉及访存、并行效率和调度。原文没有给这三项单独计时。第三行同时缩短了解码器。若基线取第二行，它只再快约 1.33 倍。论文另报的 4.1 倍换成了 ViT-H，且作为基准的 119.6 小时由十轮训练外推得到。

### 遮挡比例相同，换个形状还有效吗

{% include paper-figure.html id="mae-fig-5" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1f · 同一 ViT-L/16，未归一化像素目标，ImageNet-1K top-1 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2111.06377v3#page=5">表 1f · 同一 ViT-L/16，未归一化像素目标，ImageNet-1K top-1 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">采样方式</th><th scope="col">遮挡率</th><th scope="col">全量微调</th><th scope="col">线性探测</th></tr></thead>
    <tbody>
      <tr><th scope="row">随机</th><td>75%</td><td>84.9</td><td>73.5</td></tr>
      <tr><th scope="row">连续块</th><td>75%</td><td>82.8</td><td>63.9</td></tr>
      <tr><th scope="row">规则网格</th><td>75%</td><td>84.0</td><td>66.0</td></tr>
      <tr><th scope="row">连续块</th><td>50%</td><td>83.9</td><td>72.3</td></tr>
    </tbody>
  </table>
</div>

前三行固定可见块数量，随机采样在线性探测上比连续遮挡多 9.6 点。大块缺口常让局部目标缺少线索，规则网格又容易保留邻域。作者的图 6 展示连续块时用了 50% 遮挡，直接拿那幅重建图去解释同为 75% 时的差距会混入可见面积差异。最后一行专门保留了这组对照。

### 需要另训一个视觉词表吗

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1d · 其余采用表 1 默认设置，800 轮，ImageNet-1K top-1 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2111.06377v3#page=5">表 1d · 其余采用表 1 默认设置，800 轮，ImageNet-1K top-1 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">重建目标</th><th scope="col">全量微调</th><th scope="col">线性探测</th></tr></thead>
    <tbody>
      <tr><th scope="row">原始像素</th><td>84.9</td><td>73.5</td></tr>
      <tr><th scope="row">块内归一化像素</th><td>85.4</td><td>73.9</td></tr>
      <tr><th scope="row">PCA 表示</th><td>84.6</td><td>72.3</td></tr>
      <tr><th scope="row">离散 dVAE 词元</th><td>85.3</td><td>71.6</td></tr>
    </tbody>
  </table>
</div>

dVAE 需要外部视觉分词器。归一化像素在微调时比它高 0.1 个点，这么小的差距缺少跨种子误差，适合支持“可以省掉分词器”这个工程判断。全量微调让原有特征继续适应分类任务，线性探测只训练一个分类层，检验现有表征是否已把类别分开。

{% include paper-figure.html id="mae-fig-9" %}

图 9 里，MAE 从完全冻结的 73.5% 到只开放最后一个块的 81.0%。在完全冻结时 MoCo v3 更好，允许微调一个或更多块后，排序反转。若产品能调一个块，拿纯线性探测选模型就可能选错。

### 换到定位和分割任务

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4、5 · ViT-L 迁移，COCO 框与实例掩码 AP、ADE20K 类别平均 IoU，均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2111.06377v3#page=8">表 4、5 · ViT-L 迁移，COCO 框与实例掩码 AP、ADE20K 类别平均 IoU，均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">预训练</th><th scope="col">框 AP</th><th scope="col">掩码 AP</th><th scope="col">mIoU</th></tr></thead>
    <tbody>
      <tr><th scope="row">有标签监督</th><td>49.3</td><td>43.9</td><td>49.9</td></tr>
      <tr><th scope="row">MoCo v3</th><td>49.3</td><td>44.0</td><td>49.1</td></tr>
      <tr><th scope="row">BEiT</th><td>53.3</td><td>47.1</td><td>53.3</td></tr>
      <tr><th scope="row">MAE</th><td>53.3</td><td>47.2</td><td>53.6</td></tr>
    </tbody>
  </table>
</div>

COCO 的 Mask R-CNN 检验物体框与实例轮廓，AP 在多个匹配阈值上汇总。ADE20K 的 UperNet 按语义类别平均预测区域和真值的交并比。这组 MAE 使用表 3 的 1,600 轮模型。它比监督基线高 4.0 框 AP，与 BEiT 持平。BEiT 的视觉分词器还用过额外数据，分割结果也有实现来源差异，这张表支持迁移能力的比较，无法隔离是哪一个模块贡献了 4.0 点。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同预训练小时数下，让一层解码器用省出的时间多训练几轮。固定下游数据与增强，分别冻结全部、只开放最后一块、开放全部，再测 COCO 框 AP。本文只检查了图块排列与原表算术，未训练模型。</p>

若部署也要降低注意力开销，可以接着看 [Swin 如何限制每个位置能读到的邻居](/blogs/computer-vision/swin-transformer/)。MAE 的随机遮挡会在普通下游推理时撤掉。
