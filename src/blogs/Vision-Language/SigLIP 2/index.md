---
layout: post
title: "SigLIP 2｜整图匹配学得好，为什么还要训练局部特征？"
description: "从图文匹配、区域描述到掩码预测，分析视觉编码器为文档理解提供的信号。"
topic: Vision-Language
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/vision-language/siglip-2/
---

<div id="study" class="reading-point"></div>

## 两张标题相同的图

一张图里蓝线高于红线，另一张恰好相反。配文都只写「两种产品的月销售额」。在这种监督下，依靠标题和大致图形也能识别图文匹配关系。要回答哪个月发生交叉，模型还需要保留颜色、线段和坐标之间的位置对应。

<div id="mechanism" class="reading-point"></div>

## 哪些监督能保留局部位置

{% include paper-figure.html id="siglip-2-fig-1" %}

SigLIP 的成对 sigmoid 目标针对匹配与不匹配图文分别评分。SigLIP 2 在此基础上加入描述生成、区域相关任务、视觉自蒸馏与掩码预测。描述生成要求模型保留能组织成文字的信息，区域任务将词与局部位置绑定，掩码预测让视觉表示利用周围结构补充缺失部分。

**教师看完整画面，学生看局部。** 学生得到裁剪或遮挡后的输入，教师在较完整的视图上产生目标。预测被挡住的补丁，要求学生利用同一幅图内的邻近信息。描述解码器则要求视觉表示能被文字查询读出。两条训练路径把监督从整图配对延伸到图内对应关系。

从一张双折线图看，两种局部任务要求的信息也不同。给出“蓝线上方的转折点”去找区域，需要把文字对回图像坐标。给出框去生成说明，需要先分清框内外的图例和刻度。即使整图配对正确，这两种局部读法也可能一错一对。

<div id="comparison" class="reading-point"></div>

## 为什么不能只报零样本分类

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1、2 · So/14，224 像素。R@1 为正确配对排第一的比例">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.14786v1#page=5">表 1、2 · So/14，224 像素。R@1 为正确配对排第一的比例 ↗</a></caption>
    <thead><tr><th scope="col">任务与指标</th><th scope="col">SigLIP</th><th scope="col">SigLIP 2</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">ImageNet-1k 准确率 ↑</th><td>82.2%</td><td>83.2%</td><td>+1.0 点</td></tr>
      <tr><th scope="row">COCO 文搜图 R@1 ↑</th><td>50.8%</td><td>55.1%</td><td>+4.3 点</td></tr>
      <tr><th scope="row">COCO 图搜文 R@1 ↑</th><td>69.0%</td><td>71.5%</td><td>+2.5 点</td></tr>
      <tr><th scope="row">ADE20K 分割 mIoU ↑</th><td>37.6</td><td>41.8</td><td>+4.2</td></tr>
      <tr><th scope="row">NYUv2 深度 RMSE ↓</th><td>0.576</td><td>0.493</td><td>−0.083</td></tr>
    </tbody>
  </table>
</div>

分类只多 1 个百分点，冻结编码器之后训练分割与深度任务头，却能读出更多局部信息。分割看预测区域和真值的平均交并比，深度看均方根误差。后者相对下降约 14.4%。训练数据与损失都变了，无法把这些差异全部归给掩码。

{% include paper-figure.html id="siglip-2-fig-3" %}

若下游模型只读取最后一层的汇总向量，局部改善未必能传到回答中。因此从编码器到问答模型还需要一次固定语言主干的迁移比较。

### 如果允许更新视觉骨干，定位优势还在吗

表 4 改用 OWL-ViT 做开放词汇检测，按类别文字找出对应物体的位置。AP 汇总不同置信度下的精确率和召回率，APr 只统计 LVIS 的稀有类别。把同尺寸的两代模型放在一起，可以在两种骨干规模上复核变化方向。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 检测微调后的平均精度 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.14786v1#page=10">表 4 · 检测微调后的平均精度 ↑ ↗</a></caption>
    <thead><tr><th scope="col">骨干</th><th scope="col">预训练</th><th scope="col">COCO AP</th><th scope="col">LVIS AP</th><th scope="col">LVIS APr</th></tr></thead>
    <tbody>
      <tr><th scope="row">B/16</th><td>SigLIP</td><td>42.2</td><td>33.0</td><td>31.0</td></tr>
      <tr><th scope="row">B/16</th><td>SigLIP 2</td><td>42.8</td><td>34.4</td><td>32.7</td></tr>
      <tr><th scope="row">So/14</th><td>SigLIP</td><td>44.3</td><td>39.5</td><td>40.9</td></tr>
      <tr><th scope="row">So/14</th><td>SigLIP 2</td><td>45.2</td><td>40.5</td><td>42.3</td></tr>
    </tbody>
  </table>
</div>

两个尺寸上，稀有类分别多 1.7 和 1.4 分，COCO 则多 0.6 和 0.9 分。稀有类提升在两个尺寸上都能看到，但这里更新了检测模型。若想区分初始特征质量与微调适应速度，需要在相同数据上比较冻结与解冻两种训练曲线。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　若把表征逐层读出，局部优势在哪层消失？可用相同容量的任务头比较浅、中、深层，再对比只给汇总向量的结果。</p>

## Qwen3-VL 的两道对照

Qwen3-VL 在 SigLIP 2 基础上继续适配视觉编码器。报告表 11 比较视觉主干，表 12 再研究 DeepStack 注入路径。两表测量不同变量，分差不能相加。对图表可以加一组保持标题不变、只交换图例颜色的反事实样本，分别测视觉特征检索和最终问答是否跟着变化。

---

论文原文 · [arXiv 2502.14786v1](https://arxiv.org/pdf/2502.14786v1)

相关报告 · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }})
