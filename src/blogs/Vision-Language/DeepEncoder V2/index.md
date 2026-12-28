---
layout: post
title: "技术报告 Vision-Language|DeepSeek-OCR 2: Visual Causal Flow"
archive_title: "DeepEncoder V2｜544 个视觉词元为什么占了 545 个位置？"
description: "从六行注意力掩码算到多裁剪输入，对照官方代码中的分隔符，追踪三阶段训练里谁在更新。"
topic: Vision-Language
lang: zh-CN
date: 2026-12-20 00:00:00 +0800
permalink: /blogs/vision-language/deepencoder-v2/
---

Haoran Wei、Yaofeng Sun、Yukun Li · [arXiv 2601.20552v1，第 3–4 节](https://arxiv.org/pdf/2601.20552) · [两代结果对照](/technical-reports/deepseek-ocr-2/)

## Summary

一张整页图加两张局部图，按论文图 4 应得到 256 + 2 × 144 = 544 个视觉词元。按 DeepSeek 发布的 Transformers 实现，图像占位符要准备 **545 个**。多出来的一个是整组视图末尾的分隔向量。若只照论文设置占位长度，排查时先数分隔符，再去看注意力。

## 领域问题

双栏页面按行切图后，左上角下一块可能是右栏的第一句话。读完左栏再读右栏才符合正文顺序。固定网格给出了空间坐标，却没有直接告诉语言解码器哪些片段应当相邻。能否在生成第一个字之前，先让编码器学出一串适合阅读的表示？

<div id="study" class="reading-point"></div>

## 研究动机

[初代 DeepEncoder](/blogs/vision-language/deepencoder/)在压缩后的网格上运行 CLIP。二代把这部分换成以 Qwen2-0.5B 初始化的网络。视觉特征保留双向联系，后面接上等量的可学习查询。查询之间按先后次序传递信息。语言解码器只拿到处理过的查询输出，空间特征依旧可以在编码器每层参与计算。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 看懂式 (1) 的四个分块

{% include paper-figure.html id="deepseek-ocr-2-fig-5" %}

用三个视觉位置 V1–V3 和三个查询 Q1–Q3 做小例子。每行代表正在更新的位置，每列代表可以读取的来源。1 表示可见，0 表示禁止访问。

| 读 | V1 | V2 | V3 | Q1 | Q2 | Q3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | 1 | 1 | 1 | 0 | 0 | 0 |
| V2 | 1 | 1 | 1 | 0 | 0 | 0 |
| V3 | 1 | 1 | 1 | 0 | 0 | 0 |
| Q1 | 1 | 1 | 1 | 1 | 0 | 0 |
| Q2 | 1 | 1 | 1 | 1 | 1 | 0 |
| Q3 | 1 | 1 | 1 | 1 | 1 | 1 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

Q1 从第一层就能读取 V3。Q2 能读 Q1，反方向被挡住。三个查询的初值都是已知参数，所以一层中的三个位置可以并行计算，无需等模型逐个生成查询。它们得到的是特征的加权组合，未必对应三个互不重叠的原图块。

在[官方编码器实现第 335–353 行](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2/blob/aaa02f3811945a91062062994c5c4a3f4c0af2b0/deepencoderv2.py#L335)里，类型 0 对应视觉位置，类型 1 对应查询。实现用加到注意力分数上的掩码，可见位置填 0.0，等价于上表的 1。第 428–465 行按视图选择查询参数，拼接后只取输出的后半段。

### 把局部和全局分别算完

{% include paper-figure.html id="deepseek-ocr-2-fig-4" %}

一幅 768 × 768 的局部图先切成 48 × 48，再经两层卷积降到 12 × 12。144 个视觉位置拼上 144 个查询，编码器内部长度为 288，传出 144 个向量。所有局部图共享同一组查询参数。整页图用另一组 256 个查询，内部长度为 512。

| 视图 | 进入带掩码网络的长度 | 输出向量数 |
| --- | ---: | ---: |
| 两张局部图 | 每张 288 | 288 |
| 一张整页图 | 512 | 256 |
| 视图末尾分隔符 | 不经过该网络 | 1 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

[官方模型实现第 451–495 行](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2/blob/aaa02f3811945a91062062994c5c4a3f4c0af2b0/modeling_deepseekocr2.py#L451)按局部、全局、分隔符的顺序拼接，其中分隔参数拼写为 `view_seperator`。第 819–825 行为这一组向量分配同样数量的占位符。没有局部图时，按同一裁剪路径得到 257 个位置。这里核查的是指定版本的实现，其他推理框架可能自行管理分隔符。

### 三个阶段分别训练什么

第 4.2 节先让视觉侧接轻量解码器，分两个分辨率加载数据，用下一个词元预测训练 4 万步，之后只保留编码器。第二阶段换成最终的 DeepSeek MoE，合并两种分辨率，用多裁剪输入。此时固定 SAM 和卷积，查询所在的网络与语言解码器共同更新 1.5 万步。最后固定整个视觉侧，只训练语言解码器 2 万步。

因此最后一段训练能改变模型如何利用查询，无法继续移动查询参数。作者报告在相同全局批量下最后阶段的训练速度超过原来两倍。这个比较涉及反向传播的范围，不能拿来预测单页推理耗时。

<div id="comparison" class="reading-point"></div>

## 实验分析

我用 NumPy 按图 5 和式 (1) 构造了掩码。若每幅图有 n 个视觉位置，可见的注意力配对数为 2n² + n(n+1)/2。上表是 24 对。局部图是 51,912 对，整页图是 163,968 对。两张局部图加整页共 267,792 对。把三个视图先拼成一张大图再套公式，会凭空加上跨视图连接。这些是逻辑可见的配对数，稠密计算内核仍可能算完整矩阵。

可见性矩阵说明哪些信息有机会传到查询。要知道最终页面读得怎样，还要比较相同评测上的文字和阅读顺序。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="报告第 9 页，OmniDocBench 编辑距离 ↓，相对变化用初代作分母">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.20552v1#page=9">报告第 9 页，OmniDocBench 编辑距离 ↓，相对变化用初代作分母 ↗</a></caption>
    <thead><tr><th scope="col">编码器所在系统</th><th scope="col">文字</th><th scope="col">阅读顺序</th></tr></thead>
    <tbody>
      <tr><th scope="row">初代九裁剪</th><td>0.073</td><td>0.085</td></tr>
      <tr><th scope="row">二代</th><td>0.048</td><td>0.057</td></tr>
    </tbody>
  </table>
</div>

OmniDocBench 顺序编辑距离相对降低约 33%，文字距离相对降低约 34%。两项同步改善与重排假说相容，但顺序指标可能受漏块影响，表中也没有只替换查询掩码的模型。 作者另提到独立编码器加交叉注意力的尝试没有收敛。因果顺序、初始化和优化难度仍未分开。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定视觉塔与每页裁剪，比较双向查询和因果查询。在两组都检出的区域上重算顺序误差，检查提升是否还能保留。</p>

本文完成静态代码核对和掩码演算，未加载模型权重。
