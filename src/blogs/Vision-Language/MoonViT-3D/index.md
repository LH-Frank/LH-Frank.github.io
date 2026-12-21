---
layout: post
title: "技术报告 Vision-Language|Kimi K2.5: Visual Agentic Intelligence"
archive_title: "MoonViT-3D｜六帧视频，为什么只省了三倍？"
description: "按 Kimi K2.5 公开实现追踪时间分组、空间重排和视觉占位数，区分抽帧、特征平均与计算成本。"
topic: Vision-Language
lang: zh-CN
date: 2026-12-21 00:00:00 +0800
permalink: /blogs/vision-language/moonvit-3d/
---

Kimi Team · [Kimi K2.5 报告 v2，第 4.2 节](https://arxiv.org/pdf/2602.02276) · [技术报告解读](/technical-reports/kimi-k2-5/) · [Kimi-VL v3，第 2.1 节](https://arxiv.org/pdf/2504.07491)

## Summary

把六帧视频交给 Kimi K2.5，每帧在缩放后都有 28 × 28 个图块。逐帧当图片处理，语言模型会收到 1,176 个视觉位置。按视频处理，只用 392 个。报告写「最多四倍」，这里为什么只有三倍？最后两帧虽然没凑满一组，仍要占一张完整的空间网格。

## 领域问题

假设要回答「鼠标先点了图例，还是先把曲线隐藏了」。隔四帧只留第一帧，可能把点击动作完全删掉。把每帧都交给语言模型，又要为连续不变的背景重复付出上下文空间。能否让视觉编码器先比较相邻帧，再决定交给语言模型多少位置？

## 研究动机

[初代 MoonViT](/technical-reports/kimi-vl/)沿用 [NaViT 的打包思路](/blogs/vision-language/navit/)，让不同长宽比的图各自展平，用分段边界区分样本。投影前把每个 2 × 2 邻域搬到通道维。MoonViT-3D 延续空间重排，同时允许一组相邻帧在视觉塔内交互，图像走同一套权重，时间维长度为 1。

## 方法分析

### 第一步先数抽到的帧

下文核对 Moonshot 发布的 Transformers 实现，固定在提交 **94b44e5**。[预处理配置](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/preprocessor_config.json)给出目标采样率每秒 2 帧，时间分组上限 4，图块边长 14。[视频处理器](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/kimi_k25_vision_processing.py#L64)取目标与原帧率的较小值，按视频长度估计样本数，在首尾帧之间等距取整，然后按顺序每四帧分组。每组另有起始时间提示。

例如原视频 90 帧、每秒 30 帧。抽样数是 90 × 2 ÷ 30 = 6，索引约为 0、18、36、53、71、89。分组得到前四帧和后两帧。这里的时间分组发生在抽样以后，若一次闪烁本来就在采样点之间，后面没有任何特征可供恢复。

### 第二步先交流，再求均值

[模型配置](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json)指定时空注意力和空间合并核 2 × 2。[位置编码和编码器](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/modeling_kimi_k25.py#L277)在多帧情形加入时间位置，按每组的帧数乘以网格高宽确定序列边界。[合并函数](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/modeling_kimi_k25.py#L606)取出这一组，经重排把四个相邻空间位置放在一起，只沿时间轴做平均。

用宽 6、高 4、通道数为 1 的小网格核对索引。四帧连续编号 0 到 95。第一帧左上角四个数是 0、1、6、7，第二帧同一组各加 24。沿四帧求均值后得到 **36、37、42、43**。四个空间位置仍然可区分。实际参与平均的是经过注意力的特征，直接对原图像素求平均会改变整个计算过程。

### 第三步算清最后一组的开销

每个分组输出的位置数是网格高度的一半乘以宽度的一半。下面假定缩放后的网格固定为 28 × 28，只算视觉特征，不含时间提示和媒体标记。

| 抽样帧数 | 每组帧数 | 逐帧位置 | 视频位置 |
| ---: | --- | ---: | ---: |
| 4 | 4 | 784 | 196 |
| 5 | 4 + 1 | 980 | 392 |
| 6 | 4 + 2 | 1,176 | 392 |
| 8 | 4 + 4 | 1,568 | 392 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

只增加第五帧，位置数就翻倍。再加三帧，这个数字保持不变。若各组分辨率不同，应把每组实际网格分别折算后相加。

## 实验分析

报告第 5.1.2 节给出超过 2,000 帧条件下的长视频结果，LVBench 为 75.9，LongVideoBench 为 79.8。这能证明整套系统确实处理了很长的输入。报告没有在同一预算下逐项比较「只抽一帧」「四帧独立编码后平均」「四帧联合编码后平均」。不能把最终成绩都归给时间池化。

还要区分视觉计算和语言上下文。若每帧有 N 个图块，四帧独立全注意力有 4N² 个位置对，一起做全注意力则有 16N² 个。池化在后面才发生。这个数量只描述注意力矩阵的规模，无法预测实际显存峰值或耗时。[DEP 的训练调度](/blogs/pre-training/decoupled-encoder-process/)讨论了不同分辨率让卡间负载不均的问题。

本文用 NumPy 复算了重排和均值，未运行模型。要验证瞬时动作是否保留，可以把同一次点击平移到四个不同的采样位置，另加一组落在采样间隙的对照。先查采样索引，再看时间顺序问答，才能分清事件消失在哪一步。
