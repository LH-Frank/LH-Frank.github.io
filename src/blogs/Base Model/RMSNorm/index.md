---
layout: post
title: "RMSNorm｜去掉减均值之后，归一化保留了什么？"
description: "从一个两维例子区分缩放与平移，再看前置归一化和 QK-Norm 的不同位置。"
topic: Base Model
lang: zh-CN
date: 2026-12-13
permalink: /blogs/base-model/rmsnorm/
---

## 两个向量就能看出差别

忽略可学习缩放和数值稳定项。向量 (3,4) 的均方根是 √12.5，除以它以后方向不变。把向量翻倍，归一化后的结果相同。若给两个分量都加 10，得到 (13,14)，再做 RMSNorm 就不再是原来的方向。

LayerNorm 会先减去均值。上面两个向量中心化后都是 (−0.5,0.5)，因此它对这种共同平移不敏感。RMSNorm 保留了对正比例缩放的不变性，同时允许整体偏移留在表示中。

## 为什么作者还测试只看一部分通道

论文将无归一化、LayerNorm、RMSNorm 和部分通道估计的 pRMSNorm 放在多个任务和实现里比较。如果只用部分维度仍能估出合适的尺度，就有机会减少统计开销。但若少数通道格外大，固定子集可能失去代表性。

表 2 和表 3 同时列出翻译质量与耗时，并在不同框架下重复测量。运行时间依赖融合内核和设备。早期循环网络的节省比例不能直接套到现代 Transformer。

## 为什么 Qwen3 又加一次归一化

Qwen2 与 Qwen3 的前置归一化控制进入子层的表示尺度。Qwen3 还在查询和键经过各自投影后施加 QK-Norm。输入的均方根即使稳定，某个投影方向仍可能被权重放大。若观察到注意力突然集中，应分别查看残差流、投影后向量和点积分数，才能定位异常出现的位置。

---

论文原文 · [arXiv 1910.07467v1](https://arxiv.org/pdf/1910.07467v1)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
