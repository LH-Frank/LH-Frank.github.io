---
layout: post
title: "RoFormer｜绝对位置的旋转如何变成相对距离？"
description: "从二维旋转推导 RoPE，再看图像行列和视频时间为什么需要分开编码。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/roformer/
---

## 一句文字平移后，哪些关系应保持

把整张表格前面加一段说明，会改变每个数字的绝对序号，却没有改变列名到数字之间的间距。设计位置表示时，希望模型知道先后与距离，同时保留内容本身的匹配关系。

RoPE 将向量维度两两配对。对第 m 个查询和第 n 个键，分别旋转 mθ 和 nθ。计算内积时，左侧旋转矩阵转置相当于反向旋转，于是有

**〈R(mθ)q, R(nθ)k〉 = 〈q, R((n−m)θ)k〉**

若把 m、n 同时加 100，位置项不变。不同维度使用不同频率，较快旋转的维度对邻近变化更敏感，较慢旋转的维度提供长距离变化。内容表示仍可能因前文改变，所以不能从这个恒等式推出整段回答平移不变。

## 为什么要同时测短句和长文本

原论文分别考察翻译、语言建模以及长文本匹配等任务。翻译能检查改变位置计算后常规序列学习是否正常，长文任务则让远距离关系有机会影响指标。若只看长文平均分，局部词序受损也可能被其他收益抵消。代数推导同样不能保证超过训练长度时的可靠性。

## 从一条轴扩到三条轴

Qwen2 末期增加 RoPE 基频，Qwen2-VL 把旋转维度分给时间、行和列，Qwen3-VL 又调整各轴的频段分布。一个简单的诊断是改变表格每行的列数，同时保留两格的垂直距离。展平序号差会改变，二维坐标差保持稳定。比较两种编码在该测试上的错误，能更直接检验空间归纳偏置。

---

论文原文 · [arXiv 2104.09864v5](https://arxiv.org/pdf/2104.09864v5)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }})
