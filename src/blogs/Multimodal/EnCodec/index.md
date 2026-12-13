---
layout: post
title: "EnCodec｜多个码本怎样逐层补回声音细节？"
description: "从残差向量量化到听感实验，解释 Qwen Omni 中语音编码和生成的分工。"
topic: Multimodal
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/multimodal/encodec/
---

## 一帧声音为什么有多个编号

编码器先把短时间波形压成向量。第一次量化在码本中找近似向量，把编码结果与原向量的差传给下一级。每一级只拟合上一级没表达好的部分，解码时将各级近似相加。这个过程称作残差向量量化，简称 RVQ。

举例说，每秒 50 帧，每帧用 8 个码本，每个码本 1,024 项，定长索引需要 10 比特。忽略封装和熵编码，码率就是 50 × 8 × 10，即 4,000 比特每秒。这是说明性算例。增加码本会增加每帧要提供的信息，也可能改变生成等待时间。

## 为什么波形误差小还要请人听

EnCodec 将重建、感知与对抗信号结合，并用损失平衡器控制各项目标对梯度的贡献。不同损失的数值量纲差异很大，直接给出相同系数无法保证更新时影响相同。论文在多个码率、语音、带噪语音和音乐上使用 MUSHRA 主观听评，并配合消融。音质评价要覆盖人耳对金属声、失真与背景噪声的感知。

## 和 Qwen Omni 的关系

这是理解神经音频编码的背景论文。Qwen3-Omni 与 Qwen3.5-Omni 披露了多码本、残差编码预测与因果波形重建，不应据此推断它们采用了 EnCodec 的权重或全部训练目标。前代 Qwen2.5-Omni 采用分块声学生成，比较两条路线时，既要测首帧等待，也要在相同文本下测词错误率与听感。

---

论文原文 · [arXiv 2210.13438v1](https://arxiv.org/pdf/2210.13438v1)

相关报告 · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }})
