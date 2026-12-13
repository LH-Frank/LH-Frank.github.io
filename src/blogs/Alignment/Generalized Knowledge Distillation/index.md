---
layout: post
title: "在线蒸馏｜为什么学生写错以后，教师的分布更有用？"
description: "比较标准答案、教师答案和学生轨迹三种前缀，解释 Qwen3-8B 的训练对照。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/generalized-knowledge-distillation/
---

## 学生会走到教材里没有的地方

一道增长率题中，学生第一步就把分母写成了本期值。若训练时一直给它正确的上文，它学到的是如何沿正确轨迹继续，很少练习在已有错误的情况下修正。生成时每一步都依赖自己写出的历史，两种前缀的分布因此逐渐分离。

GKD 让学生先生成序列，再让教师在这些位置提供下一词的概率分布。教师可能在某处提高「重新检查」或正确公式的概率。训练改变的是这些前缀下的预测分布，教师并没有为已经写出的错误提供必然可行的恢复路径。

## 原论文图 1 为什么区分三种来源

固定教师，用不同规模的 T5 学生分别在标注答案、教师生成答案和学生自采样答案上学习。把标注前缀换成教师前缀，改变示范内容。再换成学生前缀，则让监督覆盖模型部署时常访问的状态。论文还比较不同散度，因为小模型未必有能力同时拟合教师分布的所有模式。若要隔离前缀来源，必须保持散度和温度一致。

## Qwen3 把两类蒸馏接在一起

先用教师两种回答模式的完整输出做离线蒸馏，再让学生选择模式、生成上文，并在这些上文上对齐教师分布。表 21 中 8B 的 AIME 2025 主分数从离线起点 42.8 提至 65.5，同起点追加 RL 为 55.5。已有教师是这项比较的重要资源。

Qwen3.5-Omni 还用文字条件生成的回答监督语音输入。阅读同名方法时，需要分别确认谁产生前缀、教师看到哪种模态、训练目标是离散答案还是逐位置分布。

---

论文原文 · [arXiv 2306.13649v3](https://arxiv.org/pdf/2306.13649v3)

相关报告 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen3-Coder-Next]({{ '/technical-reports/qwen3-coder-next/' | relative_url }}) · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }})
