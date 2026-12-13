---
layout: post
title: "Chinchilla｜算力固定时，应该增加参数还是多读数据？"
description: "理解等计算量曲线，以及 Qwen2.5 为什么还要预测学习率和批量。"
topic: Pre-training
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/pre-training/chinchilla/
---

## 一个固定预算的选择

对稠密 Transformer 的粗略估计，训练计算量与参数量 N 和训练 token 数 D 的乘积近似成正比。若预算不变，参数翻倍往往意味着能读的数据接近减半。只比较训练步数相同的两款模型，会让较大模型天然获得更多计算。

## 为什么要画多条等计算量曲线

Chinchilla 团队训练了四百多个不同规模的模型。原文第 3 节从训练曲线、固定计算预算的切片，以及参数和数据共同决定损失的拟合模型三个角度估计最优分配。固定一档算力后，模型太小会受容量限制，太大又可能训练不足。把各档最低点连起来，才得到随预算变化的建议。

作者用约 70B 参数、1.4T token 的 Chinchilla 与约 280B 参数、300B token 的 Gopher 做大规模验证。前者在相近算力下表现更好。由此常被提取出的每参数约 20 个 token，依赖语料、架构与优化目标。长期部署还要考虑每次推理成本，最佳选择可能进一步偏向小模型。

## 用这个框架读 Qwen

Qwen2.5 第 3.2 节先估计不同模型和数据规模的学习率与批量，再比较预测损失。Qwen3 推理预训练阶段又调整了语料与学习率。把几个发布型号直接画成规模曲线会把这些差异混进去。对于 MoE，激活参数影响每步计算，总参数影响存储和容量，通信也有额外成本。套用稠密模型的单一参数量会漏掉关键变量。

---

论文原文 · [arXiv 2203.15556v1](https://arxiv.org/pdf/2203.15556v1)

相关报告 · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen3-Embedding]({{ '/technical-reports/qwen3-embedding/' | relative_url }})
