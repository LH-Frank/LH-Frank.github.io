---
layout: page
title: "Qwen2.5｜18T 语料怎么选，DPO 和 GRPO 怎么分工"
permalink: /technical-reports/qwen2-5/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2412.15115v2](https://arxiv.org/pdf/2412.15115v2)

Qwen2 放宽过滤阈值曾经收效有限。Qwen2.5 用了更多数据，但理解这次扩展需要追踪三个决定：哪些材料能进训练集，哪些回答适合提前判分，哪些问题值得让当前模型反复尝试。

## 用上一代模型重排语料

第 3.1 节描述了 Qwen2-Instruct 的两种职责。先评估单条内容质量，再按领域分类，对重复度高的网页类别降采样，补足科技与研究资料。与此同时，训练集吸收 Math 和 Coder 分支的数据，由通用和数学模型合成部分样本，再用不同奖励模型过滤。

这解释了为什么 7T 与 18T 不能直接拿来拟合规模规律。若要分开数量和选择效应，需要同一批原始材料、相同训练 token 数，分别只启用质量筛选、领域重采样和合成数据。尤其要检查低资源语言是否被强势语言的评分偏好误删。

## 规模实验想预测什么

第 3.2 节在 44M 到 14B 的稠密模型，以及激活参数 44M 到 1B 的 MoE 上试验，数据量覆盖 0.8B 到 600B token。先估计不同模型规模与训练量对应的学习率、批量，再预测最终损失。这样做避免把某种架构没调好的超参数误认成架构缺陷。将小规模拟合推到最终模型时仍存在外推误差。

## 同一个问题可以贡献两类训练信号

假设有道编程题，八个答案中三个通过全部测试。离线流程可以先用测试构造正负对。在线流程还可以观察这一轮不同答案的相对表现，优先训练当前模型已有部分成功、仍有改进空间的问题。

| 阶段 | 报告披露的设计 | 主要作用 |
| --- | --- | --- |
| SFT | 超过百万样本 | 给出任务和回答示范 |
| 离线 DPO | 约 15 万对，训练一轮 | 利用可预先复核的对错 |
| 在线 GRPO | 每题采样 8 个回答，评分方差较高的问题优先 | 从当前策略的组内差异学习 |

高方差也可能来自奖励模型不稳定。若同一答案再次评分就大幅变化，优先采样这道题会放大噪声。复评分歧和组内回答差异应分开观察。

## Turbo 的长度配置不能套到全部型号

普通型号末期训到 32K，Turbo 逐步训到 256K，后者每档混入 60% 较短序列。表 17 的 LV-Eval 中，7B-Instruct 在 32K 关闭或开启外推都是 49.7，128K 则为 13.6 和 41.1。相同设置下 72B 为 27.0 和 50.9。两种规模都受益，但关闭外推后的落差也说明模型大小无法替代位置处理。

## 相关论文笔记

[Chinchilla]({{ '/blogs/pre-training/chinchilla/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }}) · [DeepSeekMath]({{ '/blogs/alignment/deepseekmath/' | relative_url }}) · [Online Merging Optimizers]({{ '/blogs/alignment/online-merging-optimizers/' | relative_url }}) · [YaRN]({{ '/blogs/long-context/yarn/' | relative_url }}) · [Dual Chunk Attention]({{ '/blogs/long-context/dual-chunk-attention/' | relative_url }}) · [DoReMi]({{ '/blogs/pre-training/doremi/' | relative_url }})

同系列阅读 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }})

</div>
