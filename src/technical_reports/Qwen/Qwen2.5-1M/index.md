---
layout: page
title: "Qwen2.5-1M｜训到 256K 后，怎样读完一百万 token？"
permalink: /technical-reports/qwen2-5-1m/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2501.15383v1](https://arxiv.org/pdf/2501.15383v1)

读入一百万 token 涉及三笔成本。模型要学会处理相距很远的证据，推理时要能表示训练范围以外的位置，预填充还要在可接受的时间内完成。这三件事在报告中分别用训练阶段对照、位置映射和稀疏计算处理。

## 把训练长度和测试长度分开

模型从 Qwen2.5 的中间权重起步，经历 4K、32K、64K、128K、256K 五档训练。后三档各用 75% 当前最长序列和 25% 较短序列。表 2 把 14B 模型的不同训练检查点放回同一个 128K 测试，因而能看到延长课程的实际作用。

| 训练至 | RULER 4K | RULER 128K |
| --- | ---: | ---: |
| 32K | 96.8 | 37.6 |
| 64K | 96.5 | 56.0 |
| 128K | 96.5 | 83.8 |
| 256K | 95.6 | 87.6 |

最大增量出现在训练覆盖到测试长度时。最后一档对 128K 仍有收益，对 4K 却小幅下降。各阶段还改变了 RoPE 基频并追加训练量，这张表不能独立给出增加序列长度的因果效应。

## DCA 负责位置，稀疏预填充负责算量

DCA 保留块内相对位置，对邻块边界和更远历史分别映射。YaRN 配合外推。即使位置可用，全部点积仍很昂贵。报告在预填充采用 MInference 思路，利用注意力图上的纵列和斜线寻找重要位置，再分块控制工作区大小。

图 6 专门选用对信息丢失较敏感的 7B 模型。直接套用原始稀疏方案，超过 400K 后部分检索准确率降到 60% 或更低。选择关键位置时改用连续相对位置并细化稀疏配置，恢复了大部分检索表现，报告称预填充约加速四倍。这个数字不适用于整段对话的每一步生成。

## 为什么后训练还用短题

长文本预训练和指令训练之后，离线强化学习复用了不超过 8K 的短样本。表 3 的 LongBench-Chat 中，7B 从 7.32 到 8.08，14B 从 8.56 到 8.76。短样本有机会改善跨长度共享的回答习惯，但这项对照没有移除之前的长文本课程。它无法证明只靠短题就能学会百万长度检索。

## 相关论文笔记

[RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }}) · [YaRN]({{ '/blogs/long-context/yarn/' | relative_url }}) · [Dual Chunk Attention]({{ '/blogs/long-context/dual-chunk-attention/' | relative_url }}) · [MInference]({{ '/blogs/long-context/minference/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }})

同系列阅读 · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})

</div>
