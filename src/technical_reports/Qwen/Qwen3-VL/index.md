---
layout: page
title: "Qwen3-VL｜DeepStack 传递了哪些图表细节？"
permalink: /technical-reports/qwen3-vl/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2511.21631v2](https://arxiv.org/pdf/2511.21631v2)

给模型一张双轴折线图，答错增长率可能有三条路径。看漏小数点，读错左右坐标轴，或取数正确却套错公式。Qwen3-VL 的视觉编码器、跨层注入和推理训练分别可能影响不同环节。最干净的证据来自固定主干与训练量的 DeepStack 消融。

## 视觉信息在哪里进入语言模型

视觉侧以 SigLIP 2 为起点，适配动态分辨率。除了送入常规视觉序列，还从视觉 Transformer 的三个深度提取特征，经各自的合并模块投影后，加到语言模型前三层里对应的视觉位置。原始 DeepStack 论文堆叠多尺度输入，这里改用同一编码器的中间层。额外路径没有按三倍拉长语言序列，但需要保存中间激活和计算投影。

## 读表 12 要先确认实验模型

作者使用内部 15B-A2B 主干，各预训练 200B token，直接评估验证集，尚未做后训练。这个设置减少了指令数据、RL 和解码习惯对比较的影响。

| 任务 | 基线 | 加入 DeepStack | 分差 |
| --- | ---: | ---: | ---: |
| 全表均分 | 74.7 | 76.0 | +1.3 |
| ChartQA | 81.5 | 83.3 | +1.8 |
| InfoVQA | 71.9 | 74.2 | +2.3 |
| DocVQA | 89.5 | 91.1 | +1.6 |
| TVQA | 80.6 | 80.5 | −0.1 |

这支持多层视觉特征能改善部分文档任务。它没有区分 OCR 与推理，也没有给出所有发布尺寸的预期增幅。一个有用的补充对照是把同一问题配成原图和人工转录表两版，比较两个模型在两版上的差距。

## 视频位置和训练课程一起变了

交错式 M-RoPE 让时间、高度、宽度都覆盖不同频段。视频片段前再加可读的时间戳，避免长时间跨度直接变成稀疏的大位置编号。前者决定相对位置怎样影响注意力，后者提供可直接引用的时刻，代价是占用额外上下文。

表 1 给出了四段课程。先在 8K 仅用 67B token 训练连接模块，再以约 1T token 全量联合训练。随后用约 1T 扩到 32K，最后以 100B 适配 256K。后训练包含指令学习、强到弱蒸馏及强化学习。若想判断时间戳有多少帮助，应固定视频采样和训练长度，再比较准确时间、移除时间与打乱时间三种输入，尤其关注需要计算间隔的题。

## 强化学习为什么剔除两端的题

第 4.4.1 节先用早期 235B-A22B 检查点为每道多模态题采样 16 次，排除全部答错的题。经数据源筛选后约有三万道文本和多模态题。训练各尺寸时再分别采样，去掉通过率超过 90% 的简单题。前一次筛查可学性，后一次按具体模型调整难度。报告采用 SAPO 更新策略。

如果图表里存在模糊刻度，强模型也可能反复读错。过滤能让奖励更容易区分候选，却可能系统性排除最难辨认的图。因此测试集应保留低清晰度、双轴和遮挡样本，单独观察这种筛选对困难输入的影响。

## 相关论文笔记

[DeepStack]({{ '/blogs/vision-language/deepstack/' | relative_url }}) · [SigLIP 2]({{ '/blogs/vision-language/siglip-2/' | relative_url }}) · [RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }}) · [Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [Soft Adaptive Policy Optimization]({{ '/blogs/alignment/soft-adaptive-policy-optimization/' | relative_url }})

同系列阅读 · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
