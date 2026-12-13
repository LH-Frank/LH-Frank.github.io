---
layout: page
title: "Qwen3-Coder-Next｜为什么训练修复代码要重建一个能运行的仓库？"
permalink: /technical-reports/qwen3-coder-next/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2603.00729v1](https://arxiv.org/pdf/2603.00729v1)

函数补全通常给定了编辑位置。仓库修复还要判断改哪个文件、如何复现、现有测试是否覆盖问题。Qwen3-Coder-Next 是 80B 总参数、每步约 3B 激活的模型。它最有启发性的部分是训练任务怎么从一份静态补丁变成能验证的过程。

## 把补丁还原成任务

报告第 2 节描述了约 80 万个可验证的软件工程任务。以真实 PR 路线为例，问题来自关联的 Issue 或 PR 说明，把补丁撤回以恢复修改前的状态，再检索相关文件作为上下文。引入部分无关材料，让模型学习定位。最终编辑既可表示为查找替换，也可表示为 diff。过滤异常样本和基准重叠是避免答案泄漏的必要步骤。

代码能通过测试，说明它满足了测试覆盖的行为。如果数据构建只保留容易运行的仓库，也可能偏向环境简单的任务。应同时记录环境构建成功率和进入训练的任务分布。

## 中期训练先处理数据表示

表 1 比较网页材料整理前后的训练结果。EvalPlus 从 54.38 到 63.09，MultiPL-E 从 36.02 到 48.35，CRUX-Eval 从 57.13 到 58.94。相同处理在生成类任务和执行推断上的收益差异很大。报告还将中间补全改写为对话与查找替换两种格式，使输入包含待修改位置两侧的约束。

监督微调后，团队分别训练网页开发、用户体验、单轮问答和软件工程方向的专门模型，再向一个模型蒸馏。这里的专家是训练阶段的教师，与每层 MoE 路由的前馈模块分属两个层次。

## 打包时切断文档会损失多少信息

中期训练将序列扩展至 262,144 个位置。附录 A.3 的表 13 用相同的 73B token 比较两种打包方式。先拼接再切分时，文档碎片率为 30.2%，平均补丁相似度为 16.68%。尽量让文档完整装入样本后，碎片率降至零，平均相似度升至 17.82%。评测分别给出模型定位、真实位置和真实文件，帮助区分定位错误与编辑错误。补丁相似度不等同于通过测试的比例。

## 比较模型前先固定工具环境

表 4 中，同一模型在 SWE-Bench Multilingual 用 SWE-Agent、MiniSWE-Agent 和 OpenHands 分别得到 62.8、56.2 和 64.3。跨度达 8.1 分。比较训练方法时要统一工具接口、回合预算、测试版本和失败计入规则。否则，看起来像训练进步的分差可能来自工具允许模型看到的反馈。

## 相关论文笔记

[Fill-in-the-Middle]({{ '/blogs/pre-training/fill-in-the-middle/' | relative_url }}) · [Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [Fewer Truncations]({{ '/blogs/pre-training/fewer-truncations/' | relative_url }})

同系列阅读 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})

</div>
