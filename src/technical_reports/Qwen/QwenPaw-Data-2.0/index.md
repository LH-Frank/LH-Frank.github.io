---
layout: page
title: "技术报告 Qwen|QwenPaw-Data 2.0: An Agentic Data System for Reliable and Adaptive Enterprise Analytics"
description: "核对新增的 DataSpace 结果，分开看底座选择、跨任务经验和追问后的交付成功率。"
model: Qwen
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /technical-reports/qwenpaw-data-2/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

QwenPaw-Data Team · 阿里巴巴与香港科技大学（广州） · [arXiv v2](https://arxiv.org/abs/2612.20375v2) · [报告原文](https://arxiv.org/pdf/2612.20375v2)

“把活跃用户改成至少来过两次的人，再把柱状图改成折线图。”两条指令放在同一句话里，却只有一条要求重新查数。第一条让人群、分母和依赖它们的图表一起失效。第二条如果单独出现，已有的按日汇总就够用。

QwenPaw-Data 2.0 讨论的正是这种分界。它是一套可以换用多种底座的分析系统，论文没有发布 Qwen4 的训练配方。[初稿](https://arxiv.org/pdf/2612.20375v1)于 12 月 13 日提交。修订稿于 19 日提交，封面标注 20 日，进入 22 日的 arXiv 公告。逐行对读两版表 2，新增的是 **DataSpace**，其余四项基准的主结果保持一致。

## 一次分析要留下什么

按第 2 至 4 节，DataBridge 把“活跃”这样的业务概念连到计算定义、数据表和适用范围。Skill-Hub 保存通用的分析步骤和检查方法。Host 把这次选用的口径、查询、中间表和成品串起来。Self-Judge 依据需求和执行记录检查结果。看到“SQL 成功执行”时，它还要追问，选中的人群是否符合要求。

一个可操作的判断是检查某项输入有没有变。假如按日明细只保留了总访问量，系统无法从中恢复每人来了几次。即使没有换数据源，也得回到用户粒度。具体例子见[追问后的依赖检查](/blogs/agents/analysis-dependencies/)。

## 90.33% 与 26.33% 各自回答什么

DataAgentBench 共 54 题。图 10 的 pass@1 先在每个数据集内平均，再给各数据集相同权重。系统配 Opus 5.5 得到 90.33%，换成 Qwen4-Max 是 85.62%。这两数无法换算成相差几道题。更适合比较系统的是同用 Qwen3.8-Max 的一组，QwenPaw-Data 为 82.01%，DataGallery 为 79.32%，相差 2.69 个百分点。这里仍同时改变了多个系统组件。

第 6.2 节换了任务。BIRD-INTERACT 使用原始数据库、模拟用户和可执行测试。Full 的 600 项任务里，Qwen4-Max 配置达到初始要求的比例为 48.83%，同时满足原要求和追问的比例降到 **26.33%**，相差 22.50 个百分点。没有逐题失败标签，不能把差额都归为遗忘。追问本身也可能要求新的计算。Lite 的 300 题还换了底座，用它和 Full 比较会混入两个变化。

## 同一底座加上历史经验

下表据 v2 表 2、图 12 至 14 整理。每一行内底座固定，前两行使用 Qwen3.7-Max，最后一行使用 Qwen4-Max。

| 评测 | 基础系统 | 加入经验 | 变化 |
| --- | ---: | ---: | ---: |
| KramaBench | 68.32 | 76.82 | +8.50 分 |
| DAComp-DA 英文 | 62.38% | 63.16% | +0.78 个百分点 |
| DataSpace | 92.44% | 93.90% | +1.46 个百分点 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

最容易混淆的是三个不同的参照物。KramaBench 的 76.82 比专家参考值 76.75 高 0.07 分，论文未据此建立统计优势。DAComp-DA 的 11.54 个百分点来自基础系统对 DA-Agent 的领先。DataSpace 的 0.49 个百分点来自复用版与 AskRUI 的差距。它们都不能替换表中最后一列。

图 14 特别注明 DataSpace 的基础分来自作者评测，其余分数引自公开榜单。若关心经验能否迁到新部门，需要把同一来源的报告和会话放在同一侧，再用未参与经验提取的数据测试。[经验如何进入共享流程](/blogs/agents/experience-reuse/)给出一个反例。本文核对了两版原文和表内差值，未复跑基准。

</div>
