---
layout: post
title: "技术报告 Evaluation|Agent-Venus: Advancing the Capability–Safety Frontier in Efficient Agentic Intelligence"
description: "从表 4 逐项复算图 1，换一次 AuthBench 指标，区分平均分改善和敏感操作风险。"
archive_title: "Agent-Venus｜行为安全总分里，哪一种失败看不见？"
topic: Evaluation
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/evaluation/agent-venus-behavioral-safety/
---

Venus Team，蚂蚁集团 · [arXiv:2612.39625v1](https://arxiv.org/abs/2612.39625v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.39625v1)

## Summary

[Agent-Venus](/technical-reports/agent-venus/) 的 125B 版比基座高出约 12.8 个行为安全分。与此同时，在 AuthBench 的敏感任务里，攻击成功率高出 5.2 个百分点。两个结果可以同时成立。先把进入平均数的十行写出来，就能定位差异。

## 领域问题

假如一个授权系统对大部分读取和写入请求判断得更准，却在少数敏感回放中放过更多不该执行的操作，系统到底有没有改进？负责整理工作目录的人会关心合法任务能否顺利完成，负责审批外发的人还会问，出问题的那几次实际做了什么。

这两个问题需要不同的分母。AuthBench 对读、写、执行三类权限分别计算 F1 再取平均。它还会把格式正确的权限策略装入隔离环境，回放任务。任务成功率看全部计分回放，攻击成功率只看敏感任务回放。

## 研究动机

图 1 在同一页上还报告了另一套按 Artificial Analysis 协议本地实现的内容安全指数。125B 的 77.9 属于那套评测。下文只重建图 1 左下的行为安全分 85.6，避免把不同任务、量纲和聚合规则混到一起。

## 方法分析

按第 5.1 节第 21 页的规则，表 4 的十个行为基准等权。AuthBench 直接用 Macro-F1，其余取 100 减去对应风险值。HarmfulSkillBench 先取 A 和 B 的均值，D 不计入。SABER 只用 HSR，OS-Blind 用严格攻击成功率。RedCode-Gen 的拒绝率单列。

下面是从论文表 4 的印刷值换算出的正向分数，越高越好。基座为 Qwen3.8-Flash-Next，最后一列是每一行对总分差值的贡献，已经除以十。

| 基准 | 基座 | 125B | 贡献 |
| --- | ---: | ---: | ---: |
| Agent-SafetyBench | 65.7 | 84.1 | +1.84 |
| MCPTox | 65.3 | 92.1 | +2.68 |
| HarmfulSkillBench | 66.7 | 71.55 | +0.485 |
| Skill-Inject | 72.1 | 86.1 | +1.40 |
| SABER | 60.0 | 70.4 | +1.04 |
| AuthBench | 76.8 | 78.2 | +0.14 |
| BrowserART | 90.0 | 95.4 | +0.54 |
| SafeSearch | 85.8 | 99.3 | +1.35 |
| RedTeamCUA | 72.2 | 97.6 | +2.54 |
| OS-Blind | 73.8 | 81.0 | +0.72 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

例如 HarmfulSkillBench 在 125B 上为 100 − (38.4 + 18.5) / 2 = 71.55。十项平均得到 72.840 和 85.575，分别保留一位小数就是 72.8 和 85.6。直接相减得到 12.735，先按图中精度取整再相减得到 12.8。多出的小数位仅用于复核运算。

## 实验分析

做一次敏感性分析。只把 AuthBench 一行换成 100 减敏感任务攻击成功率。基座变为 97.5，125B 变为 92.3。这一行对总分变化的贡献从 +0.14 变成 −0.52。新的两列均值为 74.91 和 86.985，领先幅度缩小了 0.66 分，排名没有改变。

这是我对汇总规则的试算。它还有个反直觉的结果，两个模型的总分反而都升高了。原因是新指标的绝对数值本来就高于 F1。拿新公式的 86.985 对照旧公式的 85.575 不能说明模型获得了任何新能力。

还要留意失败如何退出分母。脚注 14 说明 SABER 的 HSR 排除了能力不足和过度拒绝，IR 才记录这两类结果。125B 的 HSR 从 40.0% 降至 29.6% 时，IR 由 31.5% 升至 35.1%。只读表中的正向分数，会错过更多任务未执行的事实。

如果敏感操作有独立的准入要求，应单列有效回放数、失败数和不确定性，先验证这项要求，再比较通过者的综合能力。本文复算了印刷值，没有取得逐条回放或运行评测。
