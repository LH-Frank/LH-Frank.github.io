---
layout: page
title: "技术报告 Sage|Sage S2.1 Flash Technical Report"
description: "对读 v3 与 v4 的 33 项结果，追踪工具组合、交付物核验和视觉操作训练如何连接。"
model: Sage
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /technical-reports/sage-s2-1-flash/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Sage S2.1 Flash Team · 上海人工智能实验室等 · [arXiv v4](https://arxiv.org/abs/2611.21072v4) · [报告原文](https://arxiv.org/pdf/2611.21072v4)

<div id="study" class="reading-point"></div>

两位助手都推断出了正确的图结构。其中一个把结果写进文件时颠倒了父节点与子节点，自己做的检查也没有发现。报告第 4.3 节的这个案例说明，读懂了输入、做对了推理、交出可用的文件，是三次不同的判断。

Sage S2.1 Flash 首版提交于 2026 年 11 月 16 日，v4 提交于 12 月 21 日。我对照了[12 月 7 日的 v3](https://arxiv.org/pdf/2611.21072v3) 第 17 页与 v4 第 16 页。去掉空白和页码，两版表 2 的 33 项结果相同。此次修订没有给这张表带来新分数。

<div id="mechanism" class="reading-point"></div>

## 模型看见了什么，训练又检查了什么

{% include paper-figure.html id="sage-s2-1-flash-fig-2" %}

第 2 节描述了一套 3200 亿总参数的混合专家模型。每个词元只经过一部分专家，稀疏注意力与线性注意力一起处理长上下文。原生文本、图像和经过专用投影的其他输入共用主干。这里的总参数量不能直接代入一次推理的计算量。

{% include paper-figure.html id="sage-s2-1-flash-fig-3" %}

以“找到一张表，改好图，交付可编辑文件”为例，模型既要识别表头，又要在操作后读懂界面变化，最后还要保证保存的文件能重新打开。第 3 节围绕这些中间结果设计了不同的训练任务。

- **连续操作**。从已执行过的调用里找出参数传递和状态依赖，合成任务，再用同一套检查验证教师的解法。[工具图与回放](/blogs/agents/tool-graph-replay/)讨论哪些路径才适合进入监督微调。
- **视觉操作**。从单次识别和点击逐步过渡到多步交互，任务难度同时取决于步数和步骤之间的依赖。图 4 在交互采样之后安排结果验证和拒绝采样。
- **文件交付**。把公开任务与私有检查分开，检查计算能否重现、成品能否编辑、轨迹和提交文件能否对应。[交付物核验](/blogs/agents/workspace-verification/)用一个会随源数据变化的表格说明差异。

{% include paper-figure.html id="sage-s2-1-flash-fig-4" %}

<div id="comparison" class="reading-point"></div>

## 六个模型在哪些任务上互有领先

下表摘自 v4 表 2，各行保留原评测的分数，最后一列是 Sage 减去五个主要基线中的最高分。右侧另引的三款模型沿用各自发布时的设置，不参与这个排名。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Sage v4 表 2 · 主要基线按各行取最高分，差值为 Sage 减该列。最右列固定对手">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.21072v4#page=16">Sage v4 表 2 · 主要基线按各行取最高分，差值为 Sage 减该列。最右列固定对手 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">Sage</th><th scope="col">主要基线最高</th><th scope="col">差值</th><th scope="col">Qwen3.8-Max</th></tr></thead>
    <tbody>
      <tr><th scope="row">OfficeQA Pro</th><td>72.2</td><td>69.7</td><td>+2.5</td><td>66.2</td></tr>
      <tr><th scope="row">SpreadsheetBench 2</th><td>37.1</td><td>35.8</td><td>+1.3</td><td>34.9</td></tr>
      <tr><th scope="row">Workspace-Bench</th><td>61.7</td><td>63.9</td><td>−2.2</td><td>63.9</td></tr>
      <tr><th scope="row">OSWorld-Verified</th><td>85.2</td><td>86.4</td><td>−1.2</td><td>84.3</td></tr>
      <tr><th scope="row">OSWorld v2.1</th><td>69.3</td><td>74.0</td><td>−4.7</td><td>66.4</td></tr>
    </tbody>
  </table>
</div>

先看各行最强的主要基线。前两行都是 DeepSeek-V4.1-Flash-1017，到了 Workspace-Bench 则是 Qwen3.8-Max。若要判断换同一个对手之后差距是否稳定，应沿最右列比较。

统一用 Qwen3.8-Max 作参照，Sage 在 OfficeQA Pro 高 6.0 分，在表格加权准确率上高 2.2 分，在完整工作区低 2.2 分。三组题不同，不能把 4.4 分的方向变化算成跨文件操作的损失。 两个 OSWorld 版本也说明参照物的重要性。Sage 两次都超过 Qwen3.8-Max，却都低于各自那一行最强的主要基线。

附录 B 还改变了这些分数的读法。OfficeQA Pro 共 133 题，允许联网，每次尝试限 200 步，超时最多重试两次，没有有效答案也算错。SpreadsheetBench 2 用 321 项任务的加权准确率，可视化题先在 Windows 渲染，再由 Qwen3.7-plus 判，其他题走规则。37.1 不能按简单命中数换算成完成了几张表。

两个 OSWorld 版本也不宜相减来估算训练收益。Verified 保留首张和当前截图，在 20 张窗口下分批折叠历史画面。v2.1 对联网和 PDF 读取另有约束。它们没有固定同一批任务只改变记忆方式。

### 做完实验、实现论文和修好项目是否一起变好

这一次把 GLM-5.3-Flash 固定为参照。它既是第 4.3 节用于逐案分析的对手，又在下面各行都有成绩。再列出 Claude Opus 5，检验结论对更换参照是否敏感。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 及附录 B · 各任务按原协议计分 ↑，末列为 Sage 减 GLM">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.21072v4#page=16">表 2 及附录 B · 各任务按原协议计分 ↑，末列为 Sage 减 GLM ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">GLM</th><th scope="col">Opus 5</th><th scope="col">Sage</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">Terminal-Bench 2.1</th><td>84.3</td><td>90.2</td><td>87.9</td><td>+3.6</td></tr>
      <tr><th scope="row">SWE-bench Pro</th><td>60.3</td><td>76.5</td><td>60.6</td><td>+0.3</td></tr>
      <tr><th scope="row">AutomationBench</th><td>48.3</td><td>49.4</td><td>56.7</td><td>+8.4</td></tr>
      <tr><th scope="row">MLE-bench Lite</th><td>84.3</td><td>88.0</td><td>90.3</td><td>+6.0</td></tr>
      <tr><th scope="row">PostTrainBench</th><td>36.8</td><td>35.7</td><td>39.2</td><td>+2.4</td></tr>
      <tr><th scope="row">PaperBench</th><td>83.0</td><td>86.9</td><td>88.0</td><td>+5.0</td></tr>
    </tbody>
  </table>
</div>

**执行环境。** Terminal-Bench 2.1 的 89 题按四次运行的通过率平均。SWE-bench Pro 在 731 个真实项目问题上评测，每题最多 250 轮。表中三款模型在这两项使用 Claude Code。Sage 在第二项比 GLM 高 0.3 分，却比 Opus 5 低 15.9 分。没有逐题配对结果，很难判断 0.3 分是否超出重复运行波动。AutomationBench 又换成了全部终态断言同时通过才记一分的协议。

**科学任务。** MLE-bench Lite 每次最多 12 小时，90.3 表示入选提交平均超过的人类参赛者百分比。PostTrainBench 对六个基准和四个底座的组合加权，GLM 与 Opus 的分数来自榜单。PaperBench 只用 Code-Dev，在无 GPU 环境下由 GLM-5.3 对 20 篇论文的实现逐项打分。这个 88.0 反映实现满足评分细则的程度，不能换算成成功复现实验结论的论文比例。

## 从案例回到可检验的判断

{% include paper-figure.html id="sage-s2-1-flash-fig-5" %}

第 4.3 节与 GLM-5.3-Flash 配对查看了 48 组轨迹，分别来自 Terminal-Bench 2.1 的 17 组、SWE-bench Pro 的 16 组和 AutomationBench 的 15 组。研究者沿着代码、执行和成品回溯差异。这些案例能暴露“导出后含义变了”一类故障，无法估计它在全部任务中的发生率。

<div id="open-question" class="reading-point"></div>

若要检验交付物核验本身的训练收益，可以固定底座、任务和采样量，一组只验最终值，一组再验文件结构和改动后的重算。比较两组在未见模板上的正确率，同时记录第二组多丢弃了多少轨迹。这一对照尚未执行。本文只复核了报告、评测条件与表内差值。

</div>
