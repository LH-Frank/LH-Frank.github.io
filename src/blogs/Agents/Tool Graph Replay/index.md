---
layout: post
title: "技术报告 Agents|Sage S2.1 Flash Technical Report"
description: "区分值传递、对象状态和失败恢复，解释为什么图上连通的路径仍会被训练集淘汰。"
archive_title: "Sage 工具图｜怎样从成功调用中造出能重放的长任务？"
topic: Agents
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/agents/tool-graph-replay/
---

Sage S2.1 Flash Team · 上海人工智能实验室等 · [arXiv v4](https://arxiv.org/abs/2611.21072v4) · [报告原文](https://arxiv.org/pdf/2611.21072v4)

## Summary

“查出最新版本的表格，把它放进周报目录，再核对文件名。”第一步能找到文件，第二步能移动文件，第三步也能列出目录。若三步分别来自三次独立执行，很可能连文件编号都对不上。Sage S2.1 Flash 第 3.1.1 节从调用记录中找可组合的操作，再用实际执行筛掉走不通的组合。

## 领域问题

把两个接口的输入输出类型对齐，只解决了最简单的问题。查询结果和目录编号都可能是整数。把前者填进后者的位置，类型检查照样通过。即便编号正确，移动文件后再根据旧路径读取也会失败。生成多步任务，得同时保证参数有来源、状态有延续。

<div id="study" class="reading-point"></div>

## 研究动机

手写流程通常只有一条解法。把整段成功轨迹交给教师复述，容易让训练集充满固定顺序。论文先把已观察到的局部依赖组合成候选路径，再从执行成功的终点反推任务。教师拿到目标后可以另选路线，最终接受与否取决于验证脚本。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="sage-s2-1-flash-v3-fig-4" %}

图的节点表示一种调用模式，包含工具身份、输入输出结构和规范化参数。原始记录中的相邻调用可以形成三类边。下面用文件管理举例。

| 边 | 观察到的证据 | 容易误连的情况 |
| --- | --- | --- |
| 数据依赖 | 查询返回的文件 ID 传给移动操作 | 两处恰好都填了常数 1 |
| 状态依赖 | 改名后再次查看同一个文件 | 查到另一个同名文件 |
| 重试依赖 | 原操作失败，替代工具完成目标 | 失败后恰好做了无关操作 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

作者用观测频次给边赋权并去掉低频连接，数据边还要追溯值的传递。邻接频率只能决定先试哪条路。如果失败路径在真实工作中很少见，它也可能在筛选时被删掉。

从初始快照出发，每一步只考虑当前可调用、参数可获得的相邻工具。执行若失败或状态不符，先回到调用前，再试其他边。达到调用数和跨环境数要求的路径要保存关键状态。脚本据此核查中间快照、最终状态和输出字段。教师重新解题，也必须通过这些检查。

<div id="comparison" class="reading-point"></div>

## 实验分析

报告第 6 页列出 2,042 个规范化工具、77,760 个调用模式节点、804 个环境。监督微调轨迹至少含 5 次调用，平均 18.86 次，最多 209 次。每条平均跨 2.29 个环境，最多 22 个。这两组上限未必来自同一条轨迹。节点数量也不能当作独立工具数量。

BFCL V4 与 AutomationBench 把考察范围从函数调用扩展到多步任务。下面固定 Claude Opus 5 为对手，读的是两种任务中相对排序能否保持。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Sage v4 表 2 · 函数调用与工作流得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.21072v4#page=16">Sage v4 表 2 · 函数调用与工作流得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">BFCL V4</th><th scope="col">AutomationBench</th></tr></thead>
    <tbody>
      <tr><th scope="row">Sage S2.1 Flash</th><td>75.5</td><td>56.7</td></tr>
      <tr><th scope="row">Claude Opus 5</th><td>80.6</td><td>49.4</td></tr>
    </tbody>
  </table>
</div>

BFCL V4 侧重函数调用，AutomationBench 更接近多步自动化。Sage 在前一项低于 Opus 5 共 5.1 分，在后一项高出 7.3 分。差异提示单步排名不够预测工作流表现，仍缺删除工具图训练的消融。

一个值得单独测的情况是，助手把同名文件复制到新目录，却没移动原件。如果脚本只验新目录有文件，两种操作都会得分。加上原目录中该对象已移除和文件身份一致这两个条件，才有机会识别错误。若任务只要求备份，原件又应保留。验证规则必须来自任务语义。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定工具集合与调用总数，分别用随机拼接、只按参数连边和增加状态重放的样本训练，在未见环境统计中途失败和最终任务通过率。</p>

我会固定一组目标，各写一条正确的替代路径、一条保留旧副本的错误路径，检查脚本能否接纳前者并拒绝后者。该测试尚未运行。[报告的工具基准](/technical-reports/sage-s2-1-flash/)给出整套模型表现，没有单独移除回滚采样的结果。
