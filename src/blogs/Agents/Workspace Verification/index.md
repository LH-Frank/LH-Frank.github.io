---
layout: post
title: "技术报告 Agents|Sage S2.1 Flash Technical Report"
description: "沿着屏幕操作、文件内容与重算结果检查训练轨迹，拆开视觉课程和工作区验收。"
archive_title: "Sage 工作区训练｜一张表算对了，为什么还要改一个输入？"
topic: Agents
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/agents/workspace-verification/
---

Sage S2.1 Flash Team · 上海人工智能实验室等 · [arXiv v4](https://arxiv.org/abs/2611.21072v4) · [报告原文](https://arxiv.org/pdf/2611.21072v4)

## Summary

表里有两笔订单，数量分别为 1 件、3 件，单价都是 20 元，合计 80 元。助手交出一张显示 80 的表格。把第二笔数量从 3 改成 6 后，总额应该变成 140 元。这个改动可以把引用源数据的公式与写死的数字区分开。前提是用户要求今后可以修改数量并自动重算。

## 领域问题

视觉操作和文件交付各有盲点。屏幕能证明助手点到了单元格，却看不出交付文件是否仍然引用源数据。只检查公式，也可能放过图例遮住柱子的图表。Sage 把两类任务写在相邻小节。第 3.1.7 节训练视觉交互，第 3.1.6 节检查工作区成果，报告没有说所有文件任务都靠屏幕点击完成。

<div id="study" class="reading-point"></div>

## 研究动机

假如训练只奖励“最后一张截图正确”，复制一张效果图就可能得分。反过来，若评分脚本只认某一条公式，一份用等价公式完成的工作簿可能被误删。验证越严格，越需要说明到底在奖励哪项要求。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="sage-s2-1-flash-fig-4" %}

图 4 从真实任务扩展出更多场景，让助手在交互环境里产生轨迹，再按结果筛选。视觉课程先练识别和单次定位，之后加入更长、前后依赖更强的交互。例如勾选筛选框以后，下一步要先判断表格是否已经刷新。同一个点击位置，在刷新前后代表的行可能不同。

工作区任务从真实材料出发，保留完成任务必需的数据和接口，把现成答案与内部检查分开。作者对演示文稿检查原生可编辑性，对表格检查计算可重现性，还会比对执行过程和最终成品。若发现评分有误，要分清是任务歧义、素材缺陷、规则不当，还是暂时的运行故障。

<div id="comparison" class="reading-point"></div>

## 实验分析

回到开头的例子。下面是自拟的验收用例，用算术复核了两次总额，没有运行办公软件。

| 单元格的内容 | 初始合计 | 第二笔翻倍后 |
| --- | ---: | ---: |
| 常数 80 | 80 | 80 |
| 单价乘数量再按行求和 | 80 | 140 |
| 两行数量相加再乘第一行单价 | 80 | 140 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

第三行连改数量也能通过。若再把第二行单价调成 25，正确值是 170，误用第一行单价仍是 140。好用的测试要让待区分的错误真的表现出来。还应把重算后的文件重新打开，检查保存状态与展示效果。

在真实基准里，Sage 附录 B 对 SpreadsheetBench 2 的可视化任务使用视觉模型，其余用规则。固定同一个对手，可以检查表格内部的差距能否延伸到工作区。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Sage 表 2，同一对手下的文件与工作区评测，得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.21072v4#page=16">Sage 表 2，同一对手下的文件与工作区评测，得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">SpreadsheetBench 2</th><th scope="col">Workspace-Bench-Lite</th></tr></thead>
    <tbody>
      <tr><th scope="row">Sage S2.1 Flash</th><td>37.1</td><td>67.1</td></tr>
      <tr><th scope="row">DeepSeek-V4.1-Flash-1017</th><td>35.8</td><td>66.8</td></tr>
    </tbody>
  </table>
</div>

SpreadsheetBench 2 在 321 项任务上汇总加权准确率，Sage 比 DeepSeek 高 1.3 分。另一个更轻的工作区基准只领先 0.3 分。两列的验收单位不同，无法从中推出视觉训练改善了多少公式引用。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　给同一份文件分别注入错引用、静态缓存、图例错位三种缺陷，按缺陷记录不同检查的漏判率，并用无缺陷副本测误判。</p>

其他任务的评测设置见[报告解读](/technical-reports/sage-s2-1-flash/)。
