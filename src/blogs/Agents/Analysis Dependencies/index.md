---
layout: post
title: "技术报告 Agents|QwenPaw-Data 2.0: An Agentic Data System for Reliable and Adaptive Enterprise Analytics"
description: "用三条访问记录复算均值，定位一张格式正确却沿用了错误分母的图。"
archive_title: "分析中的追问｜换图、换人群分别要重算到哪一步？"
topic: Agents
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/agents/analysis-dependencies/
---

QwenPaw-Data Team · 阿里巴巴与香港科技大学（广州） · [arXiv v2](https://arxiv.org/abs/2612.20375v2) · [报告原文](https://arxiv.org/pdf/2612.20375v2)

## Summary

一张图里的人均访问次数从 2.33 升到 3。用户接着说“把测试账号也去掉”。如果助手只保留最后这句话，它会算出 1.5。正确答案是 2。差别出在重算时丢掉了上轮已确认的筛选条件。

## 领域问题

分析助手可以完整复述对话，仍然画出错误的图。对话里有两套活跃定义，原始查询和汇总表也都还在。系统需要知道哪一套定义已经生效、哪些表由它生成，以及图最终读了哪张表。QwenPaw-Data 第 2.1、4.2 节把这些信息放进当前分析状态。

<div id="study" class="reading-point"></div>

## 研究动机

保存全部中间结果的价值，在追问时才看得清。把折线图改成表格，只需要重排同一组数字。排除某类用户会改变分子和分母。若缓存只按“人均访问次数”命名，两种请求都可能读到旧数。每次都全量重算也有缺点，重新查询期间数据源可能已经更新，改个图例却连数字都变了。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="qwenpaw-data-2-fig-3" caption="追问先回到任务和证据，再判断右侧执行过程里哪些结果已经过期。下方的跨任务改进处理另一类复用。" %}

假设同一周内每个用户只有一行汇总记录。A 到访 1 次，B 到访 2 次，测试账号 C 到访 4 次。按论文图 8 的分工，DataBridge 提供账号类型和“到访”的定义，Skill-Hub 给出先按用户汇总、再筛人、最后求均值的流程。Host 保存这次引用的数据版本及每一步的产物，Self-Judge 拿最终样本与已确认条件比对。

下表是我在 SQLite 内存表上逐条执行筛选得到的结果。三人的访问次数依次写为 1、2、4，只有 C 的 `test` 为 1。

| 生效的条件 | 人群 | 访问量 | 人均 |
| --- | --- | ---: | ---: |
| 至少 1 次 | A、B、C | 7 | 2.33 |
| 至少 2 次 | B、C | 6 | 3.00 |
| 至少 2 次且排除测试 | B | 2 | 2.00 |
| 只排除测试 | A、B | 3 | 1.50 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

第三行可以复用按用户汇总的明细。若只留下第二行的总量 6 和人数 2，就不知道该扣掉 C 的几次访问。实际执行时应回到仍然带有账号类型的最近一步。对原始事件表直接写 `AVG` 又会让每个事件各占一票，先确认每行代表谁尤其重要。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 能完成初始要求的任务中，还有多少经得住追问？

BIRD-INTERACT Full 同时要求初始问题和后续交互成功。用联合成功率除以初始成功率，才得到已经做对第一步的任务还有多少能通过追问。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 11，Full 任务，末列由两列显示百分比相除，存在舍入">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.20375v2#page=35">图 11，Full 任务，末列由两列显示百分比相除，存在舍入 ↗</a></caption>
    <thead><tr><th scope="col">系统与底座</th><th scope="col">初始成功</th><th scope="col">联合成功</th><th scope="col">保留比例</th></tr></thead>
    <tbody>
      <tr><th scope="row">QwenPaw，Qwen4-Max</th><td>48.83%</td><td>26.33%</td><td>53.9%</td></tr>
      <tr><th scope="row">DataSwarm，GPT-6.2-Sol</th><td>55.83%</td><td>34.50%</td><td>61.8%</td></tr>
    </tbody>
  </table>
</div>

BIRD-INTERACT Full 的 600 项任务中，QwenPaw 的联合成功率约为初始成功率的 53.9%，DataSwarm 约为 61.8%。分母只看能完成初始要求的部分。底座不同，题目也可能需要新计算，差异不能只归给依赖跟踪。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　给每个初始任务配两种追问，一种只改显示顺序，另一种增加过滤条件。固定数据快照与底座，分别给助手对话摘要、摘要加中间表、再加完整依赖关系。</p>

逐项比对最终人群、分子、分母和图上数值，另记重复查询次数。如果第三组只减少了查询，准确率没变，证据就只支持节省计算。这个三组实验尚未执行。四行算例只能说明丢条件会改变答案。更多实测条件见[系统报告解读](/technical-reports/qwenpaw-data-2/)。
