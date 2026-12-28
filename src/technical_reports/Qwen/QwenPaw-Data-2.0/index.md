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

<div id="study" class="reading-point"></div>

“把活跃用户改成至少来过两次的人，再把柱状图改成折线图。”两条指令放在同一句话里，却只有一条要求重新查数。第一条让人群、分母和依赖它们的图表一起失效。第二条如果单独出现，已有的按日汇总就够用。

QwenPaw-Data 2.0 讨论的正是这种分界。它是一套可以换用多种底座的分析系统，论文没有发布 Qwen4 的训练配方。[初稿](https://arxiv.org/pdf/2612.20375v1)于 12 月 13 日提交。修订稿于 19 日提交，封面标注 20 日，进入 22 日的 arXiv 公告。逐行对读两版表 2，新增的是 **DataSpace**，其余四项基准的主结果保持一致。

<div id="mechanism" class="reading-point"></div>

## 一次分析要留下什么

{% include paper-figure.html id="qwenpaw-data-2-fig-3" %}

按第 2 至 4 节，DataBridge 把“活跃”这样的业务概念连到计算定义、数据表和适用范围。Skill-Hub 保存通用的分析步骤和检查方法。Host 把这次选用的口径、查询、中间表和成品串起来。Self-Judge 依据需求和执行记录检查结果。看到“SQL 成功执行”时，它还要追问，选中的人群是否符合要求。

一个可操作的判断是检查某项输入有没有变。假如按日明细只保留了总访问量，系统无法从中恢复每人来了几次。即使没有换数据源，也得回到用户粒度。具体例子见[追问后的依赖检查](/blogs/agents/analysis-dependencies/)。

<div id="comparison" class="reading-point"></div>

## 90.33% 与 26.33% 各自回答什么

DataAgentBench 共 54 题。图 10 的 pass@1 先在每个数据集内平均，再给各数据集相同权重，因而不能把总分差直接换成答对了几道题。前三行保留同一套分析流程，末两行保留同一底座。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 10，DataAgentBench General，pass@1（%）">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.20375v2#page=34">图 10，DataAgentBench General，pass@1（%） ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">底座</th><th scope="col">单次成功率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">QwenPaw-Data</th><td>Opus 5.5</td><td>90.33</td></tr>
      <tr><th scope="row">QwenPaw-Data</th><td>Qwen4-Max</td><td>85.62</td></tr>
      <tr><th scope="row">QwenPaw-Data</th><td>Qwen3.8-Max</td><td>82.01</td></tr>
      <tr><th scope="row">DataGallery</th><td>Qwen3.8-Max</td><td>79.32</td></tr>
    </tbody>
  </table>
</div>

同框架内最高与最低相差 8.32 个百分点。固定 Qwen3.8-Max 后，两套系统相差 2.69 个点。后者更适合追问工具和流程的贡献，仍包含检索、提示与运行预算等差异。它和跨任务经验的增益是两组不同实验。

### 初始请求通过了，追问为什么还会失败

第 6.2 节的 BIRD-INTERACT 使用原始数据库、模拟用户和可执行测试。澄清成功要求完成初始需求，追问成功要求原需求和新增要求同时满足。先在 Full 的 600 项任务内比较三套系统，以免把 Lite 的不同题目也混进来。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 11 · BIRD-INTERACT Full，a-Interact 压力模式，两项均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.20375v2#page=35">图 11 · BIRD-INTERACT Full，a-Interact 压力模式，两项均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">澄清成功率</th><th scope="col">追问成功率</th><th scope="col">相差（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">DataSwarm · GPT-6.2-Sol</th><td>55.83%</td><td>34.50%</td><td>21.33</td></tr>
      <tr><th scope="row">QwenPaw · Qwen4-Max</th><td>48.83%</td><td>26.33%</td><td>22.50</td></tr>
      <tr><th scope="row">AIDBS-DataAgent</th><td>42.33%</td><td>25.17%</td><td>17.16</td></tr>
    </tbody>
  </table>
</div>

QwenPaw 领先 AIDBS 的幅度从 6.50 个百分点收窄到 1.16 个点。追问可能要求新计算，也可能暴露前一轮误解。没有逐题失败标签，不能把 22.50 个点全归为遗忘。系统之间还换了底座。Lite 的 300 题上，QwenPaw 换成 Qwen3.8-Max，用它和 Full 比较又会混入题目差异。

## 同一底座加上历史经验

下表据 v2 表 2、图 12 至 14 整理。每一行内底座固定，前两行使用 Qwen3.7-Max，最后一行使用 Qwen4-Max。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2、图 12–14 · 同一底座加入经验前后的变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.20375v2#page=33">表 2、图 12–14 · 同一底座加入经验前后的变化 ↗</a></caption>
    <thead><tr><th scope="col">评测</th><th scope="col">基础系统</th><th scope="col">加入经验</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">KramaBench</th><td>68.32</td><td>76.82</td><td>+8.50 分</td></tr>
      <tr><th scope="row">DAComp-DA 英文</th><td>62.38%</td><td>63.16%</td><td>+0.78 个百分点</td></tr>
      <tr><th scope="row">DataSpace</th><td>92.44%</td><td>93.90%</td><td>+1.46 个百分点</td></tr>
    </tbody>
  </table>
</div>

最容易混淆的是三个不同的参照物。KramaBench 的 76.82 比专家参考值 76.75 高 0.07 分，论文未据此建立统计优势。DAComp-DA 的 11.54 个百分点来自基础系统对 DA-Agent 的领先。DataSpace 的 0.49 个百分点来自复用版与 AskRUI 的差距。它们都不能替换表中最后一列。

{% include paper-figure.html id="qwenpaw-data-2-fig-14" %}

图 14 特别注明 DataSpace 的基础分来自作者评测，其余分数引自公开榜单。若关心经验能否迁到新部门，需要把同一来源的报告和会话放在同一侧，再用未参与经验提取的数据测试。[经验如何进入共享流程](/blogs/agents/experience-reuse/)给出一个反例。本文核对了两版原文和表内差值，未复跑基准。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让两套框架都接入相同的两种底座并统一调用预算，按题比较。若框架差距随底座变化明显，单一底座的排名就不宜外推。</p>

</div>
