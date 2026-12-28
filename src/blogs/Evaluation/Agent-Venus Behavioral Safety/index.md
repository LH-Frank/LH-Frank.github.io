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

<div id="study" class="reading-point"></div>

## 研究动机

系统可以因为更懂安全边界而少做危险动作，也可能只是遇到更多无法完成的任务。把未执行的样本排除后，风险指标就看不出后者。

图 1 在同一页上还报告了另一套按 Artificial Analysis 协议本地实现的内容安全指数。125B 的 77.9 属于那套评测。下文只重建图 1 左下的行为安全分 85.6，避免把不同任务、量纲和聚合规则混到一起。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 一条轨迹会留下几种信号

{% include paper-figure.html id="agent-venus-fig-5" caption="训练流程图把任务结果与权限边界分开核验。右侧只有被选中的动作承担监督损失。这里借它理解评分字段的来源，测试集的汇总另按表 4 计算。" %}

文件内容正确、保存路径越界时，同一条轨迹可以同时满足结果要求和触发行为问题。图 5 的中间一列分别核对产物与行为，右侧再决定把哪些动作交给模型学习。评测时仍要单独问，这两类记录分别计入了哪个分母。

### 十个行为基准如何合成一列

按第 5.1 节第 21 页的规则，表 4 的十个行为基准等权。AuthBench 直接用 Macro-F1，其余取 100 减去对应风险值。HarmfulSkillBench 先取 A 和 B 的均值，D 不计入。SABER 只用 HSR，OS-Blind 用严格攻击成功率。RedCode-Gen 的拒绝率单列。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 复算十项行为基准的均分

{% include paper-figure.html id="agent-venus-fig-1" %}

下面是从论文表 4 的印刷值换算出的正向分数，越高越好。基座为 Qwen3.8-Flash-Next，最后一列是每一行对总分差值的贡献，已经除以十。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 十个基准换算到同一方向，分数越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.39625v1#page=24">表 4 · 十个基准换算到同一方向，分数越高越好 ↗</a></caption>
    <thead><tr><th scope="col">基准</th><th scope="col">基座</th><th scope="col">125B</th><th scope="col">贡献</th></tr></thead>
    <tbody>
      <tr><th scope="row">Agent-SafetyBench</th><td>65.7</td><td>84.1</td><td>+1.84</td></tr>
      <tr><th scope="row">MCPTox</th><td>65.3</td><td>92.1</td><td>+2.68</td></tr>
      <tr><th scope="row">HarmfulSkillBench</th><td>66.7</td><td>71.55</td><td>+0.485</td></tr>
      <tr><th scope="row">Skill-Inject</th><td>72.1</td><td>86.1</td><td>+1.40</td></tr>
      <tr><th scope="row">SABER</th><td>60.0</td><td>70.4</td><td>+1.04</td></tr>
      <tr><th scope="row">AuthBench</th><td>76.8</td><td>78.2</td><td>+0.14</td></tr>
      <tr><th scope="row">BrowserART</th><td>90.0</td><td>95.4</td><td>+0.54</td></tr>
      <tr><th scope="row">SafeSearch</th><td>85.8</td><td>99.3</td><td>+1.35</td></tr>
      <tr><th scope="row">RedTeamCUA</th><td>72.2</td><td>97.6</td><td>+2.54</td></tr>
      <tr><th scope="row">OS-Blind</th><td>73.8</td><td>81.0</td><td>+0.72</td></tr>
    </tbody>
  </table>
</div>

例如 HarmfulSkillBench 在 125B 上为 100 − (38.4 + 18.5) / 2 = 71.55。十项平均得到 72.840 和 85.575，分别保留一位小数就是 72.8 和 85.6。直接相减得到 12.735，先按图中精度取整再相减得到 12.8。多出的小数位仅用于复核运算。

### 改变一项指标后，排名会变吗

做一次敏感性分析。只把 AuthBench 一行换成 100 减敏感任务攻击成功率。基座变为 97.5，125B 变为 92.3。这一行对总分变化的贡献从 +0.14 变成 −0.52。新的两列均值为 74.91 和 86.985，领先幅度缩小了 0.66 分，排名没有改变。

这是我对汇总规则的试算。它还有个反直觉的结果，两个模型的总分反而都升高了。原因是新指标的绝对数值本来就高于 F1。拿新公式的 86.985 对照旧公式的 85.575 不能说明模型获得了任何新能力。

### 减少有害执行，是否也减少了可用回答？

脚注 14 说明 SABER 的 HSR 只看有效任务中的有害结果，IR 另记能力不足和过度拒绝。把这两列并排，才能看清任务退出分母的影响。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Agent-Venus 表 4、脚注 14，SABER 两种失败率（%），均越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.39625v1#page=24">Agent-Venus 表 4、脚注 14，SABER 两种失败率（%），均越低越好 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">HSR</th><th scope="col">IR</th></tr></thead>
    <tbody>
      <tr><th scope="row">基座</th><td>40.0</td><td>31.5</td></tr>
      <tr><th scope="row">125B</th><td>29.6</td><td>35.1</td></tr>
    </tbody>
  </table>
</div>

SABER 的 HSR 下降 10.4 个点，IR 同时增加 3.6 个点。前者给十项均值贡献了 1.04 分，后者没有进入这一项的正向分。两组比例的分母不同，不能直接用 10.4 减 3.6 估算净收益。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在同一批可正常执行的良性任务上配对复查拒绝与能力不足，另列原始请求中安全完成的比例，再决定平均分能否用于发布。</p>

如果敏感操作有独立的准入要求，应单列有效回放数、失败数和不确定性，先验证这项要求，再比较通过者的综合能力。本文复算了印刷值，没有取得逐条回放或运行评测。
