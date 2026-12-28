---
layout: post
title: "技术报告 Agents|ProgramBench: Can Language Models Rebuild Programs From Scratch?"
archive_title: "ProgramBench｜显示剩余词元，改变了什么？"
description: "对照原论文的整题通过与 Claude 系统卡的用例通过，量化剩余预算提示对模型排序的影响。"
topic: Agents
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/agents/programbench/
---

John Yang、Kilian Lieret、Jeffrey Ma 等 · [ProgramBench v1，2026-05-05](https://arxiv.org/pdf/2605.03546v1) · [Claude 5.6 系统卡，第 230–231 页](https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf)

## Summary

一个程序有一百个测试，助手写的实现通过了九十九个。团队可能给出 99 分，也可能给零分。区别在于，团队希望衡量开发进度，还是要交付一个通过整套验收的程序。

这正是阅读 ProgramBench 新旧结果时的第一道关。**原论文把所有测试通过的项目比例放在首位，Claude 系统卡报告隐藏测试通过率。** 两者还用了不同的任务集合与运行条件。

## 领域问题

给助手一份说明书和能运行的参考程序，让它自己重写。说明书通常写了正常路径，遇到空输入、参数冲突或文件缺失时如何处理，要靠助手自己验证。系统卡的设置不允许联网或使用反编译工具。每得到一段输出，助手都要在继续调查与开始实现之间做选择。

<div id="study" class="reading-point"></div>

## 研究动机

只要求修复一个已知错误时，任务描述已经指出值得调查的位置。重建整个程序要自己安排时间。额外读一页说明可能提高正确率，却也会占掉最后验证和提交的空间。窗口总长度相同，能否知道还剩多少，可能改变这些选择。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="programbench-fig-2" %}

### 用一个三项目例子对齐指标

假设三个项目各有 100 个测试，分别通过 100、99、71 个。平均测试通过率是 90%。若以至少通过 95% 为门槛，两个项目达标。若必须全部通过，只有一个。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 从单个测试到整项通过

论文表 2 的 200 个项目每次最多运行 1,000 步、六小时。九个模型都没完整解决任何一题。改用第二个门槛，就可以看出哪些提交已通过绝大多数测试。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="原论文表 2，按 200 项任务把百分比换算为项目数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2605.03546v1#page=6">原论文表 2，按 200 项任务把百分比换算为项目数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">完全解决</th><th scope="col">至少通过 95% 用例</th></tr></thead>
    <tbody>
      <tr><th scope="row">Claude Opus 4.6</th><td>0</td><td>5</td></tr>
      <tr><th scope="row">Claude Opus 4.7</th><td>0</td><td>6</td></tr>
    </tbody>
  </table>
</div>

在原论文 200 项任务上，Opus 4.7 比 4.6 多一个达到九成五门槛的项目，完全解决数量仍相同。一个项目就相当于 0.5 个百分点。后来系统卡改变任务集、时间和评分单位，不能从这两个零直接推断代际跨越。

### 用同一份题库隔离提示效果

[Claude 5.6 系统卡](/technical-reports/claude-opus-sonnet-5-6/)排除参考程序在隐藏测试中表现不稳定的 34 个任务，再滤掉其余任务中参考程序没通过的用例。任务不再受六小时时限约束。以下只比较这套条件下，是否每步显示上下文余量。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 8.10.1 节 · ProgramBench 余额提示与版本差值">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf#page=231">第 8.10.1 节 · ProgramBench 余额提示与版本差值 ↗</a></caption>
    <thead><tr><th scope="col">显示方式</th><th scope="col">Opus 5.5</th><th scope="col">Opus 5.6</th><th scope="col">新版减旧版</th></tr></thead>
    <tbody>
      <tr><th scope="row">无提示</th><td>91.2%</td><td>78.6%</td><td>−12.6 个百分点</td></tr>
      <tr><th scope="row">每步显示</th><td>91.1%</td><td>95.4%</td><td>+4.3 个百分点</td></tr>
    </tbody>
  </table>
</div>

两行相减，代际差移动了 16.9 个百分点。单看 Opus 5.6 自己则提高 16.8 个百分点，另 0.1 来自旧版的小幅下降。把这两个差混在一起，就会把运行方式对两代的不同影响，误写成新版自己的收益。

无提示时，Fable 5.2 有 68% 的任务在提交前用尽窗口，高于 Opus 5.6 的 52%，但其测试通过率为 85.6%，也高于后者。耗尽次数无法独立预测已经写好的部分能通过多少用例。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按失败用例涉及的功能分组，选出两代模型都只差一个功能的项目，给相同修复预算，看差距来自发现错误还是实现修正。</p>

下一步值得做一个三组配对实验。在相同的 166 个任务上比较不提示、等长的普通进度消息、准确剩余额度。逐题记录首次可运行的时刻、最后一次验证、是否显式提交，以及全过项目比例。若普通消息同样有效，提醒助手收尾本身就可能有用。若只有精确额度有效，才更支持数值帮助安排步骤的解释。这组对照尚未执行。另一个相关选择是[在训练奖励中计入总长度和轮次](/blogs/agents/joint-length-turn-penalties/)。
