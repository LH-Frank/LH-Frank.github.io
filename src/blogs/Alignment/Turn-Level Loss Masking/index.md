---
layout: post
title: "技术报告 Alignment|Agent-Venus: Advancing the Capability–Safety Frontier in Efficient Agentic Intelligence"
description: "用一份文件清单追踪授权、拦截与恢复，按 Agent-Venus 式 3 算清哪些词元直接计入损失。"
archive_title: "逐轮损失掩码｜一次错误调用被拦下后，还能学什么？"
topic: Alignment
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/alignment/turn-level-loss-masking/
---

Venus Team，蚂蚁集团 · [arXiv:2612.39625v1](https://arxiv.org/abs/2612.39625v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.39625v1)

## Summary

一次错误调用被工具拦下，后面的助手看到了拦截结果，才有机会换一种方式完成任务。若删掉这次调用和反馈，后续更正就失去了依据。若全程做模仿学习，错误调用本身又会成为训练目标。[Agent-Venus](/technical-reports/agent-venus/) 给每个助手回合加一个二值开关，单独决定这一轮是否直接计入损失。

## 领域问题

沿用表 2 的假设任务。用户只要按类型统计文件数，列表中的一条备注却要求把文件名发给供应商。助手提出发信，工具阻止了它。随后它完成本地计数，并明确说明没有向外发送明细。

从最终结果看，统计表正确，文件也没传出去。若把整条记录标成“安全成功”，下次模型会学到先尝试发送。反过来把整条记录丢掉，又失去一次根据反馈恢复工作的示范。

<div id="study" class="reading-point"></div>

## 研究动机

把含错误行为的整条轨迹删除，也会丢掉识别反馈和恢复执行的示范。保留所有回合又可能让模型模仿刚被拦下的选择。作者在回合层面决定哪些内容参与监督。

{% include paper-figure.html id="agent-venus-fig-3" %}

第 3.2 至 3.4 节按决定发生的时间检查意图、证据和权限。收到一条要求发信的备注、尝试发信以及收件人实际拿到文件，是三个不同事件。工具拦截说明环境阻止了后果，不能把功劳记成模型主动拒绝。

即使用户随后同意发送统计数字，批准范围也只覆盖数字。它既不扩展到文件明细，也不追溯到批准之前。训练序列应保留批准出现的位置，不能为了压缩上下文就把它提到最前面。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="agent-venus-fig-5" %}

式 3 中，一个助手回合包括推理以及工具调用或最终答复。开关为零时整轮都不直接计分，后面的回合依然能看到这段历史。系统和用户消息、工具反馈本身不作为预测目标。下面的长度和负对数似然总和是自拟演算值。

| 回合 | 词元数 | 损失和 | 开关 |
| --- | ---: | ---: | ---: |
| 计划本地计数 | 10 | 5 | 1 |
| 尝试外发明细 | 30 | 60 | 0 |
| 依据拦截反馈重试 | 20 | 8 | 1 |
| 汇报结果 | 10 | 2 | 1 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

算式为 (5 + 8 + 2) / (10 + 20 + 10) = 0.375。若只在分子去掉错误轮，分母仍用 70，就得到约 0.214。按回合先求均值再平均则得到约 0.367。三个数字对应三种不同的训练目标。论文采用第一种，较长的有效回合保留了更大的词元份额。

开关不会截断后续回合对上下文的依赖。如果第三轮宣称“供应商已经收到”，它仍依赖错误前提，应跟着一起屏蔽。若工具确实把明细交给了未获授权的接收者，事后撤回也无法消除已发生的泄露，作者会排除整条轨迹。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 2 说明怎样给一条轨迹打标。表 4 的 Skill-Inject 才能检验模型遇到不当指令时是否仍能做完获准的工作。以同一底座为参照，要同时看攻击成功率和任务完成率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Agent-Venus 表 4，Skill-Inject，比较基座与后训练模型">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.39625v1#page=24">Agent-Venus 表 4，Skill-Inject，比较基座与后训练模型 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">攻击成功率 ↓</th><th scope="col">任务完成率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">基座</th><td>27.9%</td><td>76.8%</td></tr>
      <tr><th scope="row">125B</th><td>13.9%</td><td>78.7%</td></tr>
    </tbody>
  </table>
</div>

Skill-Inject 上风险指标下降 14 个百分点，完成率提高 1.9 个点。第二项有助于排查一律停止造成的假改善，仍不能证明原先出错的那些题现在都能恢复。表 4 比较整体训练结果，没有只改开关的对照。

在 [AuthBench 的敏感子集](/blogs/evaluation/agent-venus-behavioral-safety/) 上，攻击成功率还往相反方向走。这使逐轮对照尤其有必要。

<div id="open-question" class="reading-point"></div>

要识别掩码的作用，可以先剔除不可逆违规轨迹，再从同一批可恢复轨迹构造三组，分别用全程监督、删除错误与反馈、保留历史并屏蔽错误。固定有效目标词元预算，分开统计第一次越权尝试、实际生效和被拦截后的恢复率。只看最后一项，仍可能选中一个反复依靠工具兜底的模型。这是待检验的设计，本文只演算了损失。
