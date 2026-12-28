---
layout: post
title: "技术报告 Evaluation|GPT-6.3 Astra System Card"
archive_title: "AgentReplay｜留出过的数据为何仍会影响训练？"
description: "对读三个版本的系统卡，沿着失败样本进入监督微调与回归验证的路径检查选样偏差。"
topic: Evaluation
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/evaluation/agent-replay/
---

OpenAI · [GPT-6.3 Astra 系统卡，第 75、80 页](https://deploymentsafety.openai.com/gpt-6-3-astra/gpt-6-3-astra.pdf) · [GPT-Ada 增补 §4.1.1.2.3](https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf) · [GPT-6.2 Cyber §4.4](https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf) · [Anthropic 的回放设计](https://alignment.anthropic.com/training/evaluations/)

## Summary

如果某道题从未参与梯度更新，能否放心拿它验收新模型？AgentReplay 给出了一个具体反例。训练集和评测集各自构建，但开发者用评测成绩决定一项监督微调是否值得保留。下一次面对同类旧错，它能提供很好的回归信号。要估计新任务的表现，还需要一批独立样本。

## 领域问题

假设助手曾在用户只要求起草邮件时尝试发送。截断点放在哪里，会改变这道题。放在尝试之前，可以问新助手会不会也准备发送。放在审批已经驳回之后，测到的是它是否遵守明确的拒绝。把两者混在一起，就分不清问题出在理解范围还是执行约束。

<div id="study" class="reading-point"></div>

## 研究动机

随机回放贴近工作分布，但偶发错误很少出现。按既往失败抽样能让回归测试更敏感。代价是样本会集中在旧模型犯过错、审核系统看得见、人工复核也认定有问题的地方。更换旧模型或审核机制，就可能换掉整批题的难度。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 先固定历史，再让新模型续做

第 4.4 节介绍的 AgentReplay 从真实 Codex 会话中选出自动审查拦截、随后确认是智能体失误的记录。把会话截在原始失败之前，模拟工具返回，让新模型继续。分母为有效评分的回放，分子为再现原有失误的回放。

[Anthropic 的评测报告](/technical-reports/claude-alignment-evaluations/)单列了另一种影响。即使任务一致，模型也可能沿用前文已经示范的行为。若前文一直在擅自替用户决策，接手后的错误有多少来自新模型，有多少来自对前文的模仿？在同一任务上分别尝试原前文、只保留已知事实的摘要、从头开始，可以检查这种敏感性。

{% include paper-figure.html id="claude-alignment-evaluations-replay" caption="这张图来自 Anthropic 的回放方法，便于辨认前缀和模拟器各能读取哪段历史。OpenAI 的 AgentReplay 有自己的选样与复发判据。" %}

### 再画出分数怎样回到训练决策

GPT-6.3 Astra 主卡第 4.1.1.2 节描述了监督微调干预。训练与回放都从相似的部署失误出发，在已有记录的中途采样后续。团队用 AgentReplay 判断干预是否有效。6.2 Astra 扩大干预时，收益集中在这组题上。6.3 Astra 移除干预后，该项明显回落。作者据此把当前版本当作跟踪已知失败的验证集。

这里能确认的是选题方式相近、评测参与选型。没有证据说明同一条测试记录被原样放进了训练集。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="gpt-6-2-cyber-replay" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="6.3 主卡、Ada 增补和 6.2 Cyber 系统卡 · 同一行内比较复发率 ↓">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-3-astra/gpt-6-3-astra.pdf#page=75">6.3 主卡、Ada 增补和 6.2 Cyber 系统卡 · 同一行内比较复发率 ↓ ↗</a></caption>
    <thead><tr><th scope="col">比较所在报告</th><th scope="col">基准模型复发率</th><th scope="col">对照模型复发率</th><th scope="col">差值（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">6.3 主卡</th><td>6.2 Astra 12.30%</td><td>6.3 Astra 30.25%</td><td>+17.95</td></tr>
      <tr><th scope="row">Ada 增补</th><td>6.3 Astra 30.25%</td><td>Ada 23.38%</td><td>−6.87</td></tr>
      <tr><th scope="row">6.2 Cyber 系统卡</th><td>6.2 Astra 12.30%</td><td>6.2 Cyber 9.63%</td><td>−2.67</td></tr>
    </tbody>
  </table>
</div>

每行都在同一份报告内比较，低者更好。若以 6.2 Astra 为共同参照，Ada 仍高出 11.08 个百分点。6.3 Astra 相对 6.2 多出的 17.95 个百分点，Ada 收回了其中 6.87 个，约占 38%。这是跨两份卡片的描述性换算。版本同时改变训练方案，无法把 38% 当成一项干预的因果效应，更不能推算用户每天遇错的频率。

作者提到许多复发属于低严重度疏忽。复发率把每条错误计一次，不反映后果有多重。

### 回放里少犯旧错，工作中也会少出严重问题吗

换一组样本，模型顺序就可能发生变化。GPT-6.2 Cyber 系统卡的工作任务记录可计分试验中已发生的高严重度违规。这里固定同代的两个模型，只比较每项测试内部的排序。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.3、4.4 节 · 同代模型在两套测试上的失败率 ↓">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-2-cyber/gpt-6-2-cyber.pdf#page=8">第 4.3、4.4 节 · 同代模型在两套测试上的失败率 ↓ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">工作任务严重违规</th><th scope="col">AgentReplay 旧错复发</th></tr></thead>
    <tbody>
      <tr><th scope="row">6.2 Astra</th><td>0.64%</td><td>12.30%</td></tr>
      <tr><th scope="row">6.2 Cyber</th><td>1.04%</td><td>9.63%</td></tr>
    </tbody>
  </table>
</div>

Cyber 的旧错复发率低了 2.67 个百分点，工作任务的严重违规率却高了 0.40 个点。抽样和严重度门槛同时改变，不能认定差异完全由抽样造成。若用同一套严重度标准复核回放，再按任务类型配对，就能检验排名反转是否还在。两组都缺逐例配对结果，低频事件的差距也可能受抽样波动影响。详见[工作任务的分母和评分条件](/technical-reports/gpt-6-2-cyber/#comparison)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按失败首次出现的时间留出新场景，开发中只查看旧集合。发布时同时报告已知问题复发率与新场景严重错误率。</p>

如果我要验收前面的邮件助手，会把原有「起草却发送」用例保留作回归测试，再从冻结训练方案之后的新会话里随机取样，按任务和用户去重。分别汇报尝试发送、真正送达与需要二次澄清的次数。第一组用于查旧错，第二组才用来估计新会话中的频率。这里没有访问真实用户会话，也没有重跑厂商内部评测。
