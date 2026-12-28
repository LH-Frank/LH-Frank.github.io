---
layout: post
title: "技术报告 Multimodal|Imagining: Text-Only Training for Streaming Omni-Modal Interaction"
description: "追踪 3.6 万条合成对话如何训练 Qwen3-Omni，按是否持续自主触发重读六套流式评测。"
archive_title: "Imagining｜只用文字，能教模型等到提示音再报数吗？"
topic: Multimodal
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/multimodal/imagining/
---

Haolin He 等，香港中文大学、Alibaba Token Hub 等 · [arXiv:2612.38500v1](https://arxiv.org/abs/2612.38500v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.38500v1)

## Summary

有人站在电子秤前，要求“提示音响的时候告诉我读数”。模型要等声音出现，再读那一刻的数字。Imagining 用文字描述每秒看见和听见的内容，让 [Qwen3-Omni](/technical-reports/qwen3-omni/) 的语言组件练习等待。测试时换回真实音视频，冻结的编码器继续负责感知。

这项工作来自香港中文大学、Alibaba Token Hub、复旦大学和上海交通大学。纯文本指这次流式微调使用的材料。底座在此前已经学过声音和图像。

## 领域问题

给一条静态问答“秤上显示什么”，即便答案完全正确，也没有训练下面两个决定。数字在变但提示音未响时应当保持沉默。响过一次后，用户要求的究竟是只报一次，还是每响一次都要重报？

真实录像要覆盖这些差异，需要恰巧录下事件、给请求配上时间、再为等待和回复逐秒标注。分别写出这些条件，更容易构造同一场景下的多种任务。

<div id="study" class="reading-point"></div>

## 研究动机

把任务拆成两件可以分别出错的事。一是识别提示音和数字，二是把两者组合成触发条件。若底座已能辨认两种信号，就有机会只用文字调整第二种行为。相反，细小数字读不清时，训练中再多次写出清楚的读数也不能直接教会视觉编码器辨字。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="imagining-fig-2" %}

第 4 节用 72 张任务卡规定时长、回复次数与输出格式，每张产生 500 条训练对话，另留 25 条验证。36,000 条中，31,776 条只描述视频，4,224 条描述同步音视频，占 11.73%。脚本检查秒数是否连续、回答次数和格式是否正确，在无需回答处填入 [silence]。这些规则能发现少写一秒，无法单凭格式判断一个提示音与真实环境是否相符。

训练时系统提示额外解释如何理解描述标签。推理时这段指令被移除，实际画面与声音交给原来的编码器。训练只更新 Qwen3-Omni-30B-A3B-Instruct 的语言部分。训练 500 步，每 50 步在同一组 1,800 条文本对话上验证。六项测试统一采用第 250 步的检查点，验证损失为 0.2696。

式 3 给回答词元的损失乘以 λ，沉默词元权重为 1，两个集合都含结束标记和换行。分母仍是两类词元的总个数，之后按对话平均。举例说，若一条对话有 4 个回复词元、6 个沉默词元，每个负对数概率都为 1，假设 λ 取 2，损失就是 14/10。这里的 2 仅用于演算，v1 式 3 与图 7 的超参数表没有列出具体取值。另一种按时间段分配权重的方案见 [SBFL](/blogs/alignment/segment-balanced-focal-loss/)。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 1 为同一协议下重跑的五个模型，附录表 2 合计 23,705 题。下表逐行与该项最高的基线比较，分数均按原表的 0 至 100 标度。只有前两行在一次提问后保留先前的回答和等待决定，让模型逐秒自主响应。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 各任务对照本行最强基线，末列为得分差">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38500v1#page=7">表 1 · 各任务对照本行最强基线，末列为得分差 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">本文</th><th scope="col">最强基线</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">ProactiveVideoQA</th><td>36.11</td><td>35.71</td><td>+0.40</td></tr>
      <tr><th scope="row">OmniPro</th><td>22.69</td><td>22.61</td><td>+0.08</td></tr>
      <tr><th scope="row">StreamingBench</th><td>71.16</td><td>61.02</td><td>+10.14</td></tr>
      <tr><th scope="row">OVBench</th><td>51.57</td><td>56.46</td><td>−4.89</td></tr>
      <tr><th scope="row">ODV-Bench</th><td>57.14</td><td>55.39</td><td>+1.75</td></tr>
      <tr><th scope="row">OVO-Bench</th><td>69.16</td><td>59.93</td><td>+9.23</td></tr>
    </tbody>
  </table>
</div>

表里每一行的最强对手可以不同。把 Sage-Interaction 固定下来，还能再问一次同一对系统在哪类事件上差异最大。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="论文第 7 页，固定同一对手，分数 ↑，各列计分规则不同">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38500v1#page=7">论文第 7 页，固定同一对手，分数 ↑，各列计分规则不同 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">ProactiveVideoQA</th><th scope="col">OmniPro</th><th scope="col">StreamingBench</th></tr></thead>
    <tbody>
      <tr><th scope="row">Sage-Interaction</th><td>35.71</td><td>14.86</td><td>61.02</td></tr>
      <tr><th scope="row">Imagining</th><td>36.11</td><td>22.69</td><td>71.16</td></tr>
    </tbody>
  </table>
</div>

OmniPro 把相距不超过两秒的相邻回复合并后，用联合 F1 同时考查内容和时机。相对 Sage-Interaction，差距是 7.83 分。对照该项最强的 MiniCPM-o 4.5，差距只剩 0.08 分，且没有配套的不确定性估计。这个例子说明比较同一对系统和逐项挑战最优结果各自回答了什么问题。

附录 A.1 与 A.6 还解释了一个容易误读的例外。StreamingBench 的 4,500 题里有 250 道主动输出题，评测器逐秒重开会话、重放前缀并询问是否该说话，触发后再开新会话作答。这和连续在线等待时要自己记住“刚才已经报过一次”有区别。ODV-Bench 则只用非空回复计算任务内准确率，整项不答才记零，最后按原题量加权。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在同一批事件上对比连续会话和每秒重开，保持可见前缀一致，统计已答事件重复触发、应答超时与答错内容的比例。</p>

论文比较了不同底座的完整系统。要单独衡量文字训练的贡献，可固定同一个 Qwen3-Omni，给同一视频分别配上准时、提前一秒和缺失的提示音，分别统计报数误差、抢答与漏答。上文只核对了评测协议和数值，没有执行这项干预。
