---
layout: post
title: "技术报告 Multimodal|dots.scribe Technical Report"
description: "从 30B 教师到 2.35B 学生，拆解两秒时间标记、蒸馏与约束解码，用盲测和长会议检验迁移范围。"
archive_title: "dots.scribe Mini｜重叠说话听得更全，为什么人数反而更容易错？"
topic: Multimodal
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /blogs/multimodal/dots-scribe-mini/
---

dots.scribe Team · 2026 年 12 月 26 日修订 · [arXiv:2612.37240v2](https://arxiv.org/abs/2612.37240v2) · [原文 PDF](https://arxiv.org/pdf/2612.37240v2) · [报告解读](/technical-reports/dots-scribe/)

## Summary

160 场远场盲测里，Mini 找回了 93.02% 的持续重叠事件，30B 找回 91.90%。按整场会议计算，Mini 却只在 110 场报对人数。要判断小模型能否接手纪要整理，先得分清楚**谁在同时说话、谁说了哪些字、全场出现过几个人**。

## 领域问题

三人会上，甲和乙一直交谈，丙只插过一句话。系统可以把那句话记在乙的名下，同时正确标出那一刻有两个人开口。按重叠区间计分，这次插话能得分。按全场人数计分，三人被记成两人，整场判错。这个例子解释两项指标为什么可以反向变化，原文没有逐场给出误判原因。

<div id="study" class="reading-point"></div>

## 研究动机

如果换掉语言主干后，还要重做说话人编号、时间标记和导出格式，小模型节省的部署成本会被接口改造抵消。修订版第 2.5 节保留同一份输出约定，让大小模型都能直接表达两个发言区间的交叠。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dots-scribe-fig-2" caption="初版图 2 展示 30B 教师。Mini 沿用两秒分块、普通十进制时间标记和有重叠的 JSON 区间。下方的 MoE 方框只对应教师，学生改为稠密主干。" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="修订版表 1 · 共同输入为 16 kHz 单声道，维度和层数按组件统计">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=4">修订版表 1 · 共同输入为 16 kHz 单声道，维度和层数按组件统计 ↗</a></caption>
    <thead><tr><th scope="col">组件</th><th scope="col">30B 教师</th><th scope="col">Mini 学生</th></tr></thead>
    <tbody>
      <tr><th scope="row">音频塔</th><td>32 层，宽 1,280，20 头</td><td>24 层，宽 1,024，16 头</td></tr>
      <tr><th scope="row">音频输出</th><td>13 Hz</td><td>13 Hz</td></tr>
      <tr><th scope="row">语言主干</th><td>48 层 MoE，约 3B 激活</td><td>28 层稠密，1.7B</td></tr>
      <tr><th scope="row">分组查询</th><td>32 个查询头，4 个 KV 头</td><td>16 个查询头，8 个 KV 头</td></tr>
      <tr><th scope="row">上下文</th><td>65,536</td><td>81,920</td></tr>
    </tbody>
  </table>
</div>

**输入与时钟。** 每两秒产生约 26 个音频位置，前面插入已有词表能表达的十进制秒数。两个分词器词表不同，能共享的是时间表示和输出含义。学生由 Qwen3-ASR-1.7B 初始化，全模型约 2.35B，BF16 权重约 4.70 GB，运行还需要缓存和中间张量。

**蒸馏与强化学习。** 学生先从教师学习带发言人标签的转录及重叠处理，再使用可验证奖励的 [GSPO-token](/blogs/alignment/gspo-token/)。稠密网络没有每个词元选择哪位专家的问题，因此去掉路由回放。论文没有列出未蒸馏、只蒸馏、再加强化学习的同规模三组成绩，以下只能比较最终系统。

**解码。** XGrammar 约束 JSON 结构，AntiRep 抑制正文循环和完全重复的片段，同时允许每条记录重复使用键名。若同一人被拆为两个合法编号，格式仍能通过。语法约束不能替代身份核验。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 先分清每一列按什么计数

{% include paper-figure.html id="dots-scribe-v2-fig-6" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · CHiME-8 NOTSOFAR-1 单通道盲测，160 场，单位 %">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=15">表 3 · CHiME-8 NOTSOFAR-1 单通道盲测，160 场，单位 % ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">tcpWER ↓</th><th scope="col">DER ↓</th><th scope="col">重叠 F1 ↑</th><th scope="col">SOR ↑</th><th scope="col">人数正确 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">MOSS-Transcribe-Diarize</th><td>29.18</td><td>11.09</td><td>66.57</td><td>57.48</td><td>60.00</td></tr>
      <tr><th scope="row">GPT-6.3 Astra</th><td>22.76</td><td>12.25</td><td>46.33</td><td>29.57</td><td>96.25</td></tr>
      <tr><th scope="row">30B</th><td>23.25</td><td>5.43</td><td>85.19</td><td>91.90</td><td>83.12</td></tr>
      <tr><th scope="row">Mini</th><td>25.56</td><td>6.26</td><td>87.20</td><td>93.02</td><td>68.75</td></tr>
    </tbody>
  </table>
</div>

tcpWER 按说话人配对，词的参考时间两端各容许 5 秒。DER 统计漏报、多报和错分的发言时长，在参考边界留出 ±0.25 秒。重叠 F1 同时考虑重叠时长的准确与召回。SOR 按 9,482 个至少持续 0.6 秒的事件计数，覆盖其中一次的一半就算找回。具体判定见[原文时间轴复算](/blogs/evaluation/overlap-recall/)。

MOSS 提供另一套端到端系统的参照。Astra 的人数正确率高达 96.25%，SOR 却只有 29.57%。Mini 在这两列的顺序恰好相反。Mini 的 68.75% 乘以 160 恰为 110 场。30B 印刷值 83.12% 对应约 133 场。两者约差 23 场，汇总表没有告诉我们哪些场两者同时答对。

### 人多和时间长会怎样

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.2 节与图 6b · 按参会人数分层，DER@0.25s % ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=16">第 4.2 节与图 6b · 按参会人数分层，DER@0.25s % ↓ ↗</a></caption>
    <thead><tr><th scope="col">人数</th><th scope="col">30B</th><th scope="col">Mini</th><th scope="col">Mini 多出的错误点数</th></tr></thead>
    <tbody>
      <tr><th scope="row">6</th><td>3.06</td><td>6.58</td><td>3.52</td></tr>
      <tr><th scope="row">7</th><td>10.22</td><td>14.40</td><td>4.18</td></tr>
    </tbody>
  </table>
</div>

七人组只有 16 场。比较同一组可以避免把不同的人数组成混进来，但没有固定房间声学条件和插话密度。另一种检查是取同一语料的短片和长录音。按[表 2](https://arxiv.org/pdf/2612.37240v2#page=13)，Mini 的持续重叠召回在 AISHELL-4 从 81.46% 降至 70.82%，在 AliMeeting 只从 87.20% 降至 87.08%。仅报告“会议变长”解释不了两组相差十多个点的变化。

### 四十分钟究竟测了什么

以 40 分钟估算，音频约占 2,400 × 13 = 31,200 个位置。离线 vLLM 可以把输出预算扩到 44,000 个词元。两项相加后，81,920 个位置还余 6,720，时间数字、提示和其他特殊标记也要从中扣。算式只能检查总量是否可能放下。

[第 9 页](https://arxiv.org/pdf/2612.37240v2#page=9)另报 BF16 下 12 场 31 至 40 分钟会议，12 场都完成解码，11 场报对人数。没有同批词错率与持续重叠召回，跨场景评估也仍在进行。选择默认切片长度时，作者建议的 20 分钟证据更充分。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　用同一批长会议，分别一次处理全场和按停顿切为两段。先固定权重和解码配置，再分开测切点两侧的身份错配、全场人数、重叠召回和峰值内存。本文没有运行模型，人数换算和词元预算均按原表复算。</p>
