---
layout: post
title: "技术报告 Multimodal|Qwen-Audio-3.1-ASR Technical Report"
archive_title: "Speaker-Diarized ASR｜说话人编号和时间戳的训练权重"
description: "从编号占总损失的 1.97% 算起，分清十倍权重、80 毫秒量化和按人评测分别解决什么问题。"
topic: Multimodal
lang: zh-CN
date: 2026-12-16 00:00:00 +0800
permalink: /blogs/multimodal/speaker-diarized-asr/
---

Alibaba Token Foundry · [arXiv:2610.28711v1](https://arxiv.org/abs/2610.28711v1) · 2026-10-20 · [原文 PDF](https://arxiv.org/pdf/2610.28711)

[Qwen-Audio-3.1-ASR](/technical-reports/qwen-audio-3-1-asr/) · 第 3.4.2、3.5.2 节，图 5、图 6、表 7

## Summary

说话人编号在训练文本中只占几个数字，却决定了后面一整句话记在谁名下。Qwen-Audio 团队只把编号数字的交叉熵权重提高到 10。时间戳已经占了近一半的未加权损失，作者对它采取了另一种处理，将标注从毫秒精度对齐到 80 毫秒一格的音频表示。

## 领域问题

甲说“明天交”，乙说“今天就要”。把两个编号从头到尾互换，读者依然能区分两个人。只把第二句也记到甲名下，逐字稿一个字都没错，读者却会以为甲临时改了主意。

说话人分离转写将录音内的说话人标识、起止时间和原话写到同一串输出中。同一个人再次出现要沿用原编号，两个人同时说话则允许区间交叠。普通转写的错误率无法单独检查这些条件。

<div id="study" class="reading-point"></div>

## 研究动机

{% include paper-figure.html id="qwen-audio-3-1-asr-fig-5" caption="左侧用数量和损失两种占比衡量说话人编号的影响。右侧的权重变化正是下一节要复算的干预。" %}

先看图 5 左侧的统计。将一类 token 的损失份额除以它的数量份额，就能估算这类 token 的平均损失相对于全体均值有多大。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 5 · 用损失份额除以数量份额，复算平均每词元的相对损失">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.28711v1#page=10">图 5 · 用损失份额除以数量份额，复算平均每词元的相对损失 ↗</a></caption>
    <thead><tr><th scope="col">监督目标</th><th scope="col">数量份额</th><th scope="col">未加权损失份额</th><th scope="col">单个 token 相对均值</th></tr></thead>
    <tbody>
      <tr><th scope="row">说话人编号数字</th><td>2.90%</td><td>1.97%</td><td>0.68 倍</td></tr>
      <tr><th scope="row">时间戳</th><td>33.44%</td><td>49.51%</td><td>1.48 倍</td></tr>
      <tr><th scope="row">格式标记</th><td>14.48%</td><td>约 0.23%</td><td>约 0.016 倍</td></tr>
      <tr><th scope="row">转写文字</th><td>46.50%</td><td>47.74%</td><td>1.03 倍</td></tr>
      <tr><th scope="row">其余</th><td>2.68%</td><td>约 0.55%</td><td>约 0.21 倍</td></tr>
    </tbody>
  </table>
</div>

如果只按损失小来决定给谁加权，最先选中的会是格式标记。作者观察到模型已经能可靠输出格式。编号的错误则会改变整句话的归属。两类 token 的损失都低，出错的后果差别很大。

<div id="mechanism" class="reading-point"></div>

## 方法分析

**先固定模型，看看权重本身改了什么。** 将原损失总量设为 100，编号部分为 1.97。只给编号数字乘 10，其余维持原值，新的相对总量为 98.03 + 19.70 = 117.73。于是编号占 19.70 / 117.73，约为 **16.73%**。时间戳份额同时变为约 42.05%，转写文字约 40.55%。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="由编号占损失 1.97% 复算，20 倍为假设">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.28711v1#page=10">由编号占损失 1.97% 复算，20 倍为假设 ↗</a></caption>
    <thead><tr><th scope="col">编号权重</th><th scope="col">占新总损失</th></tr></thead>
    <tbody>
      <tr><th scope="row">1 倍</th><td>1.97%</td></tr>
      <tr><th scope="row">10 倍</th><td>16.73%</td></tr>
      <tr><th scope="row">20 倍</th><td>28.67%</td></tr>
    </tbody>
  </table>
</div>

这次重算保持每个位置的预测概率不变。它只说明在这份损失分布上改变权重的即时效果。训练后概率会变，梯度方向也不同，不能由 16.73% 推出参数更新的占比。编号的出现次数和目标序列都没变。

{% include paper-figure.html id="qwen-audio-3-1-asr-fig-6" %}

**再看时间标注。** 编码器和适配器每秒给出 12.5 帧，间隔 80 毫秒。图 6 用 137 毫秒举例，量化后的目标为 160 毫秒，偏移 23 毫秒。如果统一取最近格点，理想情况下单个边界的量化误差上限是 40 毫秒。模型仍可能选错格点，这个上限只约束标签的舍入。相邻两个很短的边界还可能落到同一格。

这个时间尺度只适用于文中这套 ASR 表示。[Captioner](/technical-reports/qwen-audio-3-1-captioner/) 每秒输出 6.25 个音频嵌入，报告采用 160 毫秒粒度。读写两种标注时需要分别记录步长。

<div id="comparison" class="reading-point"></div>

## 实验分析

第 3.5.2 节使用三类奖励。DER 统计漏掉、多报和认错的说话人时间。cpWER 将每人的文字拼起来，再寻找整体错误最小的编号配对。因此全文一致地互换编号可以得到零错，把两人合成一人却无法靠重新编号纠正。tcpWER 进一步要求相匹配的词在时间上也相容，能约束文字正确、发生时间错误的情况。

报告称，单独提高编号权重后 DER 和 cpWER 都有改善。相同训练数据混合下，80 毫秒目标也比 1 毫秒目标收敛更快。图 6 只画了归一化训练进度上的损失曲线，省略绝对损失和迭代步数。表 7 的最终系统还经历了后续训练，无法用两种成品模型的差值计算十倍权重的独立收益。

表 7 统一切成约四分钟的录音。按第 2.4 节的命名，原表无后缀的 ASR 是非流式 Flash。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · 固定同一评测集，比较 Flash 与 Next，每格为 DER / cpWER（%）↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.28711v1#page=27">表 7 · 固定同一评测集，比较 Flash 与 Next，每格为 DER / cpWER（%）↓ ↗</a></caption>
    <thead><tr><th scope="col">会议</th><th scope="col">Flash</th><th scope="col">Next</th></tr></thead>
    <tbody>
      <tr><th scope="row">AISHELL-4</th><td>3.26 / 15.02</td><td>2.70 / 13.51</td></tr>
      <tr><th scope="row">AliMeeting-test</th><td>2.11 / 15.78</td><td>2.15 / 12.04</td></tr>
      <tr><th scope="row">MLC-SLM</th><td>1.80 / 12.35</td><td>1.78 / 12.60</td></tr>
      <tr><th scope="row">MagicData-RAMC</th><td>3.08 / 13.32</td><td>3.18 / 13.58</td></tr>
    </tbody>
  </table>
</div>

在 AliMeeting 上，按人合并后的文字错误率低 3.74 个百分点，按时间算的分离错误率高 0.04 个百分点。MLC-SLM 的方向反过来。只统计每段归给了谁，与按持续时间计算错误，可能对短插话有不同反应。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定录音，比较整段一致换号、只换一句和漏掉重叠者。用 cpWER 与带时间约束的 tcpWER 找出被编号置换掩盖的错误。</p>

一种可复核的后续实验是把编号权重设为 1 或 10，时间网格设为 1 或 80 毫秒，交叉得到四组。固定初始参数、录音顺序和更新次数，先在监督微调结束时评测，再检查短于 160 毫秒的插话中有多少边界被合并。如果整体 DER 下降而短插话漏检上升，做会议纪要和做逐帧字幕就可能需要不同的时间网格。这里尚未执行这组训练。
