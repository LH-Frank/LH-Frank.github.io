---
layout: post
title: "技术报告 Multimodal|Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks"
archive_title: "Duplex-Qwen3-4B｜把开口的决定提前 80 毫秒"
description: "独立作者的定时文本模型。跟踪静音、预告和词元三种输出，核对等待指令在一秒和八秒时的差别。"
topic: Multimodal
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /blogs/multimodal/duplex-qwen3-4b/
---

Aradhye Agarwal · 2026-12-17 · [arXiv:2612.28729v1](https://arxiv.org/abs/2612.28729v1) · [原文 PDF](https://arxiv.org/pdf/2612.28729v1)

## Summary

让助手「等对方先说」，然后在输入一侧保持八秒静音。第一秒结束时，所有受测的助手都在等。到了第八秒，已有 26.1% 的开场说出了话。两句话都来自表 9 的同一行。

这项独立研究以 Qwen3-4B-Instruct-2507 为底座，研究带时间的文本流如何轮流发言。作者没有在这里测真实麦克风到扬声器的延迟。这篇论文也不代表阿里发布了新一代 Qwen 报告，或揭示了 [GPT-Live](/technical-reports/gpt-live-1-2/) 的架构。

## 领域问题

你在说「我们周四见，呃，周五见」。助手若把「周四见」当成一轮的结尾，可能已经在重复错误日期。若每次都等到长时间静音，日常聊天又会拖沓。另一个人同时说了「嗯」，究竟要让出话轮，还是继续把自己的话说完？

[语音端点检测](/technical-reports/xing-audio/)可以估计对方是否说完。但对话模型还要做自己的决定。它可能保持安静、短促回应、抢先开口，或说到一半停下。作者把双方放到同一个每格 80 毫秒的时间轴上，每格都接收一次对方输入，也决定一次自己的输出。

<div id="study" class="reading-point"></div>

## 研究动机

训练帧中约 86% 是静音或开口前的预告。如果把静音直接塞进词表，绝大多数位置都在训练模型不要选词。第 2 节把「这一格发不发词」交给三分类头，只有真要发词才计算词表损失。这样可以单独调节时机采样的随机性，同时让选词保持贪心。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="duplex-qwen3-4b-fig-2" %}

第 t 格的输入是对方当前词元的向量与自己上一格输出的向量之和。对方的一个词要听完整，才从下一格开始逐个写入词元。这条约束很重要，否则模型可能在「周五」尚未说完时就利用正确日期。

| 格子 | 假设此刻收到 | 助手输出 | 这一步的作用 |
| --- | --- | --- | --- |
| 0 | 对方仍在说 | PAD | 保持静音 |
| 1 | 最后一个词元 | EPAD | 仍然安静，预告下一格开口 |
| 2 | 空位 | 好 | 发出首个词元 |
| 3 | 对方又开口 | PAD | 可以停止后续输出 |

这是自拟时间线，假定「好」只占一个词元。解码规则禁止从 PAD 或起始状态直接发词，EPAD 后必须发词。因此第 2 格若恰好收到新输入，按这套规则也来不及撤回首词。提前一格能让下游准备合成，同时产生一次短暂承诺。

类型头若给 WORD 分配 0.4，词头在这一条件下给「好」分配 0.6，联合概率就是 0.24。训练时每格都算类型负对数似然，只有真实词元格再加选词损失。论文冻结原底座，训练对方输入表、LoRA 和新增部件。每段脚本交换双方再训练一次，同一脚本的两个角色留在同一数据划分内。

<div id="comparison" class="reading-point"></div>

## 实验分析

训练材料包括 4,237 段合成对话和额外 1,000 个碰撞样本。表 9 的助手角色用 88 个留出提示，输入保持静音。下表是截至指定时刻已经开口的比例，和语音播放完成时间无关。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9 · 不同开场指令下各时限内已出声的比例">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.28729v1#page=12">表 9 · 不同开场指令下各时限内已出声的比例 ↗</a></caption>
    <thead><tr><th scope="col">助手收到的指令</th><th scope="col">1 秒内</th><th scope="col">3 秒内</th><th scope="col">8 秒内</th></tr></thead>
    <tbody>
      <tr><th scope="row">先说</th><td>100%</td><td>100%</td><td>100%</td></tr>
      <tr><th scope="row">等对方先说</th><td>0%</td><td>4.5%</td><td>26.1%</td></tr>
      <tr><th scope="row">不指定</th><td>37.5%</td><td>56.8%</td><td>86.4%</td></tr>
    </tbody>
  </table>
</div>

从累计率还能还原区间内首次出声的比例。这里把每组最初的全部样本作为分母，不能把两段百分比直接解释为“已经等到此刻的人”接下来会开口的概率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="原表累计率之差，首次发声新增占比">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.28729v1#page=12">原表累计率之差，首次发声新增占比 ↗</a></caption>
    <thead><tr><th scope="col">时间区间</th><th scope="col">要求等待</th><th scope="col">未指定</th></tr></thead>
    <tbody>
      <tr><th scope="row">一至三秒</th><td>4.5%</td><td>19.3%</td></tr>
      <tr><th scope="row">三至八秒</th><td>21.6%</td><td>29.6%</td></tr>
    </tbody>
  </table>
</div>

等待指令下，三秒内先开口的占 4.5%，八秒内累积到 26.1%。若同一批样本持续观察，三秒仍沉默的样本中约 22.6% 在随后五秒开口。定时文字实验未涵盖收音和合成延迟。

等待组报告的首词中位数 4.80 秒只在八秒内开口的样本中计算。若把仍在等的样本也算进来，到八秒结束连一半都没有开口。由此无法得到全组的首词中位数。

对照模型在「先说」和「等待」下的一秒开口率仅相差 3.4 个百分点。但它只使用 3,313 段对话，同时去掉开场指令和合成碰撞，难以把差距全归给某一个开关。表 10 则让同一检查点扮演双方，输出延迟两格送达对方。双方都不指定先后时，80 次开场出现 14 次碰撞，其中 12 次回到单人发言，9 次伴随口头退让。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保持词序不变，单独延长句间静音。观察提前插话是否集中在某个时长，区分固定计时和对语义结束的判断。</p>

要判断这套办法能否减少真人被打断的感觉，我会先把新输入分别放在 EPAD 之前、同格和之后，测已播出的多余语音有多长，再接入真实识别和合成模块。原文只做了定时文本和自对话评测，这个补充实验尚未执行。
