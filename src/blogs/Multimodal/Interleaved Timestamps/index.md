---
layout: post
title: "技术报告 Multimodal|dots.scribe Technical Report"
description: "沿着 5 秒录音追踪时间标记、音频占位符和监督位置，再核对短片与十分钟会议的三组对照。"
archive_title: "TM2S｜每两秒插入一个数字，如何标到百分之一秒？"
topic: Multimodal
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/multimodal/interleaved-timestamps/
---

[dots.scribe](/technical-reports/dots-scribe/) · [arXiv:2612.37240v1](https://arxiv.org/abs/2612.37240v1)，式 1、式 2、表 7 · [作者部署说明，04e89be](https://github.com/studio-dots-ai/dots.scribe/blob/04e89bea7327040fbbe848d9211a088f6c117b7f/docs/USAGE.md#tm2s-parity-conditions)

## Summary

dots.scribe 每隔两秒给音频插入一次绝对秒数，输出却可以写成 4.37 秒。两秒决定输入里多久能读到一次时钟，百分之一秒是输出格式的刻度。模型能否把 4.37 与 4.38 区分开，需要额外的边界误差实验。

## 领域问题

位置编码可以告诉模型两个向量隔了多远。把这个距离换成录音秒数时，还要扣掉提示词、数字本身和其他占位符。如果录音长达十分钟，模型还要知道听到的第二声“对”在第几次讨论里出现。把前文再读一遍并不能直接得到相对于录音起点的秒数。

<div id="study" class="reading-point"></div>

## 研究动机

一种设计是在每个固定长度的片段前放一个相同的特殊词元。它清楚地标出了分界，但要知道当前位置是第几秒，仍需数前面出现过多少次。另一种设计把“已过多少秒”直接写进输入。论文把这两种做法和连续声学向量放在同一个小规模监督训练里比较。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dots-scribe-fig-2" caption="留意主干输入里的数字标记。它们给相邻声学片段提供时间参照，最终输出的起止时间仍由模型预测。" %}

用整五秒的输入推一遍。每个完整秒产生 13 个向量，每 26 个向量前写一次当前秒数，最后的非空尾块也有标记。下面从 1 开始给音频向量编号，省略提示词。

| 录音区间 | 文字标记 | 音频向量 |
| --- | --- | --- |
| 0 至 2 秒 | `0` | 1–26 |
| 2 至 4 秒 | `2` | 27–52 |
| 4 至 5 秒 | `4` | 53–65 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

计算标记次数只需将向量数除以 26 向上取整。52 个向量只有两次标记，53 个需要三次。每个标记调用原生分词器，不额外插入特殊符号。到了 100 秒，字符串长度变化，不能把“标记次数”当作“标记占用的词元数”。

输入数字和声学向量都不作为预测目标。答案 JSON 中的起止时间才参与交叉熵。作者的 vLLM 说明还要求按有效波形长度计算帧数，音频向量只写入音频占位符，计算旋转位置时把数字和占位符都算进去，并禁用多模态处理器缓存及前缀缓存。若数字被音频向量覆盖，输入仍可能长度正确，却已丢失时钟。

作者举的 20 分钟输入实际占 18,022 个位置。按每秒 13 个向量估计，音频本体占 15,600 个位置，剩余差额还包括提示、数字和格式。再预留 22,000 个输出位置，合计 40,022。在 65,536 个位置里还剩 25,514，这只是上下文预算，显存和长录音质量仍需单独检查。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 7 固定数据子集与训练日程，在完整监督微调和强化学习之前比较三种布局。AMI Short 含 602 个不超过一分钟的片段，Long 含 56 段约十分钟的录音。下列各项为百分比，越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="AMI 小规模对照 · 表 7，错误率 ↓，括号内为相对上一行的百分点变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v1#page=17">AMI 小规模对照 · 表 7，错误率 ↓，括号内为相对上一行的百分点变化 ↗</a></caption>
    <thead><tr><th scope="col">布局</th><th scope="col">短 cpWER</th><th scope="col">长 cpWER</th><th scope="col">长 DER</th></tr></thead>
    <tbody>
      <tr><th scope="row">无标记</th><td>21.85</td><td>35.11</td><td>29.72</td></tr>
      <tr><th scope="row">同一特殊词元</th><td>23.19（+1.34）</td><td>29.67（−5.44）</td><td>23.70（−6.02）</td></tr>
      <tr><th scope="row">原生秒数</th><td>21.11（−2.08）</td><td>26.47（−3.20）</td><td>21.76（−1.94）</td></tr>
    </tbody>
  </table>
</div>

在 AMI Long 上，光有重复边界就让按人词错率下降 5.44 个点，换成数字又降低 3.20。短片上第一步反而退化。特殊词元初始化也改变了，两步相加可复算最终差距，却不能精确分摊时间语义和初始化的贡献。

以无标记为起点，原生秒数最终将短片和长片的按人词错率分别降低了 0.74 与 8.64 个百分点。两种长度的差异给出了下一个要检验的问题。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让每段都用已有数字，分别填写真实秒数、相同常数与乱序秒数。保持词元长度相同，观察长片中远距离同一句话是否还会错位。</p>

cpWER 按人拼接文字，DER 在边界附近留有容差。两项都没有直接测量毫秒级偏差。若目标是字幕编辑，可在正确匹配的发言上另报边界绝对误差的中位数和第 95 百分位，并按距最近标记的距离分组。这项实验尚未做。可以对照 [Qwen-Audio 的输出标签量化](/blogs/multimodal/speaker-diarized-asr/)和 [Whisper 的窗口内时间戳](/blogs/multimodal/whisper/)。
