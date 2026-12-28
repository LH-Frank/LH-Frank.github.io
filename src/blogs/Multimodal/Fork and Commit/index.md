---
layout: post
title: "技术报告 Multimodal|LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence"
description: "沿着一次进球和一次改判追踪上下文快照，区分新帧排队、回复生成与观众听见更正的时间。"
archive_title: "Fork-and-Commit｜模型没说完时，新画面去哪了？"
topic: Multimodal
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/multimodal/fork-and-commit/
---

Yin Xie 等，Glint Lab、MVP Lab · [arXiv:2612.38897v1](https://arxiv.org/abs/2612.38897v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.38897v1)

## Summary

[OV2.5](/technical-reports/llava-onevision-2-5/) 把接收画面和生成答案分成两条并行的计算路径。回答开始后，新画面仍能进入主序列。已启动的回答只依据触发时能看到的内容。于是系统可能已经接收了裁判的改判，正在生成的解说却还在庆祝进球。

## 领域问题

假设第 10 秒出现进球画面，解说要到第 14 秒才生成完。第 12 秒，裁判示意越位。串行系统把解码期间到达的新帧排在一旁，第 12 秒这帧至少要等两秒才轮到处理。把回答限制在一句话以内可以缩短排队时间，却没法保证每次都能在下一帧之前说完。

<div id="study" class="reading-point"></div>

## 研究动机

如果解码占用同一条输入队列，回答越长，新画面等待越久。直接把新画面塞进正在生成的话里，又可能让两个半句基于互相矛盾的事实。

让解码器每写一个字就读最新画面也有问题。一句话的前后半句可能依据不同的场景。若训练数据把更晚的结果提前写进上下文，模型还能通过偷看将来降低损失。报告第 2.3 节采用的办法是固定每条回答的观察截止时刻，让后来的信息影响下一次决定。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="llava-onevision-2-5-fig-4" %}

每秒，[APC](/blogs/vision-language/adaptive-peak-canvas/) 交出首帧和一张由其他帧组成的画布。主序列读入后预测沉默或回复。触发回复时，解码分支继承该时刻的键值缓存和递归状态，使用相同模型参数继续生成。主序列无需等它结束。

| 时刻 | 主序列能看到什么 | 第一条回答能看到什么 |
| --- | --- | --- |
| 第 10 秒 | 进球，触发回复 | 进球快照 |
| 第 12 秒 | 新到的越位信号 | 进球快照及已写出的字 |
| 第 14 秒完成后 | 下一对画布前写回全文 | 生成结束 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

这是自拟时间线。论文规定，回答按完成顺序原样写回，插在下一步视觉输入之前。若第 12 秒又触发第二条回答，它能看到越位画面和先前的触发标记，却未必读得到第一条回答的全文。训练样本也要按这种可见性截断，细节见[分段监督](/blogs/alignment/segment-balanced-focal-loss/)。

<div id="comparison" class="reading-point"></div>

## 实验分析

图 8 在同一套权重与 vLLM 下对照串行和并行，硬件是单张 A800 80GB，每帧 32 个视觉词元，三次运行取中位数。左图把帧率固定在每秒一帧，延长回答，测量新画面最长要等多久。

{% include paper-figure.html id="llava-onevision-2-5-fig-8" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 8 左，A800 单卡，1 fps，回答 2048 词元，峰值帧延迟统一换算为毫秒 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38897v1#page=15">图 8 左，A800 单卡，1 fps，回答 2048 词元，峰值帧延迟统一换算为毫秒 ↓ ↗</a></caption>
    <thead><tr><th scope="col">规模</th><th scope="col">串行</th><th scope="col">并行</th></tr></thead>
    <tbody>
      <tr><th scope="row">4B</th><td>16400</td><td>119</td></tr>
      <tr><th scope="row">9B</th><td>25200</td><td>187</td></tr>
    </tbody>
  </table>
</div>

同一权重和硬件下，9B 的峰值帧延迟从 25.2 秒降到 187 毫秒，缩短约 135 倍。它衡量新帧的等待，旧快照生成的陈述仍可能已经过时。较高输入率下还要另看超过帧间隔的数量。

右图固定回答长度为 128 个词元，数每次回复期间有多少帧延迟超过一个帧间隔。下表单位为帧。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 8 · 128 词元回复期间超出一帧时限的帧数 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38897v1#page=15">图 8 · 128 词元回复期间超出一帧时限的帧数 ↓ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">输入帧率</th><th scope="col">串行</th><th scope="col">并行</th></tr></thead>
    <tbody>
      <tr><th scope="row">4B</th><td>15</td><td>30</td><td>0</td></tr>
      <tr><th scope="row">9B</th><td>15</td><td>47</td><td>0</td></tr>
      <tr><th scope="row">4B</th><td>20</td><td>65</td><td>0</td></tr>
      <tr><th scope="row">9B</th><td>20</td><td>98</td><td>17</td></tr>
    </tbody>
  </table>
</div>

15 fps 的截止时间约为 66.7 毫秒，20 fps 则只有 50 毫秒。9B 在后一种设置仍然迟到 17 帧。实验没有给出 30 fps 的这一列，也无法从左图的 187 毫秒推算出右图有多少帧超时，两边的输入率和回答长度都变了。

<div id="open-question" class="reading-point"></div>

如果要提醒观众裁判改判，可以在解码快结束时插入与原结论相反的画面，再记录改判画面到达、主序列读入、第一次触发更正和更正送达四个时刻。后两段间隔决定观众还要听多久过时的解说。这个实验尚未执行。
