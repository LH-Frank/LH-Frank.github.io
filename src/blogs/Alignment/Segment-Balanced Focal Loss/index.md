---
layout: post
title: "技术报告 Alignment|LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence"
description: "按 OV2.5 式 3 至 5 计算沉默与触发的权重，检查第二次回答能看到哪些历史。"
archive_title: "SBFL｜等九秒再回答，十个决定该怎么分损失？"
topic: Alignment
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/alignment/segment-balanced-focal-loss/
---

Yin Xie 等，Glint Lab、MVP Lab · [arXiv:2612.38897v1](https://arxiv.org/abs/2612.38897v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.38897v1)

## Summary

用户让模型每当球进门就报一次比分。第一次进球前有九秒沉默，第二次只隔两秒。训练时既要让第一次进球得到足够的权重，也要防止九秒沉默在后续答案里反复计入损失。OV2.5 分两步处理，先划出这次回答负责的时间段，再按类别频率和预测难度分配权重。

## 领域问题

假设模型每秒输出一个控制符，S 表示继续看，R 表示开始回答。上面的目标是九个 S、一个 R、一个 S、一个 R。始终沉默就能猜中 12 个位置中的 10 个，但观众听不到一次比分。

若把整段录像分别截到两次进球时刻，得到两条训练序列，第一条的十个位置也出现在第二条里。简单地对每条序列从头监督一次，前十秒会算两遍。

<div id="study" class="reading-point"></div>

## 研究动机

一段视频中绝大多数时刻都不该说话。若每秒损失等权，大量容易判对的沉默样本会压过少量需要立刻开口的关键时刻。

[并行解码](/blogs/multimodal/fork-and-commit/)允许模型在第一条回答尚未写完时触发第二条。训练时若直接把第一条完整解说填在第一次进球之后，第二条回答就可能读到线上当时还没有生成的文字。哪些文字能被读取，哪些位置参与损失，需要分开指定。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="llava-onevision-2-5-fig-3" %}

第 2.2 节式 3 到 4 把一条多回复样本拆成多个前缀。假定提问在第 1 秒，两个触发点是第 10 秒和第 12 秒。第一段监督第 1 到 10 秒，第二段监督第 11 到 12 秒。第二条样本保留第 10 秒的 R。只有第一条回复在模拟延迟后已经完成，第二条样本才读得到写回的文字。

同一请求的后续段从上次触发后一秒开始。若是不同请求相互重叠，原文允许各段保留重叠步骤的真实控制标签。因此不能把这条规则推广成每个绝对秒数只训练一次。

式 5 给出 Segment-Balanced Focal Loss。两类都出现时，一类的基础权重等于段长除以该类次数的两倍。只有一类时权重直接取 1。然后乘以 (1−p)²，p 为正确控制符的预测概率。回答正文仍用普通交叉熵。

把第一段九个 S 的正确概率都设为 0.9，R 的概率设为 0.4。下面是演算值，末列为整类乘在负对数概率之前的系数之和。

| 类别 | 次数 | 单个基础权重 | 调制后合计 |
| --- | ---: | ---: | ---: |
| S | 9 | 5/9 | 0.05 |
| R | 1 | 5 | 1.80 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

两类的基础权重总和各为 5，经过难度调制后相差 36 倍。再乘各自的负对数概率，该段控制项的分子约为 1.655。最终分母是整个打包批次中受监督的词元数，含离线答案、在线答案和有效控制符。调制后没有再按权重和重新归一化。

<div id="comparison" class="reading-point"></div>

## 实验分析

第 3 节最后一阶段把在线与离线样本放在同一批次。StreamingBench 的 PO 要模型主动出声，RTVU 侧重回答已提出的问题。这里先看模型变大时两项表现是否一起提高。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="OV2.5 表 2，StreamingBench，PO 为主动输出，RTVU 为实时视频理解，得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38897v1#page=11">OV2.5 表 2，StreamingBench，PO 为主动输出，RTVU 为实时视频理解，得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">规模</th><th scope="col">PO</th><th scope="col">RTVU</th></tr></thead>
    <tbody>
      <tr><th scope="row">4B</th><td>63.6</td><td>82.1</td></tr>
      <tr><th scope="row">9B</th><td>52.4</td><td>86.0</td></tr>
    </tbody>
  </table>
</div>

StreamingBench 中 9B 相对 4B 的实时理解分提高 3.9，主动输出却下降 11.2。更大的模型能答对更多已问问题，未必更会挑时机。两个版本都用这套训练，分差不能用来估算 SBFL 的收益。

<div id="open-question" class="reading-point"></div>

要单独验证 SBFL，可固定截断方式、样本顺序和回复延迟，依次比较普通交叉熵、只做类别平衡、再加难度调制。然后只延长事件前的沉默区间，记录每分钟误触发次数和事件后首秒召回率。这里只核对了公式和示例，未执行训练。另一种训练标签见 [Imagining](/blogs/multimodal/imagining/)。
