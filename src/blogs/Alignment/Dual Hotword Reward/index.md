---
layout: post
title: "技术报告 Alignment|Xing-Audio4.0-ASR Technical Report"
archive_title: "双热词奖励｜照抄提示词表能拿多少分？"
description: "按 ASR 专报复算四项奖励，区分漏词、误插和格式错误，核对困难样本筛选比例。"
topic: Alignment
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /blogs/alignment/dual-hotword-reward/
---

Xing-Audio Team · [ASR 专报 v1](https://arxiv.org/pdf/2612.01575v1) 第 3.5.3、3.6 节 · [总报告 v2](https://arxiv.org/pdf/2612.14389v2) 第 7.1.1 节 · [提示类型对照](/technical-reports/xing-audio/)

## Summary

提示里有三个人名，录音里只出现了两个。一个转写器写对两个，另一个把三个人名全写上去。按 Xing-Audio 专报第 14 页的定义，两者的热词项都可能拿满分。多写的名字会在逐字稿错误率里扣分。把录音换到没有任何候选人名的一段，热词项的计分规则又变了。

## 领域问题

会议识别常把参会名单交给模型，以便区分同音姓名。名单越长，越可能出现一个在文档里很合理、在声音里却找不到依据的词。两个目标要同时满足。说出来的名字要尽量记住，没说过的名字也不能靠猜补进去。

只按整段的字符错误率（CER）训练，一个关键名字在几百个字里可能只占很小一部分。只数提示词命中量，又会鼓励照抄。专报把逐字稿、整理稿、专名和输出结构放到同一条训练样本里检查。

<div id="study" class="reading-point"></div>

## 研究动机

总报告说明最后阶段使用 GRPO。对同一段录音生成一组回答时，假如每个回答都能满分，组内的相对差异就消失了。专报第 3.5.3 节先用监督微调后的模型对训练集贪心解码，把未拿满分的样本找出来，再针对热词和格式失败做排序。筛样用的是两项等权的分数，训练时还要算另外两项。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="xing-audio-fig-1" caption="词表从左侧提示入口影响转写。图上方同时保留多种监督信号，评估热词利用时要区分给了什么候选、模型实际写了什么。" %}

先区分两份词表。lab 是确认出现在参考文本中的词，ctx 是提示里的候选，允许有噪声。按第 3.6.3 节，匹配前会把繁体转成简体。

| 条件 | 热词项 H 的算法 |
| --- | --- |
| lab 有词 | 按命中比例 r 计算 2r / (1 + r)，一个都没中为 0 |
| lab 空，ctx 有词 | 误写任意候选为 0，一个也没写为 1 |
| 两份都空 | 给 1 |

第一行里，论文将精确率固定为 1。因此这个名为 F1 的量只随召回率变化。把它当成通常同时惩罚多报和漏报的实体 F1，会误判训练信号。

逐字稿得分 A 和整理稿得分 P 分别用各自的参考文本算 1 减去封顶为 1 的 CER。格式项 F 要求输出可以按约定 XML 解析且 `<asr>` 非空。格式错还会让 A 归零。总奖励是 **0.3A + 0.3P + 0.2H + 0.2F**。

举一个按公式演算的例子。参考逐字稿长 20 字，有两个二字人名。假定整理稿始终正确，输出格式也正确。只改变逐字稿，误插和漏写都按两个字符算。

| 逐字稿 | A | H | 总奖励 |
| --- | ---: | ---: | ---: |
| 写对两人 | 1.00 | 1 | 1.000 |
| 两人都对，额外插入第三人 | 0.90 | 1 | 0.970 |
| 漏掉一人 | 0.90 | 2/3 | 0.903 |

当两份名单分别变成「没有真热词」「有噪声候选」时，同样插入两字，A 仍为 0.90，但 H 降到 0，总分只剩 0.770。这是两条不同样本的比较。输出在真实训练中也可能同时改变整理稿，不能把 0.770 当作任何误插的固定惩罚。

<div id="comparison" class="reading-point"></div>

## 实验分析

固定同一套 ASR 系统，先在 GSR-PACE 上换一份输入。若只看整段转写，热词能减少多少错误？

<div class="evidence-scroll" role="region" tabindex="0" aria-label="ASR 专报表 7 · GSR-PACE 词错率 WER ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.01575v1#page=27">ASR 专报表 7 · GSR-PACE 词错率 WER ↓ ↗</a></caption>
    <thead><tr><th scope="col">输入</th><th scope="col">WER</th></tr></thead>
    <tbody>
      <tr><th scope="row">无上下文</th><td>6.99%</td></tr>
      <tr><th scope="row">提供热词</th><td>3.06%</td></tr>
    </tbody>
  </table>
</div>

GSR-PACE 加入热词后 WER 相对降低约 56%。该实验切换了输入条件。正文算例中多写一个人名仍得满额热词项，说明不能从较低 WER 推出误插已解决。 要量出奖励本身的贡献，还要在相同训练样本、推理提示和预算下重训一个去掉热词项的版本。

另一个复现问题在第 12 页。作者给出清洗后约 4,564 万条困难样本，随后列出两档筛选数。用这个近似基数反算如下。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 12 页 · 按约 4,564 万条样本复核抽样数量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.01575v1#page=12">第 12 页 · 按约 4,564 万条样本复核抽样数量 ↗</a></caption>
    <thead><tr><th scope="col">原文写法</th><th scope="col">基数乘比例</th><th scope="col">原文列出的条数</th></tr></thead>
    <tbody>
      <tr><th scope="row">0.2%</th><td>91,280</td><td>91,275</td></tr>
      <tr><th scope="row">0.5‰</th><td>22,820</td><td>228,188</td></tr>
    </tbody>
  </table>
</div>

第二档按条数反推约为 0.50%，是印刷比例的十倍。即便只从符合条件的较小子集按 0.5‰ 抽取，也无法得到 228,188 条。后续保留的 201,122 条与 228,188 条及约 88.14% 的保留率相符。**目前能核对的是条数之间的关系，实际筛选代码用的阈值仍待确认。**

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　交叉开关热词奖励和推理提示，分别在零命中、部分命中、全命中候选表上记录假阳性与召回。</p>
