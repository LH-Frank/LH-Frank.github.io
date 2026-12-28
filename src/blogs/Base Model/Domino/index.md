---
layout: post
title: "技术报告 Base Model|Domino: Decoupling Causal Modeling from Autoregressive Drafting in Speculative Decoding"
archive_title: "Domino｜并行写出草稿，为什么还要逐词修正？"
description: "从首个分歧点推导可接受前缀，比较 Qwen3 和 Xing-Audio 的解码结果，再估计整条链路的耗时。"
topic: Base Model
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /blogs/base-model/domino/
---

Jianuo Huang、Yaojie Zhang 等 · [Domino v1](https://arxiv.org/pdf/2605.29707v1) 图 3、图 4 与表 3、4 · [Xing-Audio4.0-ASR 专报](https://arxiv.org/pdf/2612.01575v1) 第 8–9、14–15 页 · [语音系统概览](/technical-reports/xing-audio/)

## Summary

假设一轮起草四个词元，甲猜对第 1、3、4 个，乙猜对第 1、2、3 个。逐位置打分都是四中三。若用贪心验证，甲的草稿只能连续保留一个，乙可以保留三个。**草稿最先错在哪里，比一共猜对几个更能解释验收进度。** 这里仅计草稿本身，未计目标模型另给的词元。

## 领域问题

自回归模型必须先知道上一词才写下一词。推测解码用便宜的模型先起草，再让昂贵的目标模型一次检查多个位置。草稿若逐词跑完整网络，起草本身就慢。一次并行猜所有位置则会遇到另一个问题。预测后面的词时，模型不知道自己刚才到底选了什么。

以「周四」「上午」「十点」为例，假设每个短语对应一个词元。第一个位置如果最终选了「今晚」，后面继续写「上午」就不合适。只让几个空位的隐藏向量互相交流，依然缺少已经选定的离散词元。

<div id="study" class="reading-point"></div>

## 研究动机

Domino 把需要大矩阵计算的部分放在整块上并行执行，把需要等前一词的部分交给小型循环网络。这样，在主干做完一次前向计算之后，后面的词仍然有机会依据前面的选择改变概率。是否划算，取决于多接受的词能否抵消这段串行计算。

<div id="mechanism" class="reading-point"></div>

## 方法分析

以 Xing-Audio 的实现为例，目标模型的 32 层按 0 起算，抽取第 3、11、19、27、31 层。五份 2,560 维状态拼成 12,800 维，再投影回 2,560 维。五层草稿 Transformer 看到一个长度 16 的块，开头是最后一个已确认的词元，其余位置用掩码填充。块内可以互看，历史上下文止于锚点。

{% include paper-figure.html id="domino-fig-3" %}

主干一次给出整块基础分数。第一个候选直接使用基础分数。接下来，1,024 维 GRU 依次读取已经选出的词元向量，结合对应位置的主干表示，通过 256 维瓶颈生成词表分数的修正量。把修正量加在基础分数上，就省去了每走一步都重跑完整大词表输出层的开销。最后仍由目标模型验证。

训练时为什么给修正头看正确前缀？回到开头的甲，第二个词已经被拒绝，基于这个错误词学到的第三步修正无法帮助本轮继续验收。教师强制让训练集中在前缀正确的情况。但若模型只优化修正后的分数，修正头也可能过度依赖干净前缀。作者先偏重主干损失，再把它的权重从 1 线性降至 0，逐步转给修正后的损失。

<div id="comparison" class="reading-point"></div>

## 实验分析

原论文第 5.3 节在 Qwen3-8B 贪心解码上做消融。图 4 依次比较用自行生成前缀训练、改用教师强制、再加入上述训练安排，平均接受长度从 3.80 到 3.96，再到 4.19。表 4 则对同一模型开关修正头，把接受长度和真正的速度放到一起看。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Domino 表 4 · 固定验证器，对照是否启用修正头">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2605.29707v1#page=8">Domino 表 4 · 固定验证器，对照是否启用修正头 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">平均接受长度 ↑</th><th scope="col">相对自回归解码的平均加速 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">关闭修正头</th><td>3.49</td><td>2.84 倍</td></tr>
      <tr><th scope="row">开启修正头</th><td>4.19</td><td>3.31 倍</td></tr>
      <tr><th scope="row">绝对增加</th><td>0.70</td><td>0.47</td></tr>
    </tbody>
  </table>
</div>

打开修正头后，接受长度相对增加约 20.1%，速度相对增加约 16.5%。两者不等。表 3 还能找到反例。在 GSM8K 上，EAGLE-3 平均接受长度 5.01，高于 Domino 的 4.65，但并发为 1 时，前者吞吐是基线的 2.35 倍，后者是 3.01 倍。

接受长度和加速倍数的相对增幅相差约 3.6 个百分点。修正和验证都要付出额外计算，只凭两个均值还不能反推每轮的耗时。

再看语音专报表 1，这是另一套模型和工作负载。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Xing-Audio4.0-ASR 专报表 1 · 平均接受长度与解码加速">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.01575v1#page=15">Xing-Audio4.0-ASR 专报表 1 · 平均接受长度与解码加速 ↗</a></caption>
    <thead><tr><th scope="col">ASR 测试集</th><th scope="col">接受长度</th><th scope="col">解码加速</th></tr></thead>
    <tbody>
      <tr><th scope="row">short2</th><td>11.652</td><td>7.977 倍</td></tr>
      <tr><th scope="row">short3</th><td>6.973</td><td>4.422 倍</td></tr>
      <tr><th scope="row">long2</th><td>5.584</td><td>3.673 倍</td></tr>
    </tbody>
  </table>
</div>

仅 short2 与 short3 就相差很大，不能只靠名称中的长短来解释。更重要的是，用户要等的还包括收音、编码和排队。假设一条串行链路原来耗时 1 秒，解码占 400 毫秒，即使用 7.977 倍代入，总时间仍有约 650 毫秒，整体加速约 1.54 倍。这个估算假定其他时间不变，真实流式服务还可能重叠执行。本文没有跑硬件测速。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按音频噪声与语速交叉分桶，在相同并发下记录拒绝位置分布。短录音是否总能更早形成稳定草稿？</p>
