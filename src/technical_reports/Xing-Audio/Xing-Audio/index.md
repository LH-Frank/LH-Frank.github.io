---
layout: page
title: "技术报告 Xing-Audio|Xing-Audio Technical Report: Building Open Speech Intelligence for Real-World Applications"
description: "对照中国电信星辰团队的总报告与 ASR 专报，追踪提示信息如何改变专名、说话人和接话判断。"
model: Xing-Audio
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /technical-reports/xing-audio/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

中国电信星辰人工智能实验室 · Xing-Audio Team · [总报告 v2](https://arxiv.org/abs/2612.14389v2) · [12 月 9 日初版](https://arxiv.org/pdf/2612.14389v1) · [12 月 17 日修订版](https://arxiv.org/pdf/2612.14389v2) · [12 月 1 日 ASR 专报](https://arxiv.org/pdf/2612.01575v1) · 2026-12-19 收录

<div id="study" class="reading-point"></div>

假设会议里有人说「下周请程晖来」。语音系统如果写成「陈辉」，给它补一句「这是项目周会」有用吗？换成参会名单呢？Xing-Audio 的两组实验正好能把这两个问题分开。

在 GSR-PACE 上，不提供上下文时，Xing-Audio 4.0 ASR 的词错误率为 6.99%。补领域信息后是 6.70%，提供对话历史后是 4.14%，给热词表后是 3.06%。**能拿到可靠专名表的团队，值得先测热词。只有会议主题的团队，不能按热词那一列估计收益。** 上面的名字是示例，分数来自 ASR 专报表 7。

<div id="mechanism" class="reading-point"></div>

## 语音特征怎样进入语言模型

{% include paper-figure.html id="xing-audio-series-fig-1" %}

总报告第 7.1.1 节和专报第 3 节描述了同一条识别路径。约六亿参数的语音编码器提取特征，动态切块支持流式和整段输入。适配器先对一句话的特征取平均，再计算专家权重。专报第 8 页给出的实现有两个专家，按权重混合输出。这种设计让方言和语言差异影响整段映射。一句话内部突然切换方言时，句级权重能否跟上，仍需按切换位置测。

{% include paper-figure.html id="xing-audio-fig-1" %}

训练先补充方言翻译能力，再冻结编码器和语言模型做模态对齐。适配器同时接收语言模型、CTC 和专家辅助损失，其中 CTC 系数为 0.1。随后开放适配器与语言模型做监督微调，让指令区分逐字记录、去口吃、规范化和翻译。最后一阶段仍冻结语音编码器，在模型自己容易出错的样本上做强化学习。

这里有两个容易混在一起的改动。[双热词奖励](/blogs/alignment/dual-hotword-reward/)规定抄入错误人名和漏掉正确人名如何计分。[Domino 草稿模型](/blogs/base-model/domino/)负责减少逐词解码需要的等待。生成更快和识别更准各有一组实验。下文引用的总报告表 12 比较的是成品服务，没有单独移除奖励、路由器或某类训练数据。

<div id="comparison" class="reading-point"></div>

## 同一批音频，换一份提示

把总报告表 12 和 ASR 专报表 7 对齐，后者明确标注指标是词错误率（WER，越低越好）。下表列出三种服务，四种提示各自与无提示比较。不能把相邻两列当成逐步叠加。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="GSR-PACE · 词错率 WER ↓，括号为相对无提示少出的错误百分点。负数表示变差">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.01575v1#page=27">GSR-PACE · 词错率 WER ↓，括号为相对无提示少出的错误百分点。负数表示变差 ↗</a></caption>
    <thead><tr><th scope="col">输入</th><th scope="col">Xing-Audio 4.0</th><th scope="col">Qwen-Audio-3.1-ASR-Flash</th><th scope="col">Hy-ASR-3.0-preview</th></tr></thead>
    <tbody>
      <tr><th scope="row">无上下文</th><td>6.99%</td><td>5.93%</td><td>5.57%</td></tr>
      <tr><th scope="row">长上下文</th><td>4.92%（2.07）</td><td>5.98%（−0.05）</td><td>5.51%（0.06）</td></tr>
      <tr><th scope="row">热词</th><td>3.06%（3.93）</td><td>4.52%（1.41）</td><td>5.05%（0.52）</td></tr>
      <tr><th scope="row">对话历史</th><td>4.14%</td><td>5.72%</td><td>5.56%</td></tr>
      <tr><th scope="row">领域</th><td>6.70%</td><td>6.00%</td><td>5.57%</td></tr>
    </tbody>
  </table>
</div>

GSR-PACE 无上下文时 Xing 的 WER 比 Hy 高 1.42 个百分点，加热词后反而低 1.99。原始能力与利用提示的能力给出相反次序。换成不可靠候选，差距可能再次变化。 部署前还要问，名单是开会前就能得到，还是听完录音才整理出来的。后者包含了线上当时没有的信息。

### 有效的提示到了另一个测试集还能领先吗

总报告表 11 把 ContextASR 上的普通词错率与命名实体部分的 NE-WER 分开。两列的分母分别是全部参考词与所考查的实体词。先在 Xing-Audio 内部逐行比较提示粒度，再在同样给细粒度提示时与 Hy-ASR 对比。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="总报告表 11 · ContextASR 词错误率（%）↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.14389v2#page=21">总报告表 11 · ContextASR 词错误率（%）↓ ↗</a></caption>
    <thead><tr><th scope="col">模型与条件</th><th scope="col">WER</th><th scope="col">NE-WER</th></tr></thead>
    <tbody>
      <tr><th scope="row">Xing-Audio，无提示</th><td>3.71</td><td>23.60</td></tr>
      <tr><th scope="row">Xing-Audio，粗粒度</th><td>3.64</td><td>23.01</td></tr>
      <tr><th scope="row">Xing-Audio，细粒度</th><td>2.32</td><td>10.32</td></tr>
      <tr><th scope="row">Hy-ASR-3.0-preview，细粒度</th><td>1.25</td><td>7.04</td></tr>
    </tbody>
  </table>
</div>

从无提示到粗粒度，实体词错误率只少了 0.59 个百分点，换成细粒度又少了 12.69 个点。即便如此，Hy-ASR 在同条件下仍低 3.28 个点。对提示最敏感的系统和拿到提示后出错最少的系统可能不同。

要估计词表质量可能带来的损失，还可以做一个压力测试。逐步混入音近但没出现的实体，找出误插代价抵消召回收益的污染比例。

## 谁说的，什么时候说完

会议记录还需要把话记到正确的人名下。总报告表 13 的 AliMeeting 一列给出了一个很小却能改变排序的例子。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="总报告表 13 · AliMeeting 两类错误率 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.14389v2#page=22">总报告表 13 · AliMeeting 两类错误率 ↓ ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">说话人分离错误率 DER</th><th scope="col">带时间约束的最小置换词错误率 tcpWER</th></tr></thead>
    <tbody>
      <tr><th scope="row">Xing-Audio 4.0 ASR</th><td>5.56%</td><td>15.89%</td></tr>
      <tr><th scope="row">MOSS-Transcribe-Diarize-pro</th><td>5.68%</td><td>15.49%</td></tr>
    </tbody>
  </table>
</div>

两项都是越低越好。按说话时长看，前者占优 0.12 个百分点。把转写词和时间约束一起算进去，后者低 0.40 个百分点。差值很小，报告没有给出这两项差值的置信区间。若目标是按人归档发言，仅看 DER 会漏掉文字错误。另见[说话人标注与时间约束](/blogs/multimodal/speaker-diarized-asr/)和 [Qwen 的识别报告](/technical-reports/qwen-audio-3-1-asr/)。

### 用户只是停了一下，系统会不会抢话

第 7.1.3.7 节让模型结合声音和未完成的流式转写判断话轮状态。文字断在半途时，声学信息可以帮助补齐结尾。反过来，文字看起来完整，语气却还在继续，也可以判为未完。EasyTurn-en 分别统计两类样本中判断正确的比例。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 · EasyTurn-en 话轮状态分类准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.14389v2#page=22">表 15 · EasyTurn-en 话轮状态分类准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">完整句</th><th scope="col">未完句</th></tr></thead>
    <tbody>
      <tr><th scope="row">Xing-Audio4.0-ASR</th><td>97.48</td><td>72.57</td></tr>
      <tr><th scope="row">Qwen-Audio-3.1-Realtime</th><td>99.69</td><td>83.61</td></tr>
      <tr><th scope="row">X2-Turn</th><td>92.10</td><td>84.60</td></tr>
    </tbody>
  </table>
</div>

只测完整句时，Xing-Audio 高于 X2-Turn 5.38 个百分点。只测未完句时，它却低 12.03 个点。若用户经常中途停顿，第二列更接近误判风险。系统是否真的抢话还取决于开口策略和等待阈值。关于如何安排第一声，可以对照[另一项双通道文本研究](/blogs/multimodal/duplex-qwen3-4b/)。

## 合成端怎样判断语气

第 7.2 节把环境、说话人、按时间排列的内容、局部表达分开标注。训练时跨文本、风格、方言和环境配对，语义表征由教师蒸馏，音色和表达风格分别提供条件。可以据此设计一个小测试，固定说话人和文本，只改变停顿位置，再检查语义有没有跟着变。作者在第 9 节仍把多条件组合列作难点。

第 6.4 节的 [TTSJudge](/blogs/evaluation/real-judge/) 评的是两段音频中人更喜欢哪一段。它和人的系统胜率相关系数为 0.96，细粒度逐对预测准确率为 65.36%。这两个数描述评委，与上述合成器本身的自然度分数是两回事。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　将同一批会议的转写、说话人归属和热词提取分别替换成真值，比较会议纪要中行动人和日期的错误数。哪一步替换后减少得最多，就优先排查这一步与下游的接口。</p>

## 版本和数据范围

初版第 5.1、6.3、6.4 节的 TELEVAL、UniFE、REAL-Judge，在修订版对应位置写作 InteractionEval、UniFrontEnd 和 TTSJudge。第 6.4 节仍沿用 REAL 的研究框架。这里按修订版索引，保留初版便于核对，名称变化本身无法证明模型重训。

总报告第 4 节把约 252.6 万小时原始索引和处理后约 196.5 万小时语音分开。后者包括分段、单说话人和片段两端静音等筛选。表 3 又分别说明索引、结构化输出和原音频的适用范围。这些数据不能直接当成某一个服务的训练时长或可下载原音频量。本文核对了两版原文和专报，未重跑服务。

</div>
