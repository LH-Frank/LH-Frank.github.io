---
layout: page
title: "技术报告 LIVoice|LIVoice-Simul Technical Report: 0.6B and 4B End-to-End Streaming Speech-to-Speech Simultaneous Translation Models"
description: "腾讯开源同传报告。用同一组中英音频对照首音、播完时间和停顿，复算读写阈值实验。"
model: LIVoice
lang: zh-CN
date: 2026-12-18 00:00:00 +0800
permalink: /technical-reports/livoice-simul/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

腾讯 IEGG · Hao Guo 等 · 2026-12-16 提交 · [arXiv:2612.26159v1](https://arxiv.org/abs/2612.26159v1) · [报告原文](https://arxiv.org/pdf/2612.26159v1) · [官方项目](https://github.com/Tencent/LIVoice-Simul) · 2026-12-18 收录

<div id="study" class="reading-point"></div>

在 FLEURS 中译英测试中，听众等了 3.196 秒就能听见小模型的第一段译音。大模型要等 4.516 秒。但原声结束后，反倒是大模型先把话说完。**开口早了 1.320 秒，收尾却晚了 1.197 秒。** 这两个差值都来自表 4 的分组中位数，不能把它们拼成某一句话的播放记录。

<div id="mechanism" class="reading-point"></div>

## 为什么要单独学会等待

英语里听到 “The committee has” 时，可以先把主语说出来。接下来是批准、否决还是推迟，动词出现前很难确定。译文一旦播出，解码器就失去了回头改词的机会。

{% include paper-figure.html id="livoice-simul-fig-2" %}

腾讯把这个选择放在 Thinker 上。0.6B 与 4B 指 **Thinker 的规模**，分别采用 Qwen3-0.6B 和 Qwen3.5-4B，此外还各有约 0.1B 和 0.6B 的 Talker。小模型支持中英双向。大模型增加中日、中韩、英日、英韩双向，共十个方向，其中没有日语与韩语互译。

[Qwen3-Omni](/technical-reports/qwen3-omni/) 讨论过接收尾包后怎样尽快合成第一帧声音。同传的计时早得多，从说话人刚开始说话算起。每收到若干个 640 毫秒的音频块，Thinker 选择等下一块，或者提交一段不会再改的译文。只有提交的词及其上下文会经[双路门控](/blogs/multimodal/dual-path-gating-bridge/)送给 Talker。

{% include paper-figure.html id="livoice-simul-fig-3" %}

第 4、5 节解释了这种决策的训练来源。团队先分别训练文本到语音、语音到译文两项能力，接通两端后再训练整句语音翻译。最后约 1.6 万小时的流式数据把“听到哪里才能说出这一段”标到时间轴上。相邻短语一起合成后再分配给各次提交，让模型见到跨边界延续的语调。

推理时，读入语音、产出短语、生成语音单元和播放波形各有自己的节奏。即使 Thinker 决定等待，只要队列里还有上一段声音，听众就不会听见停顿。长会话还得限制历史状态的大小。4B 用 [RelayCache](/blogs/long-context/relaycache/) 在另一份缓存里重建近期上下文，切换条件需要同时看论文和实现。

<div id="comparison" class="reading-point"></div>

## 把一段译音放回时间轴

先看同一个翻译方向。表中前三项是句级中位数，单位为秒。首音从原声开始计时，LAAL-BOW 按译文各词开始播放的时刻估算长度校正后的滞后，收尾偏移从原声结束计时。最后两行分别来自表 6 和表 3。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="FLEURS 中译英 · 末列为 4B 减 0.6B，时间指标按秒计">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.26159v1#page=13">FLEURS 中译英 · 末列为 4B 减 0.6B，时间指标按秒计 ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">0.6B</th><th scope="col">4B</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">首音延迟 ↓</th><td>3.196</td><td>4.516</td><td>+1.320</td></tr>
      <tr><th scope="row">LAAL-BOW ↓</th><td>4.143</td><td>4.406</td><td>+0.263</td></tr>
      <tr><th scope="row">收尾偏移 ↓</th><td>4.466</td><td>3.269</td><td>−1.197</td></tr>
      <tr><th scope="row">GAP，秒 / 百个非空白字符 ↓</th><td>1.8067</td><td>0.6876</td><td>−1.1191</td></tr>
      <tr><th scope="row">ASR-BLEU ↑</th><td>14.35</td><td>17.85</td><td>+3.50</td></tr>
    </tbody>
  </table>
</div>

按播放过程中的词首滞后比较，0.6B 仍然占优。换成最后一帧的时间，排序才反过来。小模型中途有更多超出正常断句需要的静音。要解释收尾差异，还得知道两套译文的长度、语速和最后一次提交发生在何时。表里的数据不足以把 1.197 秒全归给停顿。

表 4、表 6 的五个共有中英子集上，0.6B 都先开口，4B 的 [GAP 都更低](/blogs/evaluation/fluent-s2st-bench/)。但收尾顺序会变。换到 RealSI 英译中，0.6B 和 4B 的收尾偏移分别为 3.407 和 3.895 秒，先开口的模型也先收尾。

## 同一套权重，提前三秒要付出什么

上面的两款模型还改变了输入步长。主实验里 0.6B 每 640 毫秒做一次决定，4B 每 1,920 毫秒才做一次。第 9.2 节图 7 固定了 4B 权重和 1,920 毫秒步长，只改变何时提交，因而更适合回答提前开口的代价。

在原声还没结束时，把 WRITE 和 WAIT 两个候选的概率重新归一化。假设 WRITE 占 24%，按最大概率选动作会等，阈值设为 0.2 就会写。下表对 FLEURS 涉及日语或韩语的八个方向等权平均，首音先在各方向内取中位数。

{% include paper-figure.html id="livoice-simul-fig-7" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7 · 八个方向切换输出阈值后的首音延迟与翻译质量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.26159v1#page=17">图 7 · 八个方向切换输出阈值后的首音延迟与翻译质量 ↗</a></caption>
    <thead><tr><th scope="col">读写策略</th><th scope="col">首音（秒）↓</th><th scope="col">ASR-BLEU ↑</th><th scope="col">ASR-COMET ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">选概率最大的动作</th><td>8.010</td><td>23.51</td><td>0.8494</td></tr>
      <tr><th scope="row">阈值 0.3</th><td>5.880</td><td>23.00</td><td>0.8453</td></tr>
      <tr><th scope="row">阈值 0.2</th><td>4.808</td><td>22.30</td><td>0.8398</td></tr>
    </tbody>
  </table>
</div>

从第一行到第三行，等待缩短约 40%，ASR-BLEU 下降 1.21 分。两种质量指标都先把合成的语音转成文字，再与参考译文比较。前者看词串重合，后者评估语义，都会受到转写错误影响。图 7 没有给出这三档的 GAP，提前开口会怎样改变中途停顿，仍需另测。

我从表 5 取八个首音中位数复算，平均为 4.807875 秒。用表 3 对应八行复算，ASR-BLEU 为 22.3025，ASR-COMET 为 0.839775，分别对应图 7 最后一行。把中英双向加回来，十方向才得到报告摘要中的 23.17 和 0.8356。两个平均值回答的是不同范围的问题。

## 选系统前先对齐计时方法

为了让每套系统面对相同的语言组成，表 3 只对覆盖全部十个翻译方向的三套系统计算宏平均。每个方向权重相同。0.6B 只报告中英双向，不能用两行平均代表另外八个方向。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · FLEURS 十个翻译方向的宏平均，两项越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.26159v1#page=12">表 3 · FLEURS 十个翻译方向的宏平均，两项越高越好 ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">ASR-BLEU</th><th scope="col">ASR-COMET</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen3.8-LiveTranslate</th><td>25.51</td><td>0.8568</td></tr>
      <tr><th scope="row">LIVoice-Simul 4B</th><td>23.17</td><td>0.8356</td></tr>
      <tr><th scope="row">GPT-Realtime-Translate</th><td>17.01</td><td>0.7251</td></tr>
    </tbody>
  </table>
</div>

两种指标给出相同排序。4B 相对 GPT-Realtime-Translate 高 6.16 个 BLEU 点，低于 Qwen3.8-LiveTranslate 2.34 个点。将翻译质量和延迟合起来看时，第 7.3 节还有一项差别。外部 API 的计时含网络与服务端等待，本地 0.6B 按块计入声码器耗时，4B 则按语音词元数分摊整句声码器时间。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定起播时刻后重放两套输出，比较听众漏记数字与专名的比例。若差距缩小，停顿位置可能比首音更关键。</p>

如果要给一场双语会议选模型，我会先用同一播放器重放实际音频，记录首音、每次缓冲耗尽和最后一帧，再单列否定词或动词靠后的句子检查误译。对方需要轮流发言时，收尾延迟直接占用下一轮的时间。连续演讲时，更值得逐段听一遍那些在短语中间卡住的地方。本文复算了公开表格，没有运行模型或组织听测。

</div>
