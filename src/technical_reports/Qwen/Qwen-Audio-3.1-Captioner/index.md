---
layout: page
title: "技术报告 Qwen|Qwen-Audio-3.1-Captioner Technical Report"
description: "沿跨窗掌声核对三条时间线、负时间戳与事件定位，再区分说话人分离和逐人转写。"
model: Qwen
lang: zh-CN
date: 2026-12-16 00:00:00 +0800
permalink: /technical-reports/qwen-audio-3-1-captioner/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Qwen-Audio Team · [arXiv:2612.14740v1](https://arxiv.org/abs/2612.14740v1) · 2026-12-09 · [原文 PDF](https://arxiv.org/pdf/2612.14740)

<div id="study" class="reading-point"></div>

一段两分钟的访谈里，掌声从第 59.52 秒持续到第 61.12 秒。主持人还在说话，嘉宾已经插了一句“谢谢”。如果转写系统每分钟交付一次结果，第一分钟结束时，它还不知道掌声会持续多久。

Qwen-Audio-3.1-Captioner 让第一窗暂时不写这次掌声。在第二窗中，掌声的起点是 **−0.48 秒**，终点是 **1.12 秒**。负号保留了声音开始的时刻。代价也很直接，第一分钟的局部结果还不能当成这一分钟的完整事件清单。

<div id="mechanism" class="reading-point"></div>

## 先决定每种声音写到哪里

{% include paper-figure.html id="qwen-audio-3-1-captioner-fig-3" %}

报告第 3 节把一段录音分为两种尺度。局部结果有三张共享时钟的表，各自可以采用不同的分段边界。下面是按报告格式构造的简化例子，单位为秒。

| 写入的字段 | 录音中的区间 | 内容 |
| --- | --- | --- |
| `speech_segments` | 58.56 到 61.44 | 主持人说完介绍词 |
| `speech_segments` | 60.32 到 60.96 | 嘉宾说“谢谢” |
| `sound_segments` | 59.52 到 61.12 | 掌声由密转疏 |
| `background_segments` | 48.00 到 72.00 | 持续的背景音乐 |

若按说话人轮次切分音效，同一次掌声会因为嘉宾插话被切开。三条轨道分开后，两个语音区间可以交叠，掌声和音乐也能各自保持连续。模型读完整段录音后，再用一轮纯文本提示生成说话人信息 `speech_globals` 和场景、情绪概述 `global`。五个字段最终合成一个 JSON 对象。

## 为什么到第二窗还能写出第一窗的起点

{% include paper-figure.html id="qwen-audio-3-1-captioner-fig-4" %}

图 4 中，16 kHz 音频先变成每秒 100 帧的 128 维 log-Mel 特征。经过 BEST-RQ 预训练的编码器将帧率降到四分之一，适配器再把相邻四帧拼接并投影到语言模型的输入空间。每秒剩 6.25 个音频嵌入，标准 60 秒窗对应 375 个，报告的时间戳粒度为 160 毫秒。

各窗共用一个不断增长的上下文。模型按“音频一、局部描述一、音频二、局部描述二”的顺序读写，早先的音频和描述都还在。只有第一轮给出完整的格式指令，短尾段并入前一窗。解码器将跨窗事件写在结束所在的窗口里，先用局部时间表示，合并时再加回窗口起点。

以掌声为例，第二窗起点是 60 秒。把 −0.48 和 1.12 分别加上 60，得到原来的 59.52 和 61.12。若解析器见到负数就截成零，1.60 秒的掌声只剩 1.12 秒。即使其他部分都正确，这一条的时间交并比也会从 1 降到 **0.70**。接收数据时应先还原全局时间，再检查是否越过录音边界。

## 从只标了语音的录音学什么

有的训练集只标了逐字稿，有的还标注说话人、背景声和语速。若统一要求输出所有字段，缺失的标注很容易被解释成“没有声音”。第 4 节采用了分阶段训练。

1. 继续预训练让模型分别练习转写、定位说话人和描述声音。部分样本改变三条轨道的书写顺序，事件和时间保持不变。
2. 监督微调先在指令中指定这个数据集实际能提供的字段，再训练统一的紧凑输出格式。
3. 强化学习先把各窗拼回整段录音，再用可验证的字段评价八个候选描述。具体的缺失标注和重复音效怎样计分，见[整段描述的 GRPO 奖励](/blogs/alignment/caption-level-grpo/)。

{% include paper-figure.html id="qwen-audio-3-1-captioner-fig-5" %}

<div id="comparison" class="reading-point"></div>

## 什么时候应该看事件定位，什么时候该看逐人转写

SpotSound-Bench 先要求模型完整描述录音，随后才提出要查找的声音。文本裁判根据查询和描述匹配同义表达，时间评分比较预测区间的并集与参考区间的并集。漏掉第二次掌声或把两次掌声之间的沉默也圈进去，都会丢分。

表 1 和附录 A 覆盖 387 段录音上的 400 个正例查询。无匹配、描述无效或缺少裁判结果都计零。表 1 拿其他系统做对照，表 3 用作者自己的监督微调检查点做对照，两项比较都用平均时间交并比。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1、3 · SpotSound-Bench 的 mIoU ↑，区间为配对重采样的 95% 区间">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.14740v1#page=11">表 1、3 · SpotSound-Bench 的 mIoU ↑，区间为配对重采样的 95% 区间 ↗</a></caption>
    <thead><tr><th scope="col">基线</th><th scope="col">基线分</th><th scope="col">最终版</th><th scope="col">差值（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">Doubao Seed 2.1 Lite</th><td>35.16%</td><td>45.76%</td><td>+10.60 [6.94, 14.25]</td></tr>
      <tr><th scope="row">仅监督微调</th><td>43.00%</td><td>45.76%</td><td>+2.76 [0.14, 5.32]</td></tr>
    </tbody>
  </table>
</div>

外部系统的差距包含架构、数据和训练流程的所有变化。[表 3](https://arxiv.org/pdf/2612.14740v1#page=12)中两个检查点使用相同录音、指令和贪心解码，更适合检验 GRPO 阶段带来的增量。后一组区间下界只有 0.14 个百分点。这些正例告诉我们发生过的声音能否找回，查询不存在的声音时会误报多少仍需另测。

若任务是按人整理逐字稿，表 2 更有用。DER 衡量说话人活动时间上的漏检、误报和混淆，cpWER 则把每人说的话拼起来，在最佳说话人配对下算转写错误。两者均越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="逐人转写 · 两项均越低越好，变化为 Captioner 减 MOSS，单位为百分点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.14740v1#page=11">逐人转写 · 两项均越低越好，变化为 Captioner 减 MOSS，单位为百分点 ↗</a></caption>
    <thead><tr><th scope="col">数据与指标</th><th scope="col">MOSS-Transcribe-Diarize 0.9B</th><th scope="col">Captioner</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">AISHELL-4 DER</th><td>5.46%</td><td>5.52%</td><td>+0.06</td></tr>
      <tr><th scope="row">AISHELL-4 cpWER</th><td>15.22%</td><td>15.74%</td><td>+0.52</td></tr>
      <tr><th scope="row">AMI-SDM DER</th><td>16.85%</td><td>13.32%</td><td>−3.53</td></tr>
      <tr><th scope="row">AMI-SDM cpWER</th><td>20.67%</td><td>21.57%</td><td>+0.90</td></tr>
    </tbody>
  </table>
</div>

Captioner 在 AMI-SDM 上少了 3.53 个百分点的说话人时间错误，逐人转写错误却多了 0.90 个百分点。四项错误率取均值再用 100 减，Captioner 以 85.96 对 85.45 领先。只关心发言稿的读者会从两行 cpWER 得到另一种排序。

附录 A 还说明，各系统收到相同片段，异常输出按系统分别剔除。若要据此选择会议转写服务，应在同一批原始录音上保留失败记录，同时核对[另一份 ASR 报告的分段方式](/technical-reports/qwen-audio-3-1-asr/)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把同一段插话分别放到窗口中心和接缝处，统计重复片段、漏字及说话人切换次数。</p>

</div>
