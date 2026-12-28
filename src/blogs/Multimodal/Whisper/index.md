---
layout: post
title: "技术报告 Multimodal|Robust Speech Recognition via Large-Scale Weak Supervision"
description: "对读 ICML 附录表 5 和作者实现，核对未说完的半句话如何处理，以及相同均分背后的数据集差异。"
archive_title: "Whisper｜三十秒的窗口怎样转写一小时录音？"
topic: Multimodal
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/multimodal/whisper/
---

Alec Radford 等 · [ICML 2023，PMLR 202](https://proceedings.mlr.press/v202/radford23a.html) · [会议版 PDF](https://proceedings.mlr.press/v202/radford23a/radford23a.pdf) · [作者仓库](https://github.com/openai/whisper)

## Summary

Whisper 一次处理 30 秒音频。它可以把句子的起止时间写进输出，转写程序再用这些时间决定下一轮从哪里开始听。一个边界预测错了，后面一整段都可能重读或漏读。这篇论文按社区影响力选入，2026 年 12 月 24 日查看时，作者仓库显示约 11.54 万颗星。

## 领域问题

假设从第 0 秒开始转写，第二句到 27.4 秒说完，下一句立即开始并持续到 32 秒。如果程序永远从第 30 秒开始下一块，上一块没说完的句子可能被切成两半。如果每次固定多读五秒，还要判断两段相同的文字究竟是重叠窗口造成的，还是说话人真的重复了两次。

<div id="study" class="reading-point"></div>

## 研究动机

Whisper 从约 68 万小时配对音频和文本中学习。网页字幕的格式、语言和对齐质量参差不齐。作者过滤疑似机器转写等低质量材料，将语言识别、转写、翻译和是否给出时间戳放到同一套解码序列里。训练时，解码器除了学习发音对应的文字，还要学会“这段话是否完整落在当前窗口里”。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="whisper-fig-1" %}

声学编码器处理对数梅尔频谱，解码器先接收语言、任务及时间戳选项。在带时间的任务里，字幕文本前后各有一个时间词元，位置相对当前窗口，按 20 毫秒量化。若最后一句只出现了开头，训练目标可以只写它的开始时间，留下下一轮接续的信号。

在上面的例子里，27.4 秒对应第 1,370 个时间步。理想情况下程序保留已经结束的句子，从 27.4 秒附近重新读剩下的话。第二个窗口里的 4.6 秒加上窗口起点正好是原录音的 32 秒。这个例子假定两句首尾相接。

再看[作者实现的窗口移动逻辑](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/whisper/transcribe.py#L339-L399)。它先找相邻的两个时间词元作为片段分界。若末尾还有未完片段，程序回到最后一个完整片段的结束位置。若结尾的单个时间词元表示后面没有语音，则移过整块。两句之间若有停顿，上一句的结束时间和下一句的开始时间可能不同。论文对训练标签的描述不能代替代码里的分支条件。

附录 A.1 还记录了几条为长录音设置的规则。初始使用宽度 5 的束搜索。生成文本平均对数概率低于 −1，或 gzip 压缩比超过 2.4 时，提高采样温度重试。过于重复的文本容易被压缩，因而高压缩比可以暴露循环。无语音判断结合概率阈值和生成置信度，首时间戳限制在开头一秒内，以减少跳过开场词的情况。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 固定模型，解码规则帮到了哪些录音

会议版表 5 在七套长录音上逐步加规则。下表保留其中两套和原表的七集平均词错率，单位为百分比，越低越好。每行累积之前的设置。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 七套长录音的 WER（%）↓，逐行累加解码规则">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.mlr.press/v202/radford23a/radford23a.pdf#page=14">表 5 · 七套长录音的 WER（%）↓，逐行累加解码规则 ↗</a></caption>
    <thead><tr><th scope="col">解码设置</th><th scope="col">Meanwhile</th><th scope="col">CORAAL</th><th scope="col">均值</th></tr></thead>
    <tbody>
      <tr><th scope="row">贪心</th><td>5.16</td><td>22.0</td><td>11.0</td></tr>
      <tr><th scope="row">束搜索</th><td>5.71</td><td>20.0</td><td>10.6</td></tr>
      <tr><th scope="row">加回退</th><td>5.71</td><td>20.0</td><td>10.6</td></tr>
      <tr><th scope="row">加语音检测</th><td>4.61</td><td>19.4</td><td>10.2</td></tr>
      <tr><th scope="row">加前文</th><td>6.16</td><td>18.1</td><td>10.0</td></tr>
      <tr><th scope="row">限起点</th><td>5.26</td><td>19.1</td><td>10.0</td></tr>
    </tbody>
  </table>
</div>

从语音检测那一行开始看。加入前文后，访谈集 CORAAL 降了 1.30 个百分点，节目片段 Meanwhile 却升了 1.55 个点，七集均值改善 0.20 个点。再限制首时间戳，Meanwhile 回落 0.90 个点，CORAAL 反弹 1.00 个点，平均值仍显示 10.0%。这条比较只检验**已有前文时**的起点约束，单独使用约束会怎样，表里还缺一行。

束搜索与温度回退两行的七项印刷值完全相同。表中没有列出实际重试次数，无法据此判断回退是否从未触发。

### 换一套转写系统，误差还集中在同一处吗

表 14 保留了每套系统在各类长录音中的成绩。WER 把替换、漏词和多写的词数相加，除以参考转录的词数。下面用 TED 演讲、节目片段和访谈做对照。前两行比较同系列模型，最后一行换用另一套声学与解码方案。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 14 · 长录音英文转写 WER（%）↓">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.mlr.press/v202/radford23a/radford23a.pdf#page=25">表 14 · 长录音英文转写 WER（%）↓ ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">TED-LIUM3</th><th scope="col">Meanwhile</th><th scope="col">CORAAL</th></tr></thead>
    <tbody>
      <tr><th scope="row">Whisper large</th><td>3.8</td><td>5.3</td><td>20.4</td></tr>
      <tr><th scope="row">Whisper large-v2</th><td>3.5</td><td>5.1</td><td>19.6</td></tr>
      <tr><th scope="row">Conformer CTC large</th><td>4.0</td><td>9.8</td><td>25.1</td></tr>
    </tbody>
  </table>
</div>

三套系统在 CORAAL 上的词错率都最高。large-v2 相对 Conformer 在演讲上只少 0.5 个百分点，在访谈上少了 5.5 个点。这个差距值得追查，但表 14 同时更换了训练数据、声学模型和解码方式。若要分辨前文提示的作用，应回到表 5 的相邻行。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　为同一批跨窗句子分别提供空前文、真实转录和模型前文，并独立开关起点限制。把边界删词与跨段重复分开计数。</p>

如果关心一小时会议里有没有整句话消失，除了 WER，还可以把错误按其距窗口边界的时间分桶，单独检查偏移量异常或连续重试的区间。若问题集中在多人同时发言，还需要看[重叠事件召回](/blogs/evaluation/overlap-recall/)。本文核对了论文与固定版本的源码，未运行长音频推理。另见[早期位置感知注意力](/blogs/multimodal/location-aware-attention/)。
