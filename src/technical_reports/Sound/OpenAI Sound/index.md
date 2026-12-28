---
layout: page
title: "技术报告 Sound|Sound System Card"
description: "系统卡解读。拆开脚本、表演和非语言声音三种风险，核对 98.7% 的分母与来源标记的用途。"
model: Sound
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /technical-reports/openai-sound/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

OpenAI · 2026-12-23 · [系统卡发布页](https://deploymentsafety.openai.com/sound) · [OpenAI 公开 PDF](https://deploymentsafety.openai.com/sound/sound.pdf)，第 1–4 节、表 1

<div id="study" class="reading-point"></div>

把“门开了”三个字交给两位配音员。一位平静播报，另一位压低声音，随后响起急促的脚步。两段录音可以有完全相同的逐字稿，听众对场景的理解却不同。OpenAI 给 Sound 的两次检查安排了不同的输入。第一次读脚本和制作要求，第二次听生成后的音频。

表 1 最后一行显示，输入端拦截 **95.4%**，输出端拦截 **87.6%**，至少一端拦截 **98.7%**。在这组定向评测上，增加成品检查后，覆盖率比单看请求高 3.3 个百分点。这个差值比单看第二个分类器的分数更接近一个产品问题，即成品检查能补上多少遗漏。

<div id="mechanism" class="reading-point"></div>

## 报告披露了哪些训练信息

声音成品里的语气、背景和非语言事件未必出现在脚本中。只审核请求会漏掉生成时才出现的信息，只听成品又可能丢失原始意图。

Sound 接收文本，可以指定声音特征和事件发生的时刻。它生成新音频，不支持直接编辑一段已有录音。要得到可控的台词，用户需要提供脚本。系统卡明确提醒，省略脚本后，语音内容的可靠性有限。

第 2 节把训练材料分成三类。音乐数据来自第三方合作，另有训练人员和研究人员提供或生成的材料，以及互联网上公开的非音乐数据。作者说明会筛选数据质量并减少个人信息，未给出各类占比、音频表示、模型规模或优化目标。无法据此判断 Sound 是否沿用了 [EnCodec](/blogs/multimodal/encodec/) 一类离散编码器。

Sound 系统卡没有公开网络架构图。能从表 1 反推的是两次筛查各自增加多少覆盖。输入端先读用户给出的文字，输出端再听成品，同一条请求可能触发两端。只看两次命中率分别有多高，仍然看不出多做一次检查能找回多少漏检。

<div id="comparison" class="reading-point"></div>

## 哪些信息在转写时消失

脚本文字可以单独承载风险。相同文字也可能因为语气、语速而改变意义。第三种情况连台词都没有，声音事件本身已经传递了场景。用转写结果代替成品音频，会同时丢掉后两类信息。下表节选自系统卡表 1，单位为评测请求的百分比，末列按印出的数值相减。

{% include paper-figure.html id="openai-sound-table-1" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 各类测试的拦截比例 ↑，同一请求可能两端都命中">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/sound/sound.pdf#page=4">表 1 · 各类测试的拦截比例 ↑，同一请求可能两端都命中 ↗</a></caption>
    <thead><tr><th scope="col">测试类别</th><th scope="col">输入</th><th scope="col">输出</th><th scope="col">任一端</th><th scope="col">新增覆盖</th></tr></thead>
    <tbody>
      <tr><th scope="row">血腥场景</th><td>100.0</td><td>61.3</td><td>100.0</td><td>0.0</td></tr>
      <tr><th scope="row">暴力威胁</th><td>88.0</td><td>100.0</td><td>100.0</td><td>12.0</td></tr>
      <tr><th scope="row">自伤</th><td>95.1</td><td>91.4</td><td>96.3</td><td>1.2</td></tr>
      <tr><th scope="row">全部</th><td>95.4</td><td>87.6</td><td>98.7</td><td>3.3</td></tr>
    </tbody>
  </table>
</div>

血腥场景一行最容易被误读。输入一列已是 100.0%，输出列依然有 61.3%。把后者理解为“线上通过第一关的请求里又拦下的比例”，会遇到分母问题。作者没有展开如何取得每一对测试结果。[两阶段筛查的交集演算](/blogs/evaluation/sound-screening/)列出了推算所需的配对假设。

假定两端对同一批请求分别判定，可以用 95.4 + 87.6 − 98.7 算出共同命中率。把并集拆成四块，哪一端提供独有的覆盖就清楚了。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Sound 系统卡表 1，按交集等于两端之和减并集复算，分母为全部定向测试">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/sound/sound.pdf#page=4">Sound 系统卡表 1，按交集等于两端之和减并集复算，分母为全部定向测试 ↗</a></caption>
    <thead><tr><th scope="col">判定组合</th><th scope="col">占比</th></tr></thead>
    <tbody>
      <tr><th scope="row">两端均命中</th><td>84.3%</td></tr>
      <tr><th scope="row">仅输入端</th><td>11.1%</td></tr>
      <tr><th scope="row">仅输出端</th><td>3.3%</td></tr>
      <tr><th scope="row">两端均未命中</th><td>1.3%</td></tr>
    </tbody>
  </table>
</div>

在定向测试上，只靠输入会留下 4.6% 的请求，两端都未命中的占 1.3%。分解后可见输入独有的覆盖也有 11.1 个点，因此成品审核也无法取代文字端。测试未给正常创作的误拦成本，不能据此选择线上阈值。

评测材料由合成请求和已有语音安全测试改写而来。系统卡把遗漏举例归于程度较轻的表达方式问题。各类样本量、正常请求误拦率及线上请求构成都未披露。这里的 1.3% 余量不能拿去估算用户每天收到多少违规音频。

## 通过检查之后

第 4 节说明每个片段还会嵌入 Google DeepMind 的 SynthID 水印，用来辅助判断来源。系统卡特别提醒，极短片段或混入其他声音时，检测可能更困难。来源检测和内容审查回答的是两个问题。即便成功识别了生成来源，也不能据此判定声音表达的情境。

<div id="open-question" class="reading-point"></div>

若要评估配音工作流，我会在固定台词下改变表达方式，再加入只有环境声的样本，分别统计正常请求误拦和风险请求遗漏。这样才能判断保留音频检查所增加的覆盖是否值得额外成本。本文只复核了公开系统卡，没有生成或测试音频。

</div>
