---
layout: page
title: "Qwen3.5-Omni｜语音输入如何借用文本推理能力？"
permalink: /technical-reports/qwen3-5-omni/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2604.15804v2](https://arxiv.org/pdf/2604.15804v2)

<div id="study" class="reading-point"></div>

把一句问题录成语音，再把逐字稿交给同一个模型，两次回答可能判若两人。若文字条件已经能答对，重学整套知识未必是最直接的办法。报告把同一问题在两种条件下的表现差距变成了训练信号。

<div id="mechanism" class="reading-point"></div>

## Thinker 的三段后训练

{% include paper-figure.html id="qwen3-5-omni-fig-2" %}

**进入 Thinker 之前。** 音频前端把连续波形变成声学特征，再由编码器生成可送入多模态主干的表示。若前端已抹掉声调、停顿等信息，后续仅靠文字教师难以补回。

{% include paper-figure.html id="qwen3-5-omni-fig-3" %}

第一阶段从不同专门模型蒸馏能力。第二阶段使用配对语音和文字，在文字条件下生成质量较好的回答，用它监督相应语音输入。报告称这一阶段为在线蒸馏。这里最重要的变量是**输入条件**。Qwen3 主报告的学生蒸馏强调在学生前缀上对齐教师分布，两份报告披露的操作细节不同。

第三阶段沿多轮轨迹施加交互奖励，处理无意切换语言、角色前后不一致和长对话中遗忘指令。单轮识别错误率不能发现这些问题，评测应记录首次偏离约束发生在哪一轮。

## Talker 为什么要限制发声进度

文本 token 与语音编码的长度比例因语言、语速而变化。固定每几个文字 token 配几个语音 token，可能迫使语音提前说出尚未充分确定的内容。ARIA 用样本整体语音与文本 token 比例约束任意前缀的累计比例。它允许局部停顿和追赶，同时限制语音跑得过快。报告还为 Talker 引入独立提示，用于表达目标语音特征。

<div id="comparison" class="reading-point"></div>

## 识别误差与回答质量是否同步变化

语音条件下答错，可能是前端听漏了词，也可能是听对了却没有按要求回答。表 5 把识别和对话分开。FLEURS 考多语种识别，LibriSpeech 将英语朗读分成 clean 与 other，两者都用词错误率衡量。VoiceBench 和 WildSpeech-Bench 检查说出请求后得到的回答，按各题集原分报告。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 识别为 WER（%）↓，对话分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2604.15804v2#page=11">表 5 · 识别为 WER（%）↓，对话分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">Gemini-3.1 Pro</th><th scope="col">Omni-Flash</th><th scope="col">Omni-Plus</th></tr></thead>
    <tbody>
      <tr><th scope="row">FLEURS 60 语种 ↓</th><td>7.32</td><td>10.75</td><td>6.55</td></tr>
      <tr><th scope="row">LibriSpeech clean ↓</th><td>3.36</td><td>1.30</td><td>1.11</td></tr>
      <tr><th scope="row">LibriSpeech other ↓</th><td>4.41</td><td>2.43</td><td>2.23</td></tr>
      <tr><th scope="row">VoiceBench ↑</th><td>88.9</td><td>87.8</td><td>93.1</td></tr>
      <tr><th scope="row">WildSpeech-Bench ↑</th><td>76.3</td><td>72.2</td><td>75.4</td></tr>
    </tbody>
  </table>
</div>

Flash 到 Plus，FLEURS 错误率降低 4.20 个百分点，VoiceBench 提高 5.3 分。换成 Gemini 作对照，Plus 在三个识别切分上都更低，WildSpeech-Bench 却落后 0.9 分。题集和打分方式都变了，无法用这些行估计一次转写错误导致答错的概率。

## 加入画面后，哪一步仍会出错

表 7 中 DailyOmni 和 WorldSense 对日常视听场景提问，AV-SpeakerBench 强调说话人线索。OmniGAIA 还要求调用工具完成任务。前几行的答题分数和最后一行的任务判定分别反映不同环节。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · 视听输入，各任务分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2604.15804v2#page=13">表 7 · 视听输入，各任务分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">Gemini-3.1 Pro</th><th scope="col">Omni-Flash</th><th scope="col">Omni-Plus</th></tr></thead>
    <tbody>
      <tr><th scope="row">DailyOmni</th><td>82.7</td><td>81.8</td><td>84.6</td></tr>
      <tr><th scope="row">WorldSense</th><td>65.5</td><td>57.9</td><td>62.8</td></tr>
      <tr><th scope="row">AV-SpeakerBench</th><td>75.1</td><td>65.2</td><td>71.3</td></tr>
      <tr><th scope="row">OmniGAIA</th><td>68.9</td><td>33.9</td><td>57.2</td></tr>
    </tbody>
  </table>
</div>

Plus 在 DailyOmni 上高于 Gemini 1.9 分，在 OmniGAIA 上却低 11.7 分。后者脚注还指定不用思考提示和答案标签，由 DeepSeek-V3.2-Thinking 判分。若直接把差距归到声音编码器，就把工具选择、执行失败和评审误差混在了一起。

## 不同输入的等待时间如何变化

表 2 给出了 Flash 和 Plus 各自的首包时间。报告说明二者部署资源和并行方式不同。下面固定 Flash，分别增加两类输入的并发数，检验语音和视频的等待是否同步放大。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · Qwen3.5-Omni-Flash 理论耗时，单位为毫秒 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2604.15804v2#page=6">表 2 · Qwen3.5-Omni-Flash 理论耗时，单位为毫秒 ↓ ↗</a></caption>
    <thead><tr><th scope="col">输入与环节</th><th scope="col">单并发</th><th scope="col">四并发</th><th scope="col">八并发</th></tr></thead>
    <tbody>
      <tr><th scope="row">音频首包</th><td>235</td><td>298</td><td>352</td></tr>
      <tr><th scope="row">视频首包</th><td>426</td><td>891</td><td>1,625</td></tr>
      <tr><th scope="row">视频 Thinker 首词</th><td>255</td><td>446</td><td>765</td></tr>
      <tr><th scope="row">视频 Talker 首块</th><td>61</td><td>108</td><td>116</td></tr>
    </tbody>
  </table>
</div>

从单并发到八并发，音频首包为原来的 1.50 倍，视频为 3.81 倍。后者增加 1,199 毫秒，同期 Thinker 首词等待增加 510 毫秒。两项增量的比值约为 43%。ARIA 交错推进文字和语音，报告明确指出各行不能直接相加。这个比值并不代表去掉该处等待就能缩短 43% 的增量。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定帧数和语速，将语音、视频请求混排到同一批。短语音请求是否被最长视频拖慢？</p>

## 同一个问题怎样拆开听错和答错

针对跨模态蒸馏，可用逐字稿、无噪语音和带背景声的同一问题做配对。再加入必须利用语调才能回答的题，检查对齐文字答案会不会压低对非文字线索的敏感度。这是待验证的副作用。

## 相关论文笔记

[Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [EnCodec]({{ '/blogs/multimodal/encodec/' | relative_url }})

同系列阅读 · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
