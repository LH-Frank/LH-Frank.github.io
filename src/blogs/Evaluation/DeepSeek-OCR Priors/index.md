---
layout: post
title: "技术报告 Evaluation|Visual Merit or Linguistic Crutch? A Close Look at DeepSeek-OCR"
archive_title: "DeepSeek-OCR 的语言先验｜故意拼错的词，模型会照抄吗？"
description: "用 112 页英文文档分开考察重排版、语义替换和随机字串，核对两张打乱字母实验表之间的矛盾。"
topic: Evaluation
lang: zh-CN
date: 2026-12-20 00:00:00 +0800
permalink: /blogs/evaluation/deepseek-ocr-priors/
---

Yunhao Liang、Ruixuan Ying 等 · [arXiv 2601.03714v2](https://arxiv.org/abs/2601.03714) · [2026-01-08 修订稿](https://arxiv.org/pdf/2601.03714) · 独立评测，研究对象为[初代 DeepSeek-OCR](/technical-reports/deepseek-ocr/)

## Summary

把 `ayreadl` 印在纸上，模型输出 `already`。用作拼写检查，这个改动很合理。用作档案转写，它改错了原文。论文表 5 的这个例子，说明了为什么我更想看一组故意拼错的词，而不只看普通英文页的识别成绩。

## 领域问题

看清每个字母和猜中常见词，在普通语料上经常得到相同答案。到了型号、编号、人名或罕见地名，最自然的拼法可能恰好错了。要判断模型有多依赖上下文，得让像素证据和语言习惯出现冲突，还得留意排版变化会不会让任务本身变难。

<div id="study" class="reading-point"></div>

## 研究动机

这项研究从 Fox 取了 112 页英文文档，标准答案长度在 600 到 2,500 个文本词元之间。原报告只取了其中一个较窄的长度范围。即便模型完全相同，两篇论文的总体均值也不能直接相减。

更有用的是在同一篇论文内选对基线。作者把标准答案重新渲染成图，再用同一流程渲染扰动后的文本。表 1 的 Tiny 模式在原图上得到 83.88%，重排版后是 88.00%。如果拿原图与重绘的扰动图作比较，光换一次版面就会掩盖部分下降。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="deepseek-ocr-fig-3" caption="这是被研究的 DeepSeek-OCR 原架构。要区分前端没看清与解码器自行纠错，下面改变页面上的词，而不动模型权重。" %}

第一组把关键词换成合乎英文拼写习惯、放在句中却不合语义的词。第二组抽取一部分单词，交换每个入选词里的两个字母，记为 Swap。另一种处理叫 Shuffle，打乱入选词的全部字母。最后，作者用长度为 2 到 10 的随机大小写字母组合生成文档，尽量消除可预测的词形和句法。

这几组干预强度不同。换两个字母仍保留了原词长度，随机字符串连大小写和分词分布都能改变。一个模型在最后一组失分，既可能是因为依赖熟悉词形，也可能因为这些字符串在训练时很少出现、解码需要更多词元。不能把所有差值都算成「靠猜的比例」。

<div id="comparison" class="reading-point"></div>

## 实验分析

表中整理的是修订稿表 1–4 的平均 Precision，单位为百分比。Tiny、Small、Base 分别对应 64、100、256 个视觉位置。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="修订稿表 1–4 · Fox 转写精度（%），括号为相对自然文本损失的百分点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.03714v2#page=3">修订稿表 1–4 · Fox 转写精度（%），括号为相对自然文本损失的百分点 ↗</a></caption>
    <thead><tr><th scope="col">输入条件</th><th scope="col">Tiny</th><th scope="col">Small</th><th scope="col">Base</th></tr></thead>
    <tbody>
      <tr><th scope="row">重绘的自然文本</th><td>88.00</td><td>95.23</td><td>97.93</td></tr>
      <tr><th scope="row">句中替换关键词</th><td>76.75</td><td>91.56</td><td>97.31</td></tr>
      <tr><th scope="row">5% 的词交换两字母</th><td>83.69（4.31）</td><td>91.51（3.72）</td><td>95.45（2.48）</td></tr>
      <tr><th scope="row">10% 的词交换两字母</th><td>78.11（9.89）</td><td>88.07（7.16）</td><td>93.75（4.18）</td></tr>
      <tr><th scope="row">随机字母串</th><td>19.84</td><td>42.12</td><td>61.70</td></tr>
    </tbody>
  </table>
</div>

对 Tiny，句中替换使精度降低 11.25 个百分点。对 Base，相同处理只降低 0.62 个百分点。换成随机串后，Base 仍然下降 36.23 个百分点。增加视觉位置能减轻部分退化，不能保证逐字照抄。分辨率和缩放方式随模式一起变化，这组实验也没有把两者的贡献分开。

从 5% 交换到 10%，Tiny 精度再降 5.58 个点，Base 再降 1.70 个点。由于改动词数也翻倍，整页降幅无法回答单个被改动的词是否更容易被纠正。

**为什么表里只放 Swap？** 第 4 页表 2、表 3 的 Shuffle 部分，5% 与 10% 两种处理在 13 个长度区间、三种模式下的数值逐格相同，Tiny 的平均值却分别写成 81.83% 和 76.70%。我对照了页面和提取出的 39 对分组值。没有逐页结果，无法判断哪一栏需要修正，因此没有用它估算扰动强度的影响。

### 随机字母串能区分系统的哪种错误

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6、7 · Fox 同一批页面的转写 Precision（%）↑，最后一列为复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.03714v2#page=6">表 6、7 · Fox 同一批页面的转写 Precision（%）↑，最后一列为复算 ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">自然文本</th><th scope="col">随机串</th><th scope="col">损失（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">DeepSeek-OCR Small</th><td>95.23</td><td>42.12</td><td>53.11</td></tr>
      <tr><th scope="row">MonkeyOCR 3B</th><td>97.37</td><td>79.97</td><td>17.40</td></tr>
      <tr><th scope="row">PaddleOCR-v5</th><td>94.44</td><td>89.53</td><td>4.91</td></tr>
      <tr><th scope="row">MinerU</th><td>8.94</td><td>3.67</td><td>5.27</td></tr>
    </tbody>
  </table>
</div>

如果只按降幅排序，MinerU 与 PaddleOCR-v5 只差 0.36 个百分点。两者在自然文本上却差了 85.50 个点。作者指出 MinerU 把页面误检成了单个大框。自然文本上的基线过低，继续下降的空间很少。要研究识别器的语言偏好，可以给两套流水线同一批正确的文本区域，另报整页检测的召回率。

### 如果直接交给模型正确原文，问答会恢复吗

作者为文档页设计了事实题。图 2 上半部要求模型读图作答，下半部把正确文本放进上下文，绕过视觉编码。这样能检查转写之外的瓶颈。

{% include paper-figure.html id="deepseek-ocr-priors-fig-2" %}

即便拿到正确文本，DeepSeek-OCR 的 27.7% 仍远低于 Qwen2.5-3B 的 94.0%。因此，只增加图像分辨率很难解释或消除全部差距。两者接受的问答训练也不同。若要区分解码器缺乏问答经验与压缩丢失证据，应让同一个解码器分别读取图像、自己的转写和正确文本。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　同时统计改动词恢复成原词、抄成第三个词和相邻未改词出错三类事件。只有第一类直接支持模型主动纠错的解释。</p>

如果要验收实际的图表问答，我会保留各系列曲线和数值，成对地把图例名称换成等宽、等长的生造标识，再同步修改问题。先比图例能否逐字复述，再比问题中的标识能否指回正确曲线。本文核查了原表，没有执行这项扩展实验，初代的结果也不能外推到[二代](/technical-reports/deepseek-ocr-2/)。
