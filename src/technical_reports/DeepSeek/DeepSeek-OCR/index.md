---
layout: page
title: "技术报告 DeepSeek|DeepSeek-OCR: Contexts Optical Compression"
description: "补录 2025 年报告。按页数复算 Fox 的「十倍压缩」，再看报纸和中英文文档需要多少视觉词元。"
model: DeepSeek
lang: zh-CN
date: 2026-12-20 00:00:00 +0800
permalink: /technical-reports/deepseek-ocr/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Haoran Wei、Yaofeng Sun、Yukun Li · DeepSeek-AI · [arXiv 2510.18234v1](https://arxiv.org/abs/2510.18234) · [报告原文](https://arxiv.org/pdf/2510.18234) · 2025-10-21 提交，2026-12-20 补录

<div id="study" class="reading-point"></div>

一张英文文档图，标准答案有大约 970 个文本词元。把它缩成 640 × 640，DeepSeek-OCR 用 100 个视觉词元表示，再把文字读出来。报告表 2 里，与这个例子对应的 14 页文档，平均压缩比 9.7 倍，转写精度 96.8%。

现在把标准答案换成约 1,260 个词元，给模型的视觉位置仍是 100 个。压缩比变得更好看，精度却降到 87.1%。**同样大小的图像能装下多少字，取决于你能容忍哪些字读错。**

<div id="mechanism" class="reading-point"></div>

## 模型把哪些计算留在高分辨率上

{% include paper-figure.html id="deepseek-ocr-fig-3" %}

在 1024 × 1024 的输入上，16 × 16 的图块一共有 4,096 个。SAM-base 的图像编码部分先用以窗口注意力为主的网络抽取局部特征。接着两层卷积把网格从 64 × 64 降到 16 × 16，CLIP-large 才在余下的 256 个位置上做全局交互。这里的 **16 倍** 衡量图块数到特征位置数的变化。开头的 9.7 倍还使用了转写文本长度，两个数字的分子不同。

最后由 [DeepSeekMoE](/blogs/base-model/deepseek-moe/) 解码。3B 解码器每次从 64 个路由专家里选 6 个，另有 2 个共享专家，约激活 5.7 亿参数。这个数只描述解码器。视觉侧仍要处理完整图像。不同输入形状怎样影响有效位置，见 [DeepEncoder 的分辨率与训练](/blogs/vision-language/deepencoder/)。

<div id="comparison" class="reading-point"></div>

## 「十倍」的分母里有什么

第 4.1 节选了 Fox 的 100 页英文文档。分子是用本模型分词器处理标准答案后得到的长度，分母是 DeepEncoder 交给语言模型的视觉词元数。用来衡量的是视觉表示有多短。处理像素的计算、提示词、生成转写稿的成本都没有进入这个比值。

作者用不带版面标注的自由转写提示，按原文长度分组。下面重排了表 2，Tiny 和 Small 分别使用 64 和 100 个视觉位置，每格依次为压缩倍数和论文所报的 Precision。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · Fox 英文页，单元格为压缩倍数 / 转写精度。末列为 Small 减 Tiny 的百分点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2510.18234v1#page=10">表 2 · Fox 英文页，单元格为压缩倍数 / 转写精度。末列为 Small 减 Tiny 的百分点 ↗</a></caption>
    <thead><tr><th scope="col">原文长度</th><th scope="col">页数</th><th scope="col">Tiny，64</th><th scope="col">Small，100</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">600–700</th><td>7</td><td>10.5× / 96.5%</td><td>6.7× / 98.5%</td><td>+2.0</td></tr>
      <tr><th scope="row">700–800</th><td>28</td><td>11.8× / 93.8%</td><td>7.5× / 97.3%</td><td>+3.5</td></tr>
      <tr><th scope="row">800–900</th><td>28</td><td>13.2× / 83.8%</td><td>8.5× / 96.8%</td><td>+13.0</td></tr>
      <tr><th scope="row">900–1,000</th><td>14</td><td>15.1× / 85.9%</td><td>9.7× / 96.8%</td><td>+10.9</td></tr>
      <tr><th scope="row">1,000–1,100</th><td>11</td><td>16.5× / 79.3%</td><td>10.6× / 91.5%</td><td>+12.2</td></tr>
      <tr><th scope="row">1,100–1,200</th><td>8</td><td>17.7× / 76.4%</td><td>11.3× / 89.8%</td><td>+13.4</td></tr>
      <tr><th scope="row">1,200–1,300</th><td>4</td><td>19.7× / 59.1%</td><td>12.6× / 87.1%</td><td>+28.0</td></tr>
    </tbody>
  </table>
</div>

只取平均压缩比不超过十倍的分组，满足条件的是 Small 前四行。用各行页数加权，得到 (7 × 98.5 + 28 × 97.3 + 28 × 96.8 + 14 × 96.8) ÷ 77 ≈ **97.14%**。扩大到全部 100 页，Small 约为 95.53%，Tiny 约为 85.71%。这是按已四舍五入的组均值复算的近似结果，原始逐页得分没有随表给出。

同一长度档内比较，最短档只多 2.0 个百分点，最长档多 28.0 个点。末档仅有四页，不能据此承诺所有密集文档都能获益 28 点。两个模式的输入分辨率也变了，还需控制字体大小。

表中没有「整页完全正确」这一列。即使某一页只错一位数，整张表的合计也可能算错。用这组结果规划档案检索时，我会把可供搜索的转写稿和需要逐位核对的原件分开保存。

## 同样是文档，预算该往哪里加

{% include paper-figure.html id="deepseek-ocr-fig-4" %}

OmniDocBench 考察排版复杂的真实文档。表 3 报告每页平均视觉词元数与分语言的整体编辑距离，表 4 按文档类别细分。下面并列两张表中相同模式的结果，各列编辑距离越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · OmniDocBench 平均视觉词元数与编辑距离 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2510.18234v1#page=11">表 3 · OmniDocBench 平均视觉词元数与编辑距离 ↓ ↗</a></caption>
    <thead><tr><th scope="col">模式</th><th scope="col">平均视觉词元</th><th scope="col">英文</th><th scope="col">中文</th><th scope="col">报纸</th></tr></thead>
    <tbody>
      <tr><th scope="row">Small</th><td>100</td><td>0.221</td><td>0.284</td><td>0.744</td></tr>
      <tr><th scope="row">Base</th><td>256</td><td>0.137</td><td>0.240</td><td>0.645</td></tr>
      <tr><th scope="row">Large</th><td>400</td><td>0.138</td><td>0.208</td><td>0.353</td></tr>
      <tr><th scope="row">Gundam</th><td>795</td><td>0.127</td><td>0.181</td><td>0.122</td></tr>
    </tbody>
  </table>
</div>

从 Base 到 Large，英文列几乎不动，报纸列却下降了 0.292。到了 Gundam，模型除了整页缩略图还看到若干局部切片。密集小字能在局部视图里保留更多像素。这里改变的还有取图方式，无法单凭表格算出每增加一个词元的独立收益。

## 图表要再读一遍

报告图 5 的精标把区域类别、坐标和段落内容交错排列。图 6 对图表给出的目标则是 HTML 表格。作者渲染了约一千万张图表用于训练。读一份含折线图的研究报告时，第 4.3.1 节的深度解析先在整页找到图表区域，再对该区域发起第二次调用。第一步漏掉图例，下一步即使把所有数字抄对，也可能把它们分给错误的系列。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把同一页的行距压缩到不同密度，分别标注金额、编号和普通词，记录字符错误率及完全正确的字段比例。</p>

这条流程适合分开评估。先给定人工框，检查行列和数值。再换成模型框，看多丢了哪些系列。若还需回答「哪一年的增长最快」，要把问答结果另记一项。可以对照[直接把问题画在图上的 Pix2Struct](/blogs/vision-language/pix2struct/)。

还有两种失败在本报告的总体均值里看不见。[独立扰动实验](/blogs/evaluation/deepseek-ocr-priors/)让看似拼错的单词成为正确答案，检验模型会不会自行改字。[第二代报告](/technical-reports/deepseek-ocr-2/)则把错字与跨栏串行分开计分。本文复算了公开表格，没有重跑模型。

</div>
