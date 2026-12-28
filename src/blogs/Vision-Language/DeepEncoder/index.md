---
layout: post
title: "技术报告 Vision-Language|DeepSeek-OCR: Contexts Optical Compression"
archive_title: "DeepEncoder｜4,096 个图块怎样变成 256 个位置"
description: "从两层卷积算到整页与局部切片的预算，再用同一张图表区分三类训练目标和两个训练阶段。"
topic: Vision-Language
lang: zh-CN
date: 2026-12-20 00:00:00 +0800
permalink: /blogs/vision-language/deepencoder/
---

Haoran Wei、Yaofeng Sun、Yukun Li · [DeepSeek-AI，arXiv 2510.18234v1，第 3 节](https://arxiv.org/pdf/2510.18234) · [整篇报告解读](/technical-reports/deepseek-ocr/)

## Summary

给一张宽高比为 1∶2 的竖版报告留 256 个视觉位置，按论文公式估算，只有 128 个位置覆盖正文。即使两边填充的像素什么字也没有，模型仍然输出 256 个位置。看 DeepEncoder 的速度与识别率，得分别数清输入图块、压缩后的网格，以及其中有内容的区域。

## 领域问题

读一张带图例的折线图，需要看清小字号年份，也要把远处的图例和曲线配起来。前一件事要求在较高分辨率下保留笔画，后一件事要求交换跨区域信息。若让每个图块从一开始就和全部图块交互，边长翻倍，图块数会变成四倍，稠密注意力的配对数变成十六倍。

<div id="study" class="reading-point"></div>

## 研究动机

第 3.2 节把这两件事安排在压缩前后。先在高分辨率网格上以窗口注意力为主抽取局部特征，再对较短的序列做全局注意力。前半段取自 [SAM 的图像编码器](/blogs/computer-vision/segment-anything/)，原版 SAM 根据点击返回掩码的解码器不参与转写。后半段采用 CLIP-large，去掉从像素切块的第一层，直接接收已经处理过的特征。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 逐层算一次尺寸

{% include paper-figure.html id="deepseek-ocr-fig-3" %}

图 3 中间的压缩器由两层卷积组成。每层卷积核边长 3，步幅 2，两边各补 1。对偶数边长，输出恰好减半。下面按 1024 × 1024 的输入推算，数字表示空间位置。

| 步骤 | 网格 | 位置数 |
| --- | ---: | ---: |
| 每块 16 × 16 像素 | 64 × 64 | 4,096 |
| 第一次卷积 | 32 × 32 | 1,024 |
| 第二次卷积 | 16 × 16 | 256 |
| CLIP 全局交互 | 16 × 16 | 256 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

每条边缩到四分之一，面积缩到十六分之一。若只比较同一注意力头内理论上的稠密配对数，4,096² ÷ 256² = 256。卷积、投影、前半段的图像编码和后续逐词生成仍要花时间，不能据此宣称整机快 256 倍。

### 把一张竖版页分别送入三种模式

{% include paper-figure.html id="deepseek-ocr-fig-4" %}

假设源图为 1,000 × 2,000。Small 直接拉到 640 × 640，保留 100 个位置，圆形图标也跟着变扁。Base 等比缩放后补成 1024 × 1024，内容占一半宽度。按第 6 页式 (1)，用总位置数乘短边与长边之比，再向上取整，得到 128。这个数是面积估计，边界处的卷积还会混入相邻像素。

若改用 Gundam，假设切成上下两张 640 × 640 的局部图，再加一张 Base 全局图，总数为 2 × 100 + 256 = 456。切片放大了小字，全局图仍保留上下关系。论文允许按页面形状调整切片数，复算时要记录实际切了几张。

### 训练时让模型学会何时抄字、何时还原结构

第 3.4 节对文档用两种提示区分粗标和精标。粗标直接取 PDF 的文字。精标把区域类型与坐标放在对应段落之前，坐标量化到 1,000 档。遇到同一张图，提取标题字符串、指出标题在页面上的位置、把曲线还原成 HTML 表格，目标序列的格式和信息量都不同。第三种能力还用专门渲染的图表数据训练。不要假定每张真实页面都具备这三套标签。

第 3.5 节先接一个小语言模型，以预测下一个词元来训练编码器。用 OCR 1.0、OCR 2.0 和一亿条通用图文数据训练两轮，序列长度为 4,096。接入最终的 MoE 解码器时，冻结 SAM 和两层卷积，继续训练 CLIP 部分与语言模型。此时序列长度为 8,192，数据混合比例为 OCR 70%、通用视觉 20%、纯文本 10%。更大的 Gundam-M 单独续训，以免超大输入拖慢其他批次。

<div id="comparison" class="reading-point"></div>

## 实验分析

把 OmniDocBench 的比较固定在中文文档，逐列看分辨率升高后，文字、公式和表格是否一起变好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="DeepSeek-OCR 表 3，中文子集编辑距离 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2510.18234v1#page=11">DeepSeek-OCR 表 3，中文子集编辑距离 ↓ ↗</a></caption>
    <thead><tr><th scope="col">模式</th><th scope="col">文字</th><th scope="col">公式</th><th scope="col">表格</th></tr></thead>
    <tbody>
      <tr><th scope="row">Base</th><td>0.205</td><td>0.474</td><td>0.100</td></tr>
      <tr><th scope="row">Large</th><td>0.143</td><td>0.461</td><td>0.104</td></tr>
    </tbody>
  </table>
</div>

OmniDocBench 中文子集上，Large 的文字编辑距离较 Base 降低 0.062，表格却增加 0.004。提高整页分辨率对字形更有帮助，现有差值尚难支持表格结构同步改善。两个模式都使用压缩器，因而这也测不到移除压缩的代价。 与此类似，[Pix2Struct 的预训练对照](/blogs/vision-language/pix2struct/)专门比较了只读文字和恢复网页结构。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定输入像素和输出位置数，用平均池化替换卷积，在细线表格和无框表格上分别统计合并单元格错误。</p>

我会用一张已知数据表生成两组图。第一组只缩小刻度字体，第二组只把图例从图内移到页脚。固定分辨率和切片数，分别记录刻度转写精度、系列归属正确率以及二者同时正确的比例。若只有第二组退化，优先检查图例与曲线是否被切开。本文只做了尺寸推算，未运行这组实验。
