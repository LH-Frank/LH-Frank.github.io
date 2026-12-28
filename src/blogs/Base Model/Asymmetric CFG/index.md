---
layout: post
title: "技术报告 Base Model|Ideogram 4.0 Technical Details: Open model at the forefront of design"
description: "跟着 Ideogram 的反向循环检查末三步权重，并计算不同文本长度下注意力矩阵的规模。"
archive_title: "非对称 CFG｜去掉一支的文字，为什么省不到一半？"
topic: Base Model
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/base-model/asymmetric-cfg/
---

Ideogram AI · [arXiv v1](https://arxiv.org/abs/2612.32393v1) · [报告原文](https://arxiv.org/pdf/2612.32393v1)

## Summary

生成一张 1024 × 1024 的图片，假设提示占 512 个词元。把无条件分支里的文字位置全部删掉，两个分支合计的稠密注意力位置对只少了 **10.49%**。原因很简单，图像本身已占 4096 个位置，两支都要处理它们。

## 领域问题

无分类器引导（CFG）需要比较“看了文字”和“没看文字”时的预测。把文字特征清零但保留槽位，和真正把这段序列拿掉，可能给出不同的运算量。前者仍可能为这些位置分配注意力矩阵，后者直接缩短分支。

<div id="study" class="reading-point"></div>

## 研究动机

[原始 DiT](/blogs/computer-vision/dit/)在 ImageNet 上主要处理类别条件。Ideogram 的结构化描述最长可以占 2048 个词元。若正负两支都按图文总长计算，就连无条件分支也要为文字位置付费。和[跨步复用文本 KV](/blogs/base-model/causal-mmdit/)相比，这次改变的是同一步中两个分支各自的序列长度。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="ideogram-4-fig-2" caption="这里先辨认文本编码器和扩散主干的分界。图中没有展开正负两支，具体哪些位置参与计算还要对照官方采样循环。" %}

[官方管线](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/pipeline_ideogram4.py#L545-L615)先算文本特征，正支把文字槽和图像潜变量放在一起，最后只取图像位置的速度。负支从位置编号和分段标记中切走文本区域，传入同一个图像潜变量，文本条件张量置零且只保留图像长度。两个 Transformer 分别加载权重，不能直接假定它们共用同一份参数。

若正支速度为 p，负支为 n，则更新速度为 `n + g × (p − n)`。假设某一维 p 为 0.4，n 为 0.1，权重 g 取 7，速度为 2.2。降到 3 后，速度为 1.0。假设当前值为 1，时间差为 −0.05，分别走一步会得到 0.89 和 0.95。权重大于 1 时，更新会越过正支预测。

[预设数组](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/sampler_configs.py#L7-L26)把 3 写在最前面，采样循环却从最后一个索引往前取。按数组书写顺序执行会把低权重放错时间。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="按官方 sampler_configs.py 与采样循环复算，表中为步数，非耗时">
  <table>
    <caption class="evidence-note"><a href="https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/sampler_configs.py#L7-L26">按官方 sampler_configs.py 与采样循环复算，表中为步数，非耗时 ↗</a></caption>
    <thead><tr><th scope="col">模式</th><th scope="col">权重 7</th><th scope="col">权重 3</th><th scope="col">低权重占比</th></tr></thead>
    <tbody>
      <tr><th scope="row">48 步</th><td>45</td><td>3</td><td>6.25%</td></tr>
      <tr><th scope="row">20 步</th><td>18</td><td>2</td><td>10.00%</td></tr>
      <tr><th scope="row">12 步</th><td>11</td><td>1</td><td>8.33%</td></tr>
    </tbody>
  </table>
</div>

按官方预设，20 步模式有 10% 的步骤使用低权重，比 48 步模式更高。三种模式的低权重仍大于一，因此都要计算负支。7Bench 的 0.69 是完整系统的框重叠度，无法判断最后几步降权是否保住了布局。

设图像位置数为 N、批内文字占位长度为 T。把两支都保留文字槽的布局作为比较基准，每层每头的位置对数量为 `2(N+T)²`，非对称布局为 `(N+T)² + N²`。下表把 N 固定为 4096，数字由公式直接计算。

| T | 等长两支 | 非对称两支 | 少算比例 |
| ---: | ---: | ---: | ---: |
| 0 | 33,554,432 | 33,554,432 | 0% |
| 512 | 42,467,328 | 38,010,880 | 10.49% |
| 2048 | 75,497,472 | 54,525,952 | 27.78% |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

这只是稠密注意力矩阵的规模。前馈层、编码与解码、权重读取和批内填充都会改变端到端耗时。管线按批内最长提示分配文字槽，单个长提示就能改变整批的 T。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定图像和采样噪声，对照全程高权重、仅末段降权和末段完全跳过负支，分别测每步耗时、框重叠度及文字错误。</p>

如果要实测，可以先固定分辨率和批量，分开记录两支前向与整体采样耗时，再按提示长度分桶。若还要评价末段调度，需在同一采样步数和噪声下比较固定权重与分段权重。本文核算了公式与索引顺序，未测 GPU 加速。[原报告解读](/technical-reports/ideogram-4/)列出各项质量指标的评测条件。
