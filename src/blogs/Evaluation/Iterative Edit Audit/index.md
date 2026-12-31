---
layout: post
title: "技术报告 Evaluation|Qwen-Image-3.5: From Generation to the 100th Edit"
description: "下载指南里的两张 PNG，复算变化坐标和四档阈值，再用反例区分“保住背景”和“完成编辑”。"
archive_title: "连续编辑评测｜右上角改色，怎样查出其他位置的漂移？"
topic: Evaluation
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/evaluation/iterative-edit-audit/
---

Qwen Team · [官方发布博客](https://qwen.ai/blog?id=qwen-image-3.5) · [研究动态](https://qwen.ai/research/rss) · [阿里云操作指南](https://www.alibabacloud.com/help/en/model-studio/qwen-image-edit-guide) · [API 参数](https://www.alibabacloud.com/help/en/model-studio/qwen-image-generation-and-editing-api-reference)

## Summary

[Qwen-Image-3.5 的夜间书展海报](/technical-reports/qwen-image-3-5/)给了一个可重做的检查。以第一轮输出为基准，第二轮输出有 98.89055% 的位置逐通道相同。一个永远复制输入的编辑器可以拿到 100%。因此还得单独检查印章是否改对。

## 领域问题

一次局部编辑至少有三个参照物。上轮图能暴露这一步的意外改动，初始图能揭示逐步积累的误差，目标描述才能说明想要的变化。拿其中任意一个分数给三个问题同时打分，都可能奖励错误行为。

<div id="study" class="reading-point"></div>

## 研究动机

阿里云公开的是第一次改夜景、第二次改印章后的两个文件。第二次指令特别要求保留文字。先分离“远处是否变化”这个可以精确回答的问题，再看缺少印章底纹真值时哪些量仍不可知。

<div id="mechanism" class="reading-point"></div>

## 方法分析

<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem">

{% include paper-figure.html id="qwen-image-3-5-edit-1" %}

{% include paper-figure.html id="qwen-image-3-5-edit-2" %}

</div>

**读取。** 从指南取 [夜景 PNG](https://g-adoc.alcasset.com/media/maas_docs/sfm/en/images/6a4b3c2d1e0f8a12.png) 与 [改色 PNG](https://g-adoc.alcasset.com/media/maas_docs/sfm/en/images/6a4b3c2d1e0f8a11.png)，依次保存为 `edit1.png` 和 `edit2.png`。两份文件的 SHA-256 前 12 位分别为 `dbe88a4e4ed3` 和 `c9b264cce890`。若线上文件有变，可从[归档目录](https://github.com/LH-Frank/LH-Frank.github.io/tree/main/src/blogs/Evaluation/Iterative%20Edit%20Audit/reference)取相同版本。

**逐点比较。** 扣除颜色前转成有符号整数，避免 8 位减法回绕。数组先行后列，原点在左上角。下面是本次计算的最小实现，使用 Pillow 和 NumPy。

```python
from PIL import Image
import numpy as np

def load(path):
    with Image.open(path) as img:
        assert img.mode == "RGB" and img.size == (1536, 1920)
        return np.array(img, dtype=np.int16)

d = np.abs(load("edit1.png") - load("edit2.png")).max(axis=2)
y, x = np.where(d > 0)
print(x.min(), x.max() + 1, y.min(), y.max() + 1)
outside = np.ones(d.shape, dtype=bool)
outside[:240, 1152:] = False
for t in (0, 8, 32, 64):
    print(t, (d > t).sum(), (d[outside] > t).sum())
```

**区域定义。** 最小包围框横向 [1273, 1509)，纵向 [26, 178)，面积 35,872 像素。用变化点自身定义边框，框外当然没有变化。为避免这种循环论证，另用图宽的四分之一、图高的八分之一划出右上角。这个粗框仍是看过样例后选的，只适合描述本图。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="本文对照官方两张图片复算 · 每像素三个通道的最大绝对差，8 位色阶">
  <table>
    <caption class="evidence-note"><a href="https://www.alibabacloud.com/help/en/model-studio/qwen-image-edit-guide">本文对照官方两张图片复算 · 每像素三个通道的最大绝对差，8 位色阶 ↗</a></caption>
    <thead><tr><th scope="col">严格大于</th><th scope="col">变化像素</th><th scope="col">占全图</th><th scope="col">粗框外变化像素</th></tr></thead>
    <tbody>
      <tr><th scope="row">0</th><td>32,719</td><td>1.10945%</td><td>0</td></tr>
      <tr><th scope="row">8</th><td>22,409</td><td>0.75985%</td><td>0</td></tr>
      <tr><th scope="row">32</th><td>17,923</td><td>0.60774%</td><td>0</td></tr>
      <tr><th scope="row">64</th><td>15,980</td><td>0.54186%</td><td>0</td></tr>
    </tbody>
  </table>
</div>

精确变化点中有 10,310 个只差 1 到 8 级。高阈值会漏掉这些小改动。对设计源文件逐字检查可以保留零阈值，对有损转码后的发布图还需要同一张图只经转码的对照。本例只比较解码后的 RGB 数值。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="以第二轮输入为参照 · 两个计算基线和一组缺失的模型对照">
  <table>
    <caption class="evidence-note"><a href="https://www.alibabacloud.com/help/en/model-studio/qwen-image-edit-guide">以第二轮输入为参照 · 两个计算基线和一组缺失的模型对照 ↗</a></caption>
    <thead><tr><th scope="col">条件</th><th scope="col">全图相同率 ↑</th><th scope="col">粗框外相同率 ↑</th><th scope="col">印章底色</th></tr></thead>
    <tbody>
      <tr><th scope="row">原样复制输入，构造基线</th><td>100%</td><td>100%</td><td>未修改</td></tr>
      <tr><th scope="row">指南所示第二次编辑</th><td>98.89055%</td><td>100%</td><td>目视变为蓝绿色</td></tr>
      <tr><th scope="row">关闭一致性，其他条件相同</th><td>未提供</td><td>未提供</td><td>未知</td></tr>
    </tbody>
  </table>
</div>

**多轮时要保留两套掩码。** 用本轮允许区的补集检查相邻两帧。再把历次允许区取并集，用其补集比较当前结果和起点。若第一轮允许修改日程，后面必须保留新版日程，第二项会永远排除它。还要为每块已交付的内容保存最后一次获准修改后的图像。可用 [MagicBrush 的单步真值和递归输入](/blogs/evaluation/magicbrush/)分离累积效应。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在同一批图片中加入原样复制、只做重编码和模型关闭一致性三组对照。改色目标用底纹内指定色差容限，文字用人工核过的转录，背景用像素变化率。三项同时合格才算通过。当前没有真实开关对照或百轮轨迹。</p>
