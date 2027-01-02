---
layout: post
title: "技术报告 Evaluation|Kimi K2.5: Visual Agentic Intelligence"
description: "从两版 PDF 的向量坐标重算 OCRBench 和 MathVision，再把四个训练终点与最终评测逐项对齐。"
archive_title: "Kimi K2.5｜同一张训练曲线，为什么少了 53 个点？"
topic: Evaluation
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/evaluation/kimi-k25-curves/
---

Kimi Team · [v2 第 4 页](https://arxiv.org/pdf/2602.02276v2#page=4) · [v3 第 4 页](https://arxiv.org/pdf/2602.02276v3#page=4) · [模型与训练全貌](/technical-reports/kimi-k2-5/)

## Summary

Kimi K2.5 的视觉强化学习曲线记录了多大的文字识别增幅？从 8 月的图 2 读到约 11.6 个百分点，从 12 月的图 2 读到约 7.2 个百分点。两张图都结束在 91.0% 附近。差别从第一个点就开始了。

## 领域问题

训练曲线回答的是某段训练期间指标怎样变化。读者往往还想知道每增加一份算力能多答对几题，以及线上最终模型能答对多少题。前者需要可定位的计算量，后者要查最终评测。单靠曲线的高度不能同时回答这三个问题。

<div id="study" class="reading-point"></div>

## 研究动机

[Zero-Vision SFT](/blogs/multimodal/zero-vision-sft/) 的起点已经做过图文联合预训练。监督微调阶段只给文本形式的工具示范，接下来的视觉强化学习才要求模型根据图像完成定位、计数和文档理解等任务。图 2 试图说明这个顺序能让视觉能力继续增长。先核对两版图展示了哪一段增长。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="kimi-k2-5-fig-2" caption="8 月版。右下角 OCRBench 从约 0.794 开始，最下方标注的主刻度是 0.78。" %}

{% include paper-figure.html id="kimi-k2-5-v3-fig-2" caption="12 月版。右下角第一个点略低于 0.84，末点约 0.91。右上角 MathVision 的末点也有变化。" %}

**先找线，再换坐标。** 两个 PDF 都在第 4 页把折线保存成向量路径。下列代码读取图形对象，在内层坐标系中筛选横坐标严格递增的长路径。这样能避开填色区域的闭合边界、网格线和圆点。按上下排、左右列排序，得到四组顶点。这里的层级和分界值只适用于这两个 PDF。

~~~python
import ctypes as ct
import pypdfium2 as pdf
from pypdfium2 import raw

def points(path):
    doc = pdf.PdfDocument(path)
    page = doc[3]
    curves = []
    for obj in page.get_objects(max_depth=2):
        if obj.level != 1 or obj.type != raw.FPDF_PAGEOBJ_PATH:
            continue
        n = raw.FPDFPath_CountSegments(obj)
        if n < 10:
            continue
        xy = []
        for i in range(n):
            seg = raw.FPDFPath_GetPathSegment(obj, i)
            x, y = ct.c_float(), ct.c_float()
            assert raw.FPDFPathSegment_GetPoint(seg, ct.byref(x), ct.byref(y))
            xy.append((x.value, y.value))
        if all(a[0] < b[0] for a, b in zip(xy, xy[1:])):
            curves.append(xy)
    doc.close()
    return sorted(curves, key=lambda c: (c[0][1] < 240, c[0][0]))

for f in ("2602.02276v2.pdf", "2602.02276v3.pdf"):
    series = points(f)
    print([len(c) for c in series], series[-1][0], series[-1][-1])
~~~

**为每张子图单独标定。** 同一张图里，若两个水平网格的纵坐标为 a 和 b，对应刻度 A 和 B，则点 y 的轴值为 `A + (y − a) × (B − A) / (b − a)`。点和网格必须在同一个局部坐标系。以下数值是本文从 PDF 中提取的绘图坐标，保留三位小数。它们给出复查办法，不能代替训练日志。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="两版图 2 的 OCRBench 局部坐标，刻度按各自图面读取">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=4">两版图 2 的 OCRBench 局部坐标，刻度按各自图面读取 ↗</a></caption>
    <thead><tr><th scope="col">版本</th><th scope="col">低刻度 A / a</th><th scope="col">高刻度 B / b</th><th scope="col">首点 y</th><th scope="col">末点 y</th></tr></thead>
    <tbody>
      <tr><th scope="row">v2</th><td>0.78 / 22.840</td><td>0.92 / 202.583</td><td>40.814</td><td>189.745</td></tr>
      <tr><th scope="row">v3</th><td>0.84 / 41.883</td><td>0.91 / 191.315</td><td>37.613</td><td>191.315</td></tr>
    </tbody>
  </table>
</div>

新版首点的纵坐标比 0.84 所在的线低 4.270 个局部单位。每 21.347 个单位约合 1 个百分点，因此起点约为 83.8%。原图的纵轴没有从零开始，直接按线在图框内的位置换算会算错。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 2 · 按网格复算的准确率，单位 %。变化按未取整值计算，均为图上估读">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=4">图 2 · 按网格复算的准确率，单位 %。变化按未取整值计算，均为图上估读 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">顶点 v2 / v3</th><th scope="col">v2 首 → 末</th><th scope="col">v3 首 → 末</th><th scope="col">v3 首末差（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMMU-Pro</th><td>81 / 81</td><td>71.33 → 75.95</td><td>71.33 → 75.95</td><td>+4.62</td></tr>
      <tr><th scope="row">MathVision</th><td>81 / 81</td><td>69.80 → 78.26</td><td>69.80 → 77.66</td><td>+7.86</td></tr>
      <tr><th scope="row">CharXiv 推理</th><td>81 / 81</td><td>63.30 → 76.50</td><td>63.30 → 76.50</td><td>+13.20</td></tr>
      <tr><th scope="row">OCRBench</th><td>81 / 28</td><td>79.40 → 91.00</td><td>83.80 → 91.00</td><td>+7.20</td></tr>
    </tbody>
  </table>
</div>

**同一版本里也要区分末点和峰值。** 对两版都有 81 个顶点的三条线，按绘图顺序对齐，以 0.01 个百分点作为数值容差。MMMU-Pro 和 CharXiv 没有超出容差的差异。MathVision 第 80、81 个点分别下调约 0.40 和 0.60 个百分点。新版的最高点约 78.22%，出现在终点之前。OCRBench 两版点数不同，缺少横轴数值，不能按点号逐项相减。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 最终图像评测得分 ↑，星号表示 Kimi 团队内部评测。v2 与 v3 的这些值相同">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=12">表 4 · 最终图像评测得分 ↑，星号表示 Kimi 团队内部评测。v2 与 v3 的这些值相同 ↗</a></caption>
    <thead><tr><th scope="col">基准</th><th scope="col">K2.5</th><th scope="col">Gemini 3 Pro</th><th scope="col">K2.5 减对手</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMMU-Pro</th><td>78.5</td><td>81.0</td><td>−2.5</td></tr>
      <tr><th scope="row">MathVision</th><td>84.2</td><td>86.1*</td><td>−1.9</td></tr>
      <tr><th scope="row">CharXiv 推理</th><td>77.5</td><td>81.4</td><td>−3.9</td></tr>
      <tr><th scope="row">OCRBench</th><td>92.3</td><td>90.3*</td><td>+2.0</td></tr>
    </tbody>
  </table>
</div>

OCRBench 偏重文字读取，CharXiv 推理题要求从科研图里组织证据，MathVision 把视觉读数和数学求解串在一起，MMMU-Pro 覆盖多个学科。换成同一张表里的 Gemini 3 Pro 作参照，K2.5 的文字识别领先，另三列落后。即便训练曲线都向上，也无法从其中一条预测最终系统在其他任务上的相对位置。[旧版表 4](https://arxiv.org/pdf/2602.02276v2#page=12)可逐行对照。

<div id="open-question" class="reading-point"></div>

**缺失的横轴决定了还能问什么。** 绘图点变少可能来自评测间隔、截取范围或数据来源变化。报告没有交代原因。若能取得原始日志，可按累积 RL FLOPs 取两版重叠区间，固定题目、评分器和解码设置，再比较同预算增量。本文只执行了 PDF 路径提取和坐标复算，没有重跑训练或模型评测。
