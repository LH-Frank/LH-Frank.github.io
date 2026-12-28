---
layout: post
title: "技术报告 Vision-Language|Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models"
description: "对读 CVPR 表 4 的随机坐标对照和补充表 12 的裁图实验，解释什么样的中间输出值得保留。"
archive_title: "Molmo｜先把物体指出来，为什么比直接报数准？"
topic: Vision-Language
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/vision-language/molmo-and-pixmo/
---

Matt Deitke 等 · [CVPR 2025 Best Paper Honorable Mention](https://cvpr.thecvf.com/Conferences/2025/News/Awards_Press) · [会议版](https://openaccess.thecvf.com/content/CVPR2025/papers/Deitke_Molmo_and_PixMo_Open_Weights_and_Open_Data_for_State-of-the-Art_CVPR_2025_paper.pdf) · [补充材料](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Deitke_Molmo_and_PixMo_CVPR_2025_supplemental.pdf)

## Summary

给同一类计数问题，模型可以直接回答“三把椅子”，也可以先写出三把椅子各自的坐标，再报总数。Molmo 在 PixMo-Count 验证集上用后一种方式把准确率从 80.2% 提高到 86.3%。如果只想让模型多生成一些字，把坐标换成随机位置、保留正确的点数，成绩却掉到了 76.3%。

这篇 CVPR 2025 最佳论文荣誉提名工作的价值，在于它把输出顺序、坐标含义和输入分辨率分别做了对照。

## 领域问题

一张照片里有三把外观相同的椅子，左边两把靠在一起，右边一把被桌面挡住。如果模型直接说“三把”，即便结果正确，也不知道它有没有把左边的椅子数两遍、再漏掉右边一把。输出三个位置后，读者可以把点画回图中，查出这种相互抵消的错误。

<div id="study" class="reading-point"></div>

## 研究动机

PixMo 提供图像描述、指点和计数等不同形式的监督。采集描述时先让标注者口述图像，再把转写文本用于训练。指点任务要求把词语与图上位置联系起来，计数任务则可以同时要求位置和总数。模型在写下最后一个数字之前，已经有一串自己写出的候选实例可以参考。

一个自然的疑问是，多出来的计算是否就足以解释提升。若先写任意等长内容都有用，随机点也应该带来相近的进步。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="molmo-and-pixmo-fig-2" %}

补充材料图 5 展示了输入的构造。模型同时接收一张低分辨率全图和若干互相重叠的局部裁图。相邻裁图重叠四个视觉小块，即 56 像素。重叠让边缘物体有机会在另一块里完整出现，重叠边缘中多出的特征在送进连接器前就被去掉。模型还用可学习的向量区分完整、部分和没有填充的区域。

{% include paper-figure.html id="molmo-and-pixmo-fig-3" %}

裁图越多，局部物体越大，但同一个目标也可能横跨重叠区域。模型若只在少量裁图上学过从局部坐标还原全局位置，测试时突然加图就可能重复或遗漏。

输出端把点写成归一化的文本坐标。比如三把椅子可以依次给出左上、右上、下方三个点，然后报三。按从上到下、从左到右的可预测顺序排列后，同一组对象有了稳定的书写次序。反过来先写数字，后面的坐标就无法参与已经完成的数字预测。

<div id="comparison" class="reading-point"></div>

## 实验分析

会议版第 98 页表 4 使用只在 PixMo-Points 和 PixMo-Count 上微调的模型。下表是 CountBenchQA 测试集和 PixMo-Count 验证集的准确率，单位为百分比。前四行来自表 4a，后两行分别来自 4b 和 4c，各自与默认的先指后数比较。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 两套计数基准上的准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Deitke_Molmo_and_PixMo_Open_Weights_and_Open_Data_for_State-of-the-Art_CVPR_2025_paper.pdf#page=8">表 4 · 两套计数基准上的准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">训练或读出方式</th><th scope="col">CountBenchQA</th><th scope="col">PixMo</th></tr></thead>
    <tbody>
      <tr><th scope="row">直接报数</th><td>87.9</td><td>80.2</td></tr>
      <tr><th scope="row">先指后数</th><td>89.4</td><td>86.3</td></tr>
      <tr><th scope="row">先数后指</th><td>81.5</td><td>77.6</td></tr>
      <tr><th scope="row">用正则统计点数</th><td>88.4</td><td>85.4</td></tr>
      <tr><th scope="row">训练时不固定顺序</th><td>85.4</td><td>74.1</td></tr>
      <tr><th scope="row">随机位置、正确点数</th><td>85.9</td><td>76.3</td></tr>
    </tbody>
  </table>
</div>

在 PixMo 上，程序直接数模型输出的点，只比让模型再报一遍总数低 0.9 个百分点。训练时打乱点的次序却低了 12.2 个百分点。随机位置的实验在训练时就替换了坐标。它支持给模型提供真实空间位置的做法。要判断最后一个数字究竟依赖哪些点，还需要在推理过程中单独换掉这些点。

### 把图切得更细，能补救漏数吗？

补充表 12 换到另一组高分辨率实验。训练裁图上限为 12 时，默认测试配置虽然写作“12, 36”，计数任务仍只用 12。带星号的“12, 36*”才把计数也提到 36。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="补充材料表 12 · 以计数任务实际裁图上限分组，准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/supplemental/Deitke_Molmo_and_PixMo_CVPR_2025_supplemental.pdf#page=7">补充材料表 12 · 以计数任务实际裁图上限分组，准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">CountBenchQA</th><th scope="col">PixMo-Count</th></tr></thead>
    <tbody>
      <tr><th scope="row">上限 12</th><td>88.5</td><td>85.2</td></tr>
      <tr><th scope="row">仅测试改 36</th><td>87.7</td><td>73.9</td></tr>
      <tr><th scope="row">36 再适配 3000 步</th><td>88.9</td><td>87.4</td></tr>
    </tbody>
  </table>
</div>

把计数任务的裁图上限由 12 提到 36，PixMo-Count 下降 11.3 个点，CountBenchQA 只下降 0.8 个点。适配后前者回升 13.5 个点。图块数量与训练分布需要一起看，额外训练本身仍可能解释一部分回升。

直接按 36 训练的结果在表中精度下与再适配相同。额外微调改变了训练预算，不能由此推断两条路线同样便宜。类似的分配问题在视频里还多了时间这一维，见 [APC 的手势回放](/blogs/vision-language/adaptive-peak-canvas/)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把点还原到原图，分别数裁剪交界和图块内部的漏点、重复点。再给 12 裁图组等量微调，检查回升是否来自额外训练。</p>

若要分清位置与输出长度的作用，可以把点数和分词后长度都相同的两幅图配对，交换有序坐标序列，观察最终数字和落点精度分别怎样变化。本文仅核对会议版与补充材料，未做交换实验。
