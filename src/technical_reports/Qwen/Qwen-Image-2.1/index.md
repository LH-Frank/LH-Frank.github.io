---
layout: page
title: "技术报告 Qwen|Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model"
description: "从同一张透明贴纸的输入和输出，分析双 VAE 的兼容性、透明度蒸馏和八图编辑的计时基线。"
model: Qwen
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /technical-reports/qwen-image-2-1/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Qwen-Image Team · arXiv:2612.18943v1 · 2026-12-11 · [论文与版本](https://arxiv.org/abs/2612.18943v1) · [原文 PDF](https://arxiv.org/pdf/2612.18943)

<div id="study" class="reading-point"></div>

把一张半透明的蓝色玻璃贴纸改成绿色，边缘还要透出底图。生成一张贴在白纸上的绿色贴纸，肉眼看或许已经合格。把它拖到黑色画布上，白边却会立刻露出来。**在单一底色上看起来一样的两个像素，可能需要完全不同的透明度。**

Qwen-Image-2.1 把普通生图、带参考图的编辑和透明图生成放进同一个系统。读这份报告时，可以沿着贴纸走一遍，看看透明信息在哪一步仍可用，哪一步会丢失。

<div id="mechanism" class="reading-point"></div>

## 白底图给谁看，原图又给谁看

用 0 到 1 表示单通道亮度。前景亮度 0、透明度通道 α 为 0.5，合成到白底后得到 0.5。一个完全不透明、亮度为 0.5 的像素也得到 0.5。换成黑底，前者变成 0，后者仍是 0.5。要恢复边缘，仅靠白底输入就有歧义。

{% include paper-figure.html id="qwen-image-2-1-fig-4" %}

第 3.2 节把输入分成两路。Qwen3-VL-8B 看到白底合成图和后面的指令，读到“绿色”时已经能关联到图中的玻璃。组装去噪器的条件序列时，模型保留文本隐状态，将视觉隐状态换成 VAE 编出的图像 token。最终模型用 RGBA VAE 编解码，透明参考图因此还有一条保留原始透明信息的路径。

接下来，7B 的 Causal-MMDiT 把系统前缀、参考图、指令和带噪目标排成一列，预测从噪声走向图像所需的速度场。参考图张数为零、一或多张，就分别对应文生图、单图编辑和多图编辑。这里的 7B 只描述去噪器。

<div id="comparison" class="reading-point"></div>

## 换掉解码器，原来的画面还能认出来吗

已有的普通图像训练管线可以用 RGB 奖励模型。作者希望把这部分积累带到透明图上，于是先考察一个更小的问题。把一个编码器产生的潜变量送给另一套解码器，图像还能重建到什么程度？

第 3.1 节先用视觉基础模型的特征约束 RGB 潜空间，扩展输入输出层后，再用黑白两种底色上的合成结果约束 RGBA 表示。表 7 在 ImageNet 上测 RGB 重建。下表中 PSNR 越高越好，LPIPS 越低越好。

{% include paper-figure.html id="qwen-image-2-1-fig-5" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · ImageNet RGB 重建，括号为相对原配解码器的变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.18943v1#page=15">表 7 · ImageNet RGB 重建，括号为相对原配解码器的变化 ↗</a></caption>
    <thead><tr><th scope="col">编码 → 解码</th><th scope="col">PSNR ↑（dB）</th><th scope="col">LPIPS ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">RGB → RGB</th><td>33.30</td><td>0.0363</td></tr>
      <tr><th scope="row">RGB → RGBA</th><td>31.68（−1.62）</td><td>0.0444（+0.0081）</td></tr>
      <tr><th scope="row">RGBA → RGBA</th><td>33.08</td><td>0.0302</td></tr>
      <tr><th scope="row">RGBA → RGB</th><td>31.51（−1.57）</td><td>0.0447（+0.0145）</td></tr>
    </tbody>
  </table>
</div>

固定编码器后，两种交叉解码的峰值信噪比都损失约 1.6 dB。感知特征距离的增量却差了近一倍。两套潜表示能互用到什么程度，要看替换方向和误差的定义。ImageNet 只检验可见的 RGB 重建，贴纸边缘的透明度需要另测。

## 透明编辑要看哪一列

作者从同一 RGB 基座出发，一路让四个专家通过强化学习改善普通图像，另一路换用 RGBA VAE 继续训练。随后学生沿自己的生成轨迹向这些专家和透明分支学习。[分支训练与蒸馏消融](/blogs/alignment/rgb-rgba-distillation/)解释了为什么普通文生图分数可能掩盖透明编辑退步。

{% include paper-figure.html id="qwen-image-2-1-fig-7" %}

回到贴纸，表 5 的 TransEdit-Bench 把语义一致性、感知质量和透明度一致性分开。以专门处理分层图像的 Qwen-Image-Layered 1.5 为对照，看看普通图像编辑和透明合成的要求能否同时满足。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · TransEdit-Bench，各项越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.18943v1#page=13">表 5 · TransEdit-Bench，各项越高越好 ↗</a></caption>
    <thead><tr><th scope="col">语言与模型</th><th scope="col">语义</th><th scope="col">感知</th><th scope="col">透明度</th><th scope="col">总分</th></tr></thead>
    <tbody>
      <tr><th scope="row">英文 · Layered 1.5</th><td>9.23</td><td>7.72</td><td>9.45</td><td>8.65</td></tr>
      <tr><th scope="row">英文 · 2.1</th><td>9.23</td><td>7.80</td><td>9.60</td><td>8.78</td></tr>
      <tr><th scope="row">中文 · Layered 1.5</th><td>9.08</td><td>7.72</td><td>9.39</td><td>8.54</td></tr>
      <tr><th scope="row">中文 · 2.1</th><td>9.06</td><td>7.80</td><td>9.48</td><td>8.63</td></tr>
    </tbody>
  </table>
</div>

英文集上语义不变，透明度一致性提高 0.15 分。中文集上后者提高 0.09 分，语义却低 0.02 分。汇总分掩盖了这种分歧，也没有量出玻璃这类半透明材质的单独收益。

**还缺一项边缘检查。** 把误差分成边缘、纯前景、透明背景三部分。若大部分差异只在透明背景的 RGB 值上，合成后的可见误差可能很小。

## 八张参考图的计时能用在单张贴纸上吗

图 6 固定一张 H800、40 步采样，输出和八张参考图均为 1024 × 1024。全注意力的 2.0 用时 250.3 秒，2.1 关闭和开启缓存分别用时 198.9 与 37.4 秒。报告的 6.70 倍以 2.0 为基线。同一模型只切换缓存，用图中时间复算则是 198.9 ÷ 37.4，约 **5.32 倍**。

{% include paper-figure.html id="qwen-image-2-1-fig-6" %}

### 时延缩短是否伴随编辑质量下降

表 8 把 Qwen-Image-Bench 英文文生图与 GEdit 英文编辑分开计时。要判断掩码和缓存各自的代价，可以把只换掩码的一行放在中间。每个单元格先给任务总分，再给生成秒数。分数只在同一列内比较。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · 任务总分 ↑ 与时延（秒）↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.18943v1#page=15">表 8 · 任务总分 ↑ 与时延（秒）↓ ↗</a></caption>
    <thead><tr><th scope="col">注意力与缓存</th><th scope="col">文生图</th><th scope="col">编辑</th></tr></thead>
    <tbody>
      <tr><th scope="row">全注意力</th><td>57.84 / 43.92</td><td>8.370 / 107.99</td></tr>
      <tr><th scope="row">混合粒度因果，关闭缓存</th><td>60.28 / 42.97</td><td>8.366 / 94.14</td></tr>
      <tr><th scope="row">混合粒度因果，开启缓存</th><td>60.28 / 40.28</td><td>8.366 / 56.12</td></tr>
    </tbody>
  </table>
</div>

同一掩码下，两项总分按表中精度都没变。缓存让文生图省了 2.69 秒，让编辑省了 38.02 秒。若跨到第一行，模型能看到哪些位置也发生了变化，不能再把差值全算给缓存。具体可以复用哪些状态，见 [Causal-MMDiT 的前缀缓存](/blogs/base-model/causal-mmdit/)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把输入固定为同一张半透明贴纸，逐次增加一张不提供新信息的参考图。每次比较缓存开关下的时延、显存峰值和合成边缘误差。这样能检查八图设置下的大幅提速在单图需求上还剩多少。</p>

[Qwen-Image-3.5 的发布说明](/technical-reports/qwen-image-3-5/)提供了连续编辑样例。新版尚未披露内部架构，图 4 和表 7 的结论只适用于这里的 2.1。

</div>
