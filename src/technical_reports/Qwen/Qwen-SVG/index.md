---
layout: page
title: "技术报告 Qwen|Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation"
description: "沿 4.4 秒的示例核对图形、字形和声音的编辑单位，区分九类任务展示与定量评测。"
model: Qwen
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /technical-reports/qwen-svg/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Qwen-Image Team · arXiv:2612.15631v1 · 2026-12-09 · [论文与版本](https://arxiv.org/abs/2612.15631v1) · [原文 PDF](https://arxiv.org/pdf/2612.15631)

<div id="study" class="reading-point"></div>

把一段配音动画的字幕推迟半秒，声音和人物动作保持原样。用 Qwen-SVG 描述这次修改时，可以直接找到控制字幕可见性的关键帧。若改成“让人物晚半秒开口”，还得决定是否移动嘴部动作、停顿和环境声。**能找到一个可改的参数，与知道哪些参数应该一起改，是两个层次的问题。**

<div id="mechanism" class="reading-point"></div>

## 追踪一段 4.4 秒的场景

论文图 2 把举杯、字幕和说话声放进同一份代码。下表按渲染时刻整理原图给出的三个位置。它们分别说明一种寻址方式，不能据此判断三个事件已经同步。

{% include paper-figure.html id="qwen-svg-fig-2" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 2 · 同一段 4.4 秒示例中不同时间的渲染状态">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.15631v1#page=5">图 2 · 同一段 4.4 秒示例中不同时间的渲染状态 ↗</a></caption>
    <thead><tr><th scope="col">时间</th><th scope="col">文档里的位置</th><th scope="col">渲染结果</th></tr></thead>
    <tbody>
      <tr><th scope="row">0.83 秒</th><td>面部图形组的关键帧</td><td>面部特征上移 21 个 SVG 单位</td></tr>
      <tr><th scope="row">1.067 至 2.633 秒</th><td>字幕父组的可见性</td><td>显示锚点位于 (256, 274) 的文字</td></tr>
      <tr><th scope="row">3.296 秒</th><td>音频帧的局部增益</td><td>该帧相对所在组提高 12 dB</td></tr>
    </tbody>
  </table>
</div>

<div class="evidence-scroll" role="region" tabindex="0" aria-label="按图 2 字幕组的时间计算，第二行为本文假设的修改">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.15631v1#page=5">按图 2 字幕组的时间计算，第二行为本文假设的修改 ↗</a></caption>
    <thead><tr><th scope="col">字幕</th><th scope="col">开始（秒）</th><th scope="col">结束（秒）</th><th scope="col">时长（秒）</th></tr></thead>
    <tbody>
      <tr><th scope="row">原例</th><td>1.067</td><td>2.633</td><td>1.566</td></tr>
      <tr><th scope="row">延后半秒</th><td>1.567</td><td>3.133</td><td>1.566</td></tr>
    </tbody>
  </table>
</div>

字幕停留时间相同，与动作重合的区间却会改变。这个演算不需要改音频。若字幕的父组还承载别的元素，先要拆出独立的字幕组，否则其他元素也会推迟。

## 同样是改一个字，代码里可能根本没有这个字

第 3.2 节给出两种文字表示。排版文字保存 Unicode 字符及字体和布局，适合改文案。书法用路径描出笔画，控制点可以保留飞白和线条变化，但搜索一个汉字未必能找到对应轮廓。用户想做的是批量改字还是局部修形，会影响该选哪种表示。

图像和动作也有类似差别。CodeImage 用路径和渐变描述轮廓与着色。CodeVideo 给组添加变换和时间信息。第 4.8 节的示例把手和杯子放进同一组，一次平移就能维持抓握关系。需要松手时，继续只改这一组的位移就不够了。

声音则依赖作者定义的元素和 JavaScript 解码器。显著频率成分有明确的系数，其余成分由频带能量包络辅助合成。修改一个系数能改变一小段振荡，改一个词可能涉及许多帧。只把文件交给普通 SVG 查看器，不能指望它原生合成这些声音。具体算例见 [CodeAudio 的局部编辑](/blogs/multimodal/codeaudio/)。

{% include paper-figure.html id="qwen-svg-fig-7" caption="图中音频分帧后分别编码。改字幕时可以保持这些数值不变，检验时间同步还需对照重新渲染的波形。" %}

<div id="comparison" class="reading-point"></div>

## 九项任务提供了什么证据

第 4 节的九项任务可以按输出分组。分组后容易看出，有些任务变化的是条件输入，有些增加了待生成的通道。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4 节 · 依输出类型对论文的任务与示例归类">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.15631v1#page=9">第 4 节 · 依输出类型对论文的任务与示例归类 ↗</a></caption>
    <thead><tr><th scope="col">输出</th><th scope="col">条件输入</th><th scope="col">对应小节</th></tr></thead>
    <tbody>
      <tr><th scope="row">文字或字形</th><td>文本</td><td>4.1</td></tr>
      <tr><th scope="row">静态图形</th><td>文本，可附一张图</td><td>4.2–4.3</td></tr>
      <tr><th scope="row">动画</th><td>文本，可附图片或视频</td><td>4.4–4.6</td></tr>
      <tr><th scope="row">声音</th><td>文本</td><td>4.7</td></tr>
      <tr><th scope="row">带声音的动画</th><td>文本，可附图片</td><td>4.8–4.9</td></tr>
    </tbody>
  </table>
</div>

图 15 和图 16 分别给出六个纯文本条件和六个附图条件的视听示例。可以逐项核对指令、画面、波形和代码片段，但两组提示与场景并未逐对固定。它们能展示哪些内容可以表达，无法估计加一张参考图能让同步误差减少多少。论文也没有提供可据以复现完整训练的配方。

一组可比较的基线是直接移动字幕时间和逐帧重做相同片段。要估计编辑成功率，需在同一批成品上施加同样的时间偏移，按片段统计字幕准时且其他通道保持不变的比例。九类展示没有给出这个分母。

<div id="open-question" class="reading-point"></div>

## 一个可以检验的编辑要求

对于开头的字幕任务，可以固定字体、渲染器版本和音频随机序列，同时关闭会改变整体增益的限幅，分别渲染修改前后的文档。比较字幕区域以外的像素和整段音频，再检查新旧字幕出现时刻。若音频也变了，先用同一份原文连跑两次检查渲染波动。这是本文提出的验证方案，尚未运行完整渲染器。

需要处理已有照片的半透明边缘时，[Qwen-Image-2.1](/technical-reports/qwen-image-2-1/)提供了另一种可测目标。它把透明度放进像素表示，适合检查换底后的视觉一致性。这里的字幕例子则要求保留一个可单独定位和修改的对象。

</div>
