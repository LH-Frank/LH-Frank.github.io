---
layout: page
title: "技术报告 Kimi|Kimi-VL Technical Report"
description: "补录 2025 年报告。拆开输入分辨率、思考长度和版本升级，复算五个推理基准的分差。"
model: Kimi
lang: zh-CN
date: 2026-12-21 00:00:00 +0800
permalink: /technical-reports/kimi-vl/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Kimi Team · [arXiv 2504.07491v3](https://arxiv.org/abs/2504.07491) · [报告原文](https://arxiv.org/pdf/2504.07491) · 2025-04-10 首发，06-23 修订，2026-12-21 补录

<div id="study" class="reading-point"></div>

图上两条线交在一起。模型把虚线当成实线，多写几页推导也很难救回来。如果它已经读对两条线，只差把几个不等式联立起来，增加推理时间才可能有用。Kimi-VL 报告给了一个判断从哪里查起的办法。先看同一个模型的预算曲线，再看换模型后的成绩。

<div id="mechanism" class="reading-point"></div>

## 一张图怎样进入语言模型

{% include paper-figure.html id="kimi-vl-fig-3" %}

第 2.1 节的 MoonViT 从 SigLIP-SO-400M 初始化。细长表格和方形截图可以保留不同的图块网格，展平后一起处理。插值后的绝对位置保留原有空间参照，二维旋转位置编码补充行列关系。随后把相邻 2 × 2 个位置的特征移到通道维，经两层投影接入 Moonlight。语言模型总参数约 16B，每个词元激活约 2.8B。

假设某张图在编码器末端有 40 行、80 列特征。重排后语言模型接收 20 × 40 = 800 个位置。视觉塔此前已经处理了 3,200 个位置。节省语言上下文和降低视觉计算发生在不同环节。[从 MoonViT 到 MoonViT-3D](/blogs/vision-language/moonvit-3d/)继续算视频如何叠加时间维。

## 4.4 万亿词元里，哪些更新了语言模型

{% include paper-figure.html id="kimi-vl-fig-4" %}

图 4 和表 1 从一个已读过 5.2 万亿纯文本词元的检查点起算。后续 4.4 万亿里，有 2.1 万亿用于准备视觉输入。先用 2 万亿训练图文匹配和描述生成，损失中描述项权重为 2。接着用 0.1 万亿对齐视觉塔与语言模型，只更新视觉塔和投影层。两阶段分别让模型学会辨认配对、生成细节，再把特征变成语言模型能使用的表示。

余下 2.3 万亿才是联合更新。1.4 万亿逐步提高多模态数据占比，0.6 万亿换入高质量样本和少量合成问答，0.3 万亿把窗口从 8K 经 32K 扩到 128K。每次扩窗保留 75% 的短数据。表 2 的插针检索在超过 64K、至多 128K 那一档，文本和视频召回准确率分别为 87.0% 和 91.7%。在长输入中找回一条线索，仍比跨页核对单位、年份和脚注少了几步。

## 从会回答到会长推理

{% include paper-figure.html id="kimi-vl-fig-5" %}

图 5 先用图文与纯文本指令混合训练，在 32K、128K 下各训练一轮。系统和用户提示不计入监督损失，答案与特殊词元接受监督。作者再用核验过的长推理样本预热，最后按答案对错给奖励，用当前轮策略作为相对熵约束的参照，下一轮更新参照。另加长度惩罚，并按难度和历史成功率安排采样。

这条路径解释了为什么同一模型可以既训练少写冗余步骤，又在难题上使用更长的上限。只看奖励中的答案对错，仍无法判定每个中间推理步骤都正确。[多次采样的推理评估](/blogs/evaluation/rlvr-pass-at-k/)讨论了如何进一步核对。

<div id="comparison" class="reading-point"></div>

## 先固定模型，只改思考上限

图 13 用的是初版 Kimi-VL-Thinking。表里摘出四个上限，数字为准确率百分数。上限约束单次生成允许思考多长，每道题实际生成的长度可以更短。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 13 · 同一初版 Thinking 检查点的推理词元上限与准确率">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2504.07491v3#page=18">图 13 · 同一初版 Thinking 检查点的推理词元上限与准确率 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">1K</th><th scope="col">4K</th><th scope="col">8K</th><th scope="col">16K</th></tr></thead>
    <tbody>
      <tr><th scope="row">MathVision</th><td>18.7</td><td>29.0</td><td>34.0</td><td>36.8</td></tr>
      <tr><th scope="row">MathVista</th><td>66.7</td><td>70.9</td><td>70.6</td><td>71.3</td></tr>
      <tr><th scope="row">MMMU</th><td>49.2</td><td>56.2</td><td>60.1</td><td>61.7</td></tr>
    </tbody>
  </table>
</div>

从 4K 放宽到 16K，MathVision 多了 **7.8 个百分点**，MathVista 只多 0.4 个百分点，中间还小幅回落。图里没有重复运行的误差范围。若服务的题目更接近后者，我会先统计有多少错误样本真的触及了长度上限，再决定是否为所有请求提高预算。

## 更新版本后，平均输出反而更短

表 4 比较两个 Thinking 版本的 pass@1。这里直接用表中一位小数相减。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · Thinking 两个版本的 pass@1 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2504.07491v3#page=17">表 4 · Thinking 两个版本的 pass@1 ↑ ↗</a></caption>
    <thead><tr><th scope="col">基准</th><th scope="col">初版</th><th scope="col">2506</th><th scope="col">差值，百分点</th></tr></thead>
    <tbody>
      <tr><th scope="row">MathVision 全集</th><td>36.8</td><td>56.9</td><td>+20.1</td></tr>
      <tr><th scope="row">MathVista mini</th><td>71.3</td><td>80.1</td><td>+8.8</td></tr>
      <tr><th scope="row">MMMU 验证集</th><td>61.7</td><td>64.0</td><td>+2.3</td></tr>
      <tr><th scope="row">MMMU-Pro 平均</th><td>43.0</td><td>46.3</td><td>+3.3</td></tr>
      <tr><th scope="row">VideoMMMU</th><td>55.5</td><td>65.2</td><td>+9.7</td></tr>
    </tbody>
  </table>
</div>

第 4.3 节文字给 MathVista、MMMU、MMMU-Pro 写的增幅依次为 8.4、2.1、3.2，与表内差值有出入。另一个容易错用的数字是 ScreenSpot-Pro。表 3 的 Kimi-VL 为 34.5，表 5 的 Instruct 为 35.4，初版 Thinking 是空项。不能拿其中任一数值充当初版 Thinking 的成绩。

这两道题的预算实验和版本实验可以放在一起读。MathVision 仅延长思考上限多 7.8 个百分点，换到 2506 版则比初版高 20.1 个百分点。MathVista 的对应数字为 0.4 与 8.8。长度上限、实际消耗和版本需要分开比较。

<div id="open-question" class="reading-point"></div>

2506 在 MathVision 上平均输出从约 5.8K 缩到 4.4K，约少 24%。同时单图像素上限升至 320 万。表 4 没有固定分辨率重训，单靠这张表无法分配各项改动的贡献。排查自己的图表模型时，可以先让模型单独抄出刻度，再给同一道题提供人工核对的刻度，分别测 4K 和 16K。若补上刻度就消除了大部分错误，优先改善读图会更有针对性。本文只复算了报告数字，未运行这组模型实验。

</div>
