---
layout: post
title: "EnCodec｜多个码本怎样逐层补回声音细节？"
description: "从残差向量量化到听感实验，解释 Qwen Omni 中语音编码和生成的分工。"
topic: Multimodal
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/multimodal/encodec/
---

<div id="study" class="reading-point"></div>

## 一帧声音为什么有多个编号

语音和音乐都要从有限的码率中恢复短时变化。一次性扩大码本会增加查找与训练难度，逐级量化则让后续码本专门补偿前一级的误差。

<div id="mechanism" class="reading-point"></div>

### 从向量到残差，再从编号回到波形

{% include paper-figure.html id="encodec-fig-1" %}

编码器先把短时间波形压成向量。第一次量化在码本中找近似向量，把编码结果与原向量的差传给下一级。每一级只拟合上一级没表达好的部分，解码时将各级近似相加。这个过程称作残差向量量化，简称 RVQ。

举例说，每秒 50 帧，每帧用 8 个码本，每个码本 1,024 项，定长索引需要 10 比特。忽略封装和熵编码，码率就是 50 × 8 × 10，即 4,000 比特每秒。这是说明性算例。增加码本会增加每帧要提供的信息，也可能改变生成等待时间。

**从离散编号还原时间信号。** 解码端只收到各级码字的编号，查表相加后交给波形解码器。后一级只能补偿前面留下的误差。训练时，重建损失约束整体波形和频谱，判别器额外检查不同时间尺度的局部纹理。判别器参与训练，传输时没有必要把它的判断一并发出去。

<div id="comparison" class="reading-point"></div>

## 为什么波形误差小还要请人听

EnCodec 将重建、感知与对抗信号结合，并用损失平衡器控制各项目标对梯度的贡献。不同损失的数值量纲差异很大，直接给出相同系数无法保证更新时影响相同。论文在多个码率、语音、带噪语音和音乐上使用 MUSHRA 主观听评，并配合消融。音质评价要覆盖人耳对金属声、失真与背景噪声的感知。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 24 kHz 流式、标称 6 kbps，MUSHRA 听评分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2210.13438v1#page=8">表 1 · 24 kHz 流式、标称 6 kbps，MUSHRA 听评分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">编码器</th><th scope="col">干净语音</th><th scope="col">带噪语音</th><th scope="col">音乐 1</th><th scope="col">音乐 2</th></tr></thead>
    <tbody>
      <tr><th scope="row">Opus</th><td>30.1 ± 2.8</td><td>19.1 ± 5.9</td><td>20.6 ± 5.8</td><td>17.9 ± 5.3</td></tr>
      <tr><th scope="row">Lyra-v2</th><td>66.2 ± 2.9</td><td>59.9 ± 3.3</td><td>75.7 ± 2.6</td><td>48.6 ± 2.1</td></tr>
      <tr><th scope="row">EnCodec</th><td>83.1 ± 2.7</td><td>69.4 ± 2.3</td><td>92.9 ± 1.8</td><td>91.3 ± 2.1</td></tr>
    </tbody>
  </table>
</div>

MUSHRA 让听者在同一素材上比较多个版本，保留隐藏参考和低质量锚点。与同码率 Lyra-v2 比，干净语音多 16.9 分，带噪语音只多 9.5 分，第二组音乐则多 42.7 分。Opus 提供传统编码参照。这几行比较完整编码器，无法单独识别残差量化的作用。

### 把训练时的判别器换掉，哪个指标先变

表 2 固定编码任务，改变判别器观察声音的方式。MPD 按多个周期检查波形，MS-STFT 比较不同窗长的时频结构。SI-SNR 先容许整体缩放，再衡量信号与残差之比。ViSQOL 是客观感知质量估计，MUSHRA 来自听者。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 判别器消融，三项均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2210.13438v1#page=9">表 2 · 判别器消融，三项均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">判别器</th><th scope="col">SI-SNR</th><th scope="col">ViSQOL</th><th scope="col">MUSHRA</th></tr></thead>
    <tbody>
      <tr><th scope="row">MPD</th><td>7.35</td><td>4.24</td><td>60.7 ± 2.8</td></tr>
      <tr><th scope="row">MS-STFT</th><td>6.67</td><td>4.35</td><td>77.5 ± 1.8</td></tr>
      <tr><th scope="row">MS-STFT + MPD</th><td>6.55</td><td>4.34</td><td>79.0 ± 1.9</td></tr>
    </tbody>
  </table>
</div>

从 MPD 换成 MS-STFT，SI-SNR 降低 0.68，听评分却高了 16.8 分。再加回 MPD，听评分只多 1.5，误差范围仍有重叠。要判断额外判别器是否值得，应看同一素材上的配对评分和训练开销，不能只按均值排序。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　同一说话人逐步叠加噪声，同时测听感和转写错误率。若听感先降而字词仍清楚，应优先检查背景纹理的重建。</p>

## 和 Qwen Omni 的关系

这是理解神经音频编码的背景论文。Qwen3-Omni 与 Qwen3.5-Omni 披露了多码本、残差编码预测与因果波形重建，不应据此推断它们采用了 EnCodec 的权重或全部训练目标。前代 Qwen2.5-Omni 采用分块声学生成，比较两条路线时，既要测首帧等待，也要在相同文本下测词错误率与听感。

---

论文原文 · [arXiv 2210.13438v1](https://arxiv.org/pdf/2210.13438v1)

相关报告 · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }})
