---
layout: post
title: "技术报告 Alignment|QLoRA: Efficient Finetuning of Quantized LLMs"
description: "从 64 个权重的存储开销算到分页优化器，逐格复查 8 组 MMLU 得分，再用 T5 补上全量微调对照。"
archive_title: "QLoRA｜基座压到 4 位，梯度怎样穿过冻结的矩阵？"
topic: Alignment
lang: zh-CN
date: 2026-12-29 00:00:00 +0800
permalink: /blogs/alignment/qlora/
---

Tim Dettmers 等 · [NeurIPS 2023 主会](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html) · [会议版 PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf) · [作者代码](https://github.com/artidoro/qlora)

## Summary

一张显卡要装下 650 亿参数的模型，只算 4 位权重，理论下限已经是 32.5 GB。论文图 8 给出的训练内存估算是 45.0 GB。差额里有量化尺度、没有量化的部分、适配器、梯度和优化器状态。想判断能否训练，需要逐项算清哪些数据一直驻留，哪些只在运算时出现。

本文选读 NeurIPS 2023 主会论文 QLoRA。作者代码仓库截至 2026 年 12 月 29 日约有 1.11 万个星标。选题依据为社区使用与讨论度，数据以会议 PDF 为准。

## 领域问题

[LoRA](/blogs/alignment/lora/) 让优化器只跟踪很少的训练参数。但 650 亿个 BF16 权重按每个两字节计算，仅基座就需要 130 GB。把这部分压缩后，前面那层适配器还需要从后面的冻结层获得梯度，怎么计算？

<div id="study" class="reading-point"></div>

## 研究动机

同一个权重有三种用途。它可以常驻显存，供模型反复读取。做矩阵乘法时需要拿到近似数值。只有要修改它时，才需要为它保留参数梯度和优化器状态。把这三处的精度和生命周期分开，才能看出 QLoRA 的节省来自哪里。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="qlora-fig-1" %}

### 模块一　块内缩放和 NF4

把连续 64 个权重分为一块，先记录块内最大绝对值，再用这个尺度把数值映射到 [−1, 1]。每个位置只保存一个四位索引，可以指向 16 种代表值。同一块里若出现特别大的数，其他值会挤向零。分块能限制这种影响的范围，块越小，需要保存的尺度就越多。

{% include paper-figure.html id="qlora-fig-7" %}

NF4 依据标准正态分布分位点安排代表值。靠近零的间隔更密，正负两边用不同数量的点，保留一个精确的零。按图中四舍五入后的代表值演算，若块尺度为 2，权重 0.5 归一化后为 0.25，对应约 0.25 的码点，回读约为 0.50。若权重为 0.60，归一化为 0.30，靠近 0.34，回读约为 0.68。这里演示离散化误差，实际实现要用完整精度的码表。

### 模块二　把尺度也量化一次

原来每 64 个参数还要保存一个 32 位尺度，平均额外占 0.5 位。双重量化先对这些正尺度减去均值，再按每 256 个尺度一组用 8 位表示，每组再存一个 32 位的二级尺度。下面按第 3 节的理想连续块核算，忽略均值、尾块、对齐和其他元数据。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3 节，式 5、6 附近 · 本文按 16,384 个权重复算，1 字节为 8 位">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=5">第 3 节，式 5、6 附近 · 本文按 16,384 个权重复算，1 字节为 8 位 ↗</a></caption>
    <thead><tr><th scope="col">存储内容</th><th scope="col">普通分块字节</th><th scope="col">双重量化字节</th></tr></thead>
    <tbody>
      <tr><th scope="row">四位索引</th><td>8,192</td><td>8,192</td></tr>
      <tr><th scope="row">256 个一级尺度</th><td>1,024</td><td>256</td></tr>
      <tr><th scope="row">二级尺度</th><td>0</td><td>4</td></tr>
      <tr><th scope="row">合计</th><td>9,216</td><td>8,452</td></tr>
      <tr><th scope="row">平均每个权重占用，位</th><td>4.5</td><td>4.126953125</td></tr>
    </tbody>
  </table>
</div>

每个参数约省 0.373 位。对假定全部可量化的 650 亿参数，差额约 3.03 GB，按十进制计。这个数只比较两种尺度存法，和从 BF16 到四位的总节省是两笔账。

### 模块三　把数还原后计算梯度

按式 5 和式 6，先反量化出一级尺度，再用它恢复冻结矩阵的近似值 Ŵ。用列向量写，前向为 `y = Ŵx + BAx`，缩放已并入 B。若上游梯度为 g，输入梯度就是 `Ŵᵀg + AᵀBᵀg`。前层仍能收到信号。基座按需恢复到 BF16 参与计算，优化器只更新适配器。即使两套实验的适配器初始更新量都为零，低精度基座产生的输出已经可能和原模型不同。

### 模块四　分页处理峰值

{% include paper-figure.html id="qlora-fig-8" %}

统一内存在显存不足时把一部分优化器状态迁到主存，需要时再取回。图 8 的 33B 一栏是 24.7 GB，65B 一栏是 45.0 GB。图注限定批量 1、序列长 512，输入梯度估算没有包含注意力部分。它没有给出任意上下文长度下的安全上限。长样本触发迁移的频率与等待时间，仍需单独量。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 先测量化后的预测损失

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · Pile Common Crawl，125M 至 13B 的 OPT、BLOOM、LLaMA 和 Pythia，平均困惑度越低越好">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=6">表 2 · Pile Common Crawl，125M 至 13B 的 OPT、BLOOM、LLaMA 和 Pythia，平均困惑度越低越好 ↗</a></caption>
    <thead><tr><th scope="col">表示</th><th scope="col">平均困惑度</th></tr></thead>
    <tbody>
      <tr><th scope="row">Int4</th><td>34.34</td></tr>
      <tr><th scope="row">Float4 E2M1</th><td>31.07</td></tr>
      <tr><th scope="row">Float4 E3M0</th><td>29.48</td></tr>
      <tr><th scope="row">NFloat4 + DQ</th><td>27.41</td></tr>
    </tbody>
  </table>
</div>

困惑度由真实后续词元的负对数概率得到，反映语言建模中的预测损失。两个 Float4 版本改变指数位与尾数位的分配，NF4 改用非均匀码表。末行同时使用双重量化，单凭这张表不能分离码表与尺度压缩的贡献，更不能用困惑度直接推断对话偏好。

### 再测适配后的知识问答

会议版表 3 的 BF16 基线也训练适配器。固定 LLaMA 规模和微调数据后，用五个示例提示模型回答 MMLU 多学科选择题，下面是测试准确率。最后一列是本站按行相减。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 5-shot MMLU 正确率 %，越高越好。末列为 NF4 + DQ 减 BF16 的百分点">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=6">表 3 · 5-shot MMLU 正确率 %，越高越好。末列为 NF4 + DQ 减 BF16 的百分点 ↗</a></caption>
    <thead><tr><th scope="col">模型与数据</th><th scope="col">BF16</th><th scope="col">FP4</th><th scope="col">NF4 + DQ</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">7B，Alpaca</th><td>38.4</td><td>37.2</td><td>39.0</td><td>+0.6</td></tr>
      <tr><th scope="row">7B，FLAN v2</th><td>45.6</td><td>44.0</td><td>44.5</td><td>−1.1</td></tr>
      <tr><th scope="row">13B，Alpaca</th><td>47.2</td><td>47.3</td><td>47.5</td><td>+0.3</td></tr>
      <tr><th scope="row">13B，FLAN v2</th><td>50.6</td><td>50.0</td><td>50.7</td><td>+0.1</td></tr>
      <tr><th scope="row">33B，Alpaca</th><td>57.7</td><td>55.9</td><td>57.3</td><td>−0.4</td></tr>
      <tr><th scope="row">33B，FLAN v2</th><td>60.5</td><td>58.5</td><td>59.2</td><td>−1.3</td></tr>
      <tr><th scope="row">65B，Alpaca</th><td>61.8</td><td>61.3</td><td>61.8</td><td>0.0</td></tr>
      <tr><th scope="row">65B，FLAN v2</th><td>62.5</td><td>63.3</td><td>63.9</td><td>+1.4</td></tr>
      <tr><th scope="row">原表 Mean</th><td>53.0</td><td>52.2</td><td>53.1</td><td>—</td></tr>
      <tr><th scope="row">八格等权复算</th><td>53.0375</td><td>52.1875</td><td>52.9875</td><td>−0.0500</td></tr>
    </tbody>
  </table>
</div>

**原表和复算值都保留。** NF4 一列相加为 423.9，除以 8 得 52.9875，按一位小数为 53.0。表中印的是 53.1。论文没有在这张表交代能还原该数的额外权重，不能仅凭展示精度断定原因。两种读法都支持整体接近，均不足以证明哪一种普遍胜出。

同一份 FLAN v2 数据，33B 下降 1.3 个百分点，65B 上升 1.4 个百分点。平均差接近零并不能替代目标尺寸上的对照。同理，65B 的对照组是 BF16 LoRA，从这张表无法得出它与 65B 全量微调等效。

### 到哪里找全量微调基线

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 7 · Super-NaturalInstructions，T5 的 ROUGE-L，越高越好，节选">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=17">附录表 7 · Super-NaturalInstructions，T5 的 ROUGE-L，越高越好，节选 ↗</a></caption>
    <thead><tr><th scope="col">训练方式</th><th scope="col">80M</th><th scope="col">250M</th><th scope="col">780M</th><th scope="col">3B</th><th scope="col">11B</th></tr></thead>
    <tbody>
      <tr><th scope="row">原表 BF16</th><td>40.1</td><td>42.1</td><td>48.0</td><td>54.3</td><td>62.0</td></tr>
      <tr><th scope="row">BF16 复跑</th><td>40.0</td><td>42.2</td><td>47.3</td><td>54.9</td><td>—</td></tr>
      <tr><th scope="row">LoRA BF16</th><td>40.5</td><td>42.6</td><td>47.1</td><td>55.4</td><td>60.7</td></tr>
      <tr><th scope="row">QLoRA FP4</th><td>40.3</td><td>42.4</td><td>47.5</td><td>55.6</td><td>60.9</td></tr>
      <tr><th scope="row">QLoRA NF4 + DQ</th><td>40.4</td><td>42.7</td><td>47.7</td><td>55.3</td><td>60.9</td></tr>
    </tbody>
  </table>
</div>

这组任务要求按自然语言指令生成文本，ROUGE-L 依据预测和参考答案的最长公共子序列评价重合程度。3B 上，NF4 相对原 BF16 高 1.0 分，相对 BF16 复跑只高 0.4 分，相对 BF16 LoRA 低 0.1 分。替换参照行同时改变了所回答的问题。11B 没有列出 BF16 复跑值，不能补作零分。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定模型、训练样本顺序、适配器位置与秩，先比较 BF16、仅 NF4、NF4 加双重量化。再只切换分页，按序列长度分组记录峰值显存、每步尾延迟和主机传输量。本文复核了存储开销和表格算术，没有重跑训练。</p>
