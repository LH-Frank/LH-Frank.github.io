---
layout: post
title: "技术报告 Base Model|Dory2.0 4B: A Looped Language Model That Teaches Itself"
description: "从状态门和两种进度信号出发，用固定深度与混合深度的交叉实验解释循环次数为何不能随意增加。"
archive_title: "Dory｜第二轮怎么知道自己该收尾了？"
topic: Base Model
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/base-model/dory-loop-state/
---

Faisal Ladhak、Shantanu Acharya 等，NVIDIA · [Dory2.0 v1](https://arxiv.org/pdf/2612.47240v1) · [模型总览](/technical-reports/dory-2-4b/)

## Summary

Dory 的第二轮在两轮请求中已经到达终点，在四轮请求中却只走了一半。如果共享层只知道“这是第二轮”，两次计算拿到的进度提示完全相同。Dory 把当前进度和总预算分开输入，还让每个词元控制自己接受多少修改。

## 领域问题

在网络中多走一遍，参数量不动，输入分布却变了。第一遍处理刚编码的词元，第二遍读上一遍的结果。一个只学过单遍的块能否连续工作，在验证损失上就能检查。

<div id="study" class="reading-point"></div>

## 研究动机

两个常见的极端做法是每次都覆盖旧状态，或将新输出全部加进去。前者可能擦除已有表示，后者在共享块内部已有残差时可能再次叠加原有分量。Dory 先让共享块提出下一个状态，再学习两次状态之间应当走多远。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dory2-fig-2" %}

**入口。** 14 层输入块得到 h，把初态设为 h。每轮先求 u = s + h，s 为旧状态。第一轮输入 2h，后续轮先对 u 做 RMSNorm 和条件缩放、平移，再加一份按通道缩放的 h。这里重新注入的输入固定，更新的是 s。

**循环条件。** 对第 i 轮和总轮数 k，构造 i/k 和 k/4。分别做正弦特征编码，映射成 256 维条件。在两轮请求的第二轮得到 (1, 0.5)，在四轮请求的第二轮得到 (0.5, 1)。预算由调用时指定，两项都可在读入具体词元前算好。

{% include paper-figure.html id="dory2-fig-3" %}

**共享块内部。** 每个混合器之前调整归一化输出，再用一对低秩投影和由进度控制的 256 个分量修正它。经过 GDP、全注意力或 MLP 后，先按进度缩放，再做层内残差相加。共享块的输出记作 r。GDP 沿时间方向保存的矩阵用于读取前文，外层状态 s 沿深度方向更新，两个维度各有自己的状态。

**出口。** 按[式 2 和第 6 页](https://arxiv.org/pdf/2612.47240v1#page=6)，先算 β = sigmoid(Wu+b) × softplus(γ)，再乘以本轮出口因子得到步长 a。逐通道写回 s + a × (r − s)。假定 s = 2、r = 6、β = 0.5，同一个门在两种假定的出口因子 0.25 和 1 下，分别得到 2.5 和 4。这是手算示例。步长中还有可学习尺度，单看 sigmoid 不能保证写回值处在两个端点之间。

**从单轮接着训练。** 条件头一开始全为零。首轮出口另加常数 1，之后各轮另加 0。因此即使额外执行三遍共享块，开始时也不改变第一次写回的状态。这个设计保留了原有单轮函数，却仍要付出计算成本。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="elastic-latent-recurrence-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Elastic Latent Recurrence 图 4b 节选 · GPT-0.5B 在 300B 词元上训练，验证损失 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.12582v1#page=11">Elastic Latent Recurrence 图 4b 节选 · GPT-0.5B 在 300B 词元上训练，验证损失 ↓ ↗</a></caption>
    <thead><tr><th scope="col">训练深度</th><th scope="col">测一轮</th><th scope="col">测两轮</th><th scope="col">测四轮</th><th scope="col">测五轮</th></tr></thead>
    <tbody>
      <tr><th scope="row">固定一轮</th><td>1.660</td><td>1.870</td><td>3.494</td><td>4.242</td></tr>
      <tr><th scope="row">固定两轮</th><td>2.381</td><td>1.631</td><td>1.869</td><td>2.116</td></tr>
      <tr><th scope="row">固定四轮</th><td>3.682</td><td>2.375</td><td>1.619</td><td>1.642</td></tr>
      <tr><th scope="row">固定五轮</th><td>4.107</td><td>2.795</td><td>1.791</td><td>1.603</td></tr>
      <tr><th scope="row">混合一至五轮</th><td>1.683</td><td>1.639</td><td>1.628</td><td>1.627</td></tr>
    </tbody>
  </table>
</div>

这组独立研究在较小的稠密 Transformer 上做交叉测试。固定一轮训练的模型直接跑五轮，损失增加 2.582。混合训练在匹配深度时仍输给对应的专用模型，例如五轮差 0.024。它换来的是同一权重在不同预算下都能工作。图 4a 另将依赖输入的门换成只看通道的步长，后者在各轮的损失高约 0.006 至 0.007。该实验默认省略输入再注入，不能用这个差值量化 Dory 的进度条件。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Dory2.0 表 2 · 固定基础模型，只改推理轮数，百分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=8">Dory2.0 表 2 · 固定基础模型，只改推理轮数，百分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">基准和计分</th><th scope="col">一轮</th><th scope="col">二轮</th><th scope="col">三轮</th><th scope="col">四轮</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMLU-Pro，5 样例推理后精确匹配</th><td>45.6</td><td>53.9</td><td>57.5</td><td>58.5</td></tr>
      <tr><th scope="row">GSM8K，8 样例数学验证</th><td>77.3</td><td>88.1</td><td>89.6</td><td>90.8</td></tr>
      <tr><th scope="row">MATH-500，4 样例数学验证</th><td>61.4</td><td>70.6</td><td>68.8</td><td>71.4</td></tr>
      <tr><th scope="row">HumanEval，零样例 pass@1</th><td>58.9</td><td>69.9</td><td>71.0</td><td>71.7</td></tr>
      <tr><th scope="row">MBPP-Sanitized，3 样例 pass@1</th><td>62.4</td><td>71.1</td><td>70.9</td><td>71.9</td></tr>
    </tbody>
  </table>
</div>

两套数学题分别侧重小学应用题和更复杂的解题，验证器核查答案。两套编程题用 32 个样本估计单个程序通过测试的概率。MATH-500 从二轮到三轮跌 1.8 个百分点，四轮才超过二轮。与上表合起来看，混合训练支持换预算，具体题集逐轮上升仍要实测。

<div id="open-question" class="reading-point"></div>

[Piccolo-1.5](/technical-reports/piccolo-1-5/) 的 27B 发布模型把第二遍更新系数固定为 0.375。若要判断 Dory 是否需要逐词元调节，应保持共享层、数据和总层调用量一致，分别只给固定步长、通道步长、词元步长和完整进度条件，比较四档验证损失。这组匹配实验尚未执行。
