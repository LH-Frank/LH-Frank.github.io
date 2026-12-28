---
layout: post
title: "RoFormer｜绝对位置的旋转如何变成相对距离？"
description: "从二维旋转推导 RoPE，再看图像行列和视频时间为什么需要分开编码。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/roformer/
---

<div id="study" class="reading-point"></div>

## 一句文字平移后，哪些关系应保持

把整张表格前面加一段说明，会改变每个数字的绝对序号，却没有改变列名到数字之间的间距。设计位置表示时，希望模型知道先后与距离，同时保留内容本身的匹配关系。

<div id="mechanism" class="reading-point"></div>

## 将绝对位置写进旋转，把相对位置留在点积里

{% include paper-figure.html id="roformer-fig-1" %}

RoPE 将向量维度两两配对。对第 m 个查询和第 n 个键，分别旋转 mθ 和 nθ。计算内积时，左侧旋转矩阵转置相当于反向旋转，于是有

**〈R(mθ)q, R(nθ)k〉 = 〈q, R((n−m)θ)k〉**

若把 m、n 同时加 100，位置项不变。不同维度使用不同频率，较快旋转的维度对邻近变化更敏感，较慢旋转的维度提供长距离变化。内容表示仍可能因前文改变，所以不能从这个恒等式推出整段回答平移不变。

取 q 与 k 都为 (1, 0)，每一步旋转 π/2。两者相距 1 时，内积是 0，相距 2 时为 −1，相距 4 时又回到 1。单一频率会把多个距离映到同一结果。真实注意力头叠加不同频率的二维分量，若伸长窗口时压缩全部相位差，邻近位置原本容易分辨的变化也一起变小。

<div id="comparison" class="reading-point"></div>

## 为什么要同时测短句和长文本

原论文分别考察翻译、语言建模以及长文本匹配等任务。翻译能检查改变位置计算后常规序列学习是否正常，长文任务则让远距离关系有机会影响指标。若只看长文平均分，局部词序受损也可能被其他收益抵消。代数推导同样不能保证超过训练长度时的可靠性。

CAIL2019-SCM 给定一个案例和另外两个案例，模型要判断哪一个更相似。先把截断长度固定到 512，再只在 RoFormer 内放宽输入范围。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 案例相似性测试准确率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2104.09864v5#page=12">表 5 · 案例相似性测试准确率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">截断长度</th><th scope="col">准确率</th></tr></thead>
    <tbody>
      <tr><th scope="row">BERT</th><td>512</td><td>67.77%</td></tr>
      <tr><th scope="row">WoBERT</th><td>512</td><td>68.10%</td></tr>
      <tr><th scope="row">RoFormer</th><td>512</td><td>68.29%</td></tr>
      <tr><th scope="row">RoFormer</th><td>1,024</td><td>69.79%</td></tr>
    </tbody>
  </table>
</div>

固定 512，RoFormer 比 WoBERT 高 0.19 个百分点。延到 1,024 再多 1.50 个百分点，新增文本本身可能包含关键依据。如果要解释位置机制，应先排除只是看到了更多内容。

### 把输入都限制在 512，再看不同语言任务

英文实验表 2 使用 GLUE 开发集，微调最长为 512，避免一方能额外看到更长正文。MRPC 按释义识别 F1 衡量，STS-B 看模型相似度与人类打分的等级相关，SST-2 看情感分类准确率，QNLI 看句子能否回答问题。各列应各自比较。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · GLUE 开发集节选，均按原表尺度 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2104.09864v5#page=10">表 2 · GLUE 开发集节选，均按原表尺度 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">MRPC F1</th><th scope="col">STS-B 相关</th><th scope="col">SST-2 准确率</th><th scope="col">QNLI 准确率</th></tr></thead>
    <tbody>
      <tr><th scope="row">BERT</th><td>88.9</td><td>85.8</td><td>93.5</td><td>90.5</td></tr>
      <tr><th scope="row">RoFormer</th><td>89.5</td><td>87.0</td><td>90.7</td><td>88.0</td></tr>
    </tbody>
  </table>
</div>

RoFormer 在两项相似性任务上分别高 0.6 和 1.2 分，情感分类与问答推断则低 2.8 和 2.5 分。等长输入可以排除读到更多材料，却没有固定所有预训练条件。想检验相对位置的作用，还要在相同语料和学习率下只换位置编码。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保持有效证据完全落在可见窗口内，依次增加开头的无关填充，再把等量填充挪到末尾。另做一组把关键句放在第 512 个位置之后，分开测位置移动与证据截断。</p>

## 从一条轴扩到三条轴

Qwen2 末期增加 RoPE 基频，Qwen2-VL 把旋转维度分给时间、行和列，Qwen3-VL 又调整各轴的频段分布。一个简单的诊断是改变表格每行的列数，同时保留两格的垂直距离。展平序号差会改变，二维坐标差保持稳定。比较两种编码在该测试上的错误，能更直接检验空间归纳偏置。

---

论文原文 · [arXiv 2104.09864v5](https://arxiv.org/pdf/2104.09864v5)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }})
