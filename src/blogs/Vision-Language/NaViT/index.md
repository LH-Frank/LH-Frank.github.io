---
layout: post
title: "NaViT｜不同长宽比的图片怎样放进同一个批次？"
description: "从补丁打包到注意力掩码，分析动态分辨率的计算预算。"
topic: Vision-Language
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/vision-language/navit/
---

<div id="study" class="reading-point"></div>

## 统一像素形状的代价

一张横向时间轴和一张纵向票据都要送进正方形输入。裁剪会删去轴端信息，拉伸会扭曲文字，补边则让大量位置只表示空白。NaViT 将批量调度的单位从同形图片换成定长的补丁序列。

<div id="mechanism" class="reading-point"></div>

## 一个序列里怎样隔开两张图

{% include paper-figure.html id="navit-fig-2" %}

假设两张图片各有 300 和 700 个补丁，独立补齐到 700 需要 1,400 个位置。打包只需 1,000 个有效位置。要保留每张图的独立语义，注意力掩码必须阻止跨图读取，池化也要按来源分别汇总，位置从各自图像坐标计算。

## 减少空位并不自动减少所有点积

如果底层仍在完整的 1,000×1,000 矩阵上计算，掩掉跨图项只保证语义正确。能否跳过无效运算要看实际实现。另一方面，小图消耗的补丁少，在固定序列预算下有机会增加每批样本的多样性。

**打包后怎样取回各自的标签。** 注意力掩码避免图片之间串入信息，但最后仍要按图汇聚。NaViT 让池化查询只读取属于该图的补丁，输出与图像一一对应的表示。位置编码则按图内的横纵坐标给出。把短图换到包的末尾时，它自己的坐标与分类标签都应保持不变。

<div id="comparison" class="reading-point"></div>

### 在相同训练计算量下，哪些图更容易认

原论文同时研究可变分辨率和不同补丁丢弃率。表 2 报告的训练吞吐收益来自组合设置。按训练步数、按图像数量和按计算量对齐会回答三个不同问题，尤其不能把多看到的数据全部算作位置编码收益。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附表 5 · B/16，custom 预处理，分类准确率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2307.06304v1#page=23">附表 5 · B/16，custom 预处理，分类准确率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">测试集</th><th scope="col">ViT</th><th scope="col">NaViT</th><th scope="col">变化（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">ImageNet</th><td>66.4%</td><td>68.5%</td><td>+2.1</td></tr>
      <tr><th scope="row">ImageNet-A</th><td>37.3%</td><td>52.3%</td><td>+15.0</td></tr>
      <tr><th scope="row">ObjectNet</th><td>47.2%</td><td>48.4%</td><td>+1.2</td></tr>
    </tbody>
  </table>
</div>

ImageNet-A 收集易被模型错认的自然图像，ObjectNet 则主动变化视角和背景。二者都偏离常规训练分布，前者的提升却是后者的 12.5 倍。匹配训练计算量能约束资源开销，仍无法区分保留宽高比、原始目标覆盖率和分辨率各自的贡献。

### 允许更长的输入，会不会让置信度失准

附录 E 在 ImageNet-1K 上检查 B 规格模型的最高类别置信度。将预测分进 30 个区间，对每组计算平均置信度与命中率的绝对差，再按样本占比加权。若一组平均报 0.9 却只对 0.7，单组偏差就是 0.2。这个量与答对多少道题衡量的性质不同。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 同一模型改变输入序列长度，期望校准误差 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2307.06304v1#page=23">表 4 · 同一模型改变输入序列长度，期望校准误差 ↓ ↗</a></caption>
    <thead><tr><th scope="col">序列长度</th><th scope="col">128</th><th scope="col">256</th><th scope="col">384</th><th scope="col">512</th><th scope="col">768</th><th scope="col">1,024</th></tr></thead>
    <tbody>
      <tr><th scope="row">校准误差</th><td>0.047</td><td>0.046</td><td>0.048</td><td>0.047</td><td>0.046</td><td>0.045</td></tr>
    </tbody>
  </table>
</div>

最长与最短输入相差八倍，表内各档误差都在 0.045 至 0.048 之间。若打算先低分辨率分类、只把低置信度图片送去精读，这是一条有用的检查。但总体校准接近，仍可能有一类细节图片自信地答错，需要再按小目标占比分组。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把同一物体平移到边缘，交叉切换裁剪和补边。若只在边缘裁剪时出现差距，保住目标像素可能比位置编码更关键。</p>

## 如何理解 Qwen2-VL 的动态输入

Qwen2-VL 让图像尺寸决定视觉 token 数，并在视觉编码后合并相邻位置。Qwen2.5-VL 又将多数视觉层改为窗口注意力。前一项控制单图输入与语言序列，后一项降低局部交互成本。对图表数据，应按纵横比和最小字符高度分组，观察固定预算下究竟是细长图受益还是所有图都受益。

---

论文原文 · [arXiv 2307.06304v1](https://arxiv.org/pdf/2307.06304v1)

相关报告 · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }})
