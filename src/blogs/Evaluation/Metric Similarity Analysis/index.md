---
layout: post
title: "技术报告 Evaluation|Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds"
archive_title: "Metric Similarity Analysis｜同一组输入在两层网络中如何变形"
description: "NeurIPS 2026 主会最佳论文。用平面、圆柱和单轴拉伸算出三组相似度，解释高分能说明什么。"
topic: Evaluation
lang: zh-CN
date: 2026-12-16 00:00:00 +0800
permalink: /blogs/evaluation/metric-similarity-analysis/
---

[NeurIPS 2026 主会 Best Paper](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/) · 本文据作者公开的 arXiv v2 解读。

N Alex Cayco-Gajic、Arthur Pellegrino · [arXiv:2603.28764v2](https://arxiv.org/abs/2603.28764v2) · 2026-11-07 · [原文 PDF](https://arxiv.org/pdf/2603.28764)

## Summary

把一张方格纸卷成圆柱，不拉伸也不撕开。原先相隔很远的两条边在空间中靠近了，沿纸面走一个小格的长度却没变。现在换一种做法，把纸横向拉长一倍。它仍旧平整，方格却变成了长方形。

如果两层网络分别用这些形状表示同一批输入，哪一种变化应该降低相似度？Cayco-Gajic 和 Pellegrino 提出的 Metric Similarity Analysis（MSA）先比较每个输入附近各方向的相对伸缩，再对输入取平均。按这把尺度，卷曲可以得满分，单轴拉伸只能得一半。

## 领域问题

两个分类器都把平面上的样本分成五类。把它们的隐藏层激活投影到前两个主成分上，两张散点图看起来很像。现在把一个样本朝分类边界移动一点点。在两个网络里，它与附近样本的距离会按同样的方式变化吗？

将激活点云平移、旋转和统一缩放后对齐，能检查两组点在各自表示空间中是否相似。这个问题还需要知道点与点之间的映射如何变化。尤其是靠近分类边界的一小片区域，它在全局对齐误差里可能只占很小的份额。

<div id="study" class="reading-point"></div>

## 研究动机

输入相同，隐藏层宽度却可能不同。要比较一层的 128 个通道和另一层的 512 个通道，可以先找出每层分别怎样响应同一个输入变化。

设输入由两个连续量 u、v 控制，隐藏表示是 f(u,v)。对输入求导，得到两列雅可比矩阵 J。第一列描述沿 u 方向微调时激活怎样变，第二列对应 v。把两列各自的长度平方和彼此内积写进矩阵，就得到 **G = JᵀJ**，即拉回度量。无论隐藏层多宽，G 在这个例子里都是 2 × 2。

给定很小的位移 h，表示空间里对应的距离平方近似为 hᵀGh。它保留了局部的长度和角度信息，也让两层网络可以沿同一个输入方向比较。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="metric-similarity-analysis-fig-1" %}

论文定义 2.1 解广义特征值问题 G₁v = λG₂v。若两张度量矩阵都正定，最大的 λ 对应长度平方比最大的方向，最小的 λ 对应比值最小的方向。把长度平方比开方，就能写出局部相似度。

**s = √(λ最小 / λ最大)**

论文中的谱比距离是 1 − s。定义 2.3 按输入流形的体积测度平均这个距离，实际可按相应输入分布采样估计。下面三个自拟映射的局部相似度处处相同，平均后数值不变。

以平面 f(u,v) = (u,v) 为参照，令 u 在不足一圈的区间内变化，避免圆柱接缝重叠。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="定义 2.1 · 本文以平面为参照计算，两个主方向等比例伸缩时取 1">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2603.28764v2#page=4">定义 2.1 · 本文以平面为参照计算，两个主方向等比例伸缩时取 1 ↗</a></caption>
    <thead><tr><th scope="col">另一层的表示</th><th scope="col">两个主方向的长度倍率</th><th scope="col">G 对角元</th><th scope="col">局部相似度</th></tr></thead>
    <tbody>
      <tr><th scope="row">(cos u, sin u, v)</th><td>1 与 1</td><td>1、1</td><td>1</td></tr>
      <tr><th scope="row">(2u, 2v)</th><td>2 与 2</td><td>4、4</td><td>1</td></tr>
      <tr><th scope="row">(2u, v)</th><td>2 与 1</td><td>4、1</td><td>0.5</td></tr>
      <tr><th scope="row">(4u, v)</th><td>4 与 1</td><td>16、1</td><td>0.25</td></tr>
    </tbody>
  </table>
</div>

第一行的两个导数向量是 (−sin u, cos u, 0) 和 (0, 0, 1)，长度都是 1，内积为零。卷曲改变了空间里的弦长，沿纸面的小位移仍保持原长。第二行把各个方向都放大两倍，特征值的比仍然为 1。第三行只有横向放大两倍，得分降到 √(1/4)。

这也解释了一个边界情况。在一维输入曲线上只有一个正的广义特征值，它同时是最大值和最小值，谱比相似度恒为 1。若只沿着两幅图像间的一条插值线求导，这个版本的谱比无法判断哪一层沿线变化更快。相似度为 1 也不意味着两个网络对扰动的绝对敏感度相同。

下面用 NumPy 复核。对第二个度量做 Cholesky 分解，把广义特征值问题改成对称矩阵的特征值问题。最后两行将同一坐标变换同时施加到两个度量，检验换单位会不会改变结论。

```python
import numpy as np

def similarity(g, ref):
    L = np.linalg.cholesky(ref)
    x = np.linalg.solve(L, g)
    values = np.linalg.eigvalsh(np.linalg.solve(L, x.T))
    return np.sqrt(values[0] / values[-1])

I = np.eye(2)
G = np.diag([4., 1.])
assert np.isclose(similarity(4 * I, I), 1.)
assert np.isclose(similarity(G, I), 0.5)
C = np.diag([100., 1.])
assert np.isclose(similarity(C.T @ G @ C, C.T @ I @ C), 0.5)
```

<div id="comparison" class="reading-point"></div>

## 实验分析

先核对这些距离在什么变换下应该保持不变。表 1 还比较了三种作用在正定矩阵上的距离。表中的“有界”说明数值范围受控，无法单独保证实际网络之间能拉开差异。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 各列为论文列出的理论性质，按原表转置">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2603.28764v2#page=6">表 1 · 各列为论文列出的理论性质，按原表转置 ↗</a></caption>
    <thead><tr><th scope="col">比较方法</th><th scope="col">旋转不变</th><th scope="col">尺度不变</th><th scope="col">有界</th><th scope="col">内在几何</th></tr></thead>
    <tbody>
      <tr><th scope="row">MSA · 谱比</th><td>是</td><td>是</td><td>是</td><td>是</td></tr>
      <tr><th scope="row">MSA · AIRM</th><td>是</td><td>否</td><td>否</td><td>是</td></tr>
      <tr><th scope="row">MSA · Hilbert</th><td>是</td><td>是</td><td>否</td><td>是</td></tr>
      <tr><th scope="row">Procrustes</th><td>是</td><td>否</td><td>否</td><td>否</td></tr>
      <tr><th scope="row">CKA</th><td>是</td><td>是</td><td>是</td><td>否</td></tr>
      <tr><th scope="row">RSA</th><td>是</td><td>是</td><td>是</td><td>否</td></tr>
    </tbody>
  </table>
</div>

图 5 的分类任务固定二维输入和单隐层 tanh 网络，改变初始权重的方差。小方差初始化下，网络在训练中学习新的特征，作者称为 rich。大方差初始化下，表示更接近随机初值，称为 lazy。作者还换随机种子重复训练，给出了同一种训练方式内部的差异作为参照。

{% include paper-figure.html id="metric-similarity-analysis-fig-5" %}

只看 PCA 投影，两组表示轮廓相近。Procrustes 对齐给跨组网络接近满分的相似度。MSA 的跨组相似度则明显低于组内不同随机种子之间的相似度。附图 A11 和 A12 将差异定位到分类边界附近，rich 网络在那里明显改变了输入的局部几何。

圆柱的算例说明，局部相似度即使满分也允许整体弯曲。把一个线性分类器直接移到另一层，能否保住决策边界还需要单独测试。

图 6 再逐层改变训练方式、任务类别数和随机种子。这里关心的是距离能否反映实验设计中已知的分组。MSA 给出了相应层次，RSA 和 CCA 在这组实验里没有同样清楚地区分各层次。这组结果支持用 MSA 找回部分已知差异，无法据此认定低相似度的一方分类更准。

{% include paper-figure.html id="metric-similarity-analysis-fig-6" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 5、6 · 读图对照，数字为实验设置，图中未标出的准确数值不作估读">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2603.28764v2#page=6">图 5、6 · 读图对照，数字为实验设置，图中未标出的准确数值不作估读 ↗</a></caption>
    <thead><tr><th scope="col">改变哪些条件</th><th scope="col">保留什么参照</th><th scope="col">观察的量</th></tr></thead>
    <tbody>
      <tr><th scope="row">仅换随机种子</th><td>固定学习方式与任务</td><td>同组模型的相似度波动</td></tr>
      <tr><th scope="row">改初始方差</th><td>固定二维输入和分类任务</td><td>跨组 MSA 和 Procrustes 的落差</td></tr>
      <tr><th scope="row">改类别数</th><td>两类与五类分类器</td><td>是否恢复任务分组</td></tr>
      <tr><th scope="row">共享 0 至 3 个超参数</th><td>同一参考模型</td><td>度量能否按共享数排出层次</td></tr>
    </tbody>
  </table>
</div>

右下图中，多条基线在共享条件很少时相似度就已经很高。检验一种度量的分辨力时，只问同一网络和自己是否接近 1 几乎没有区分力。更严格的要求是多配对一个已知相同的因素后，数值仍能有序拉开。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在分类边界和远离边界的位置分别采样，并匹配两组方向的数值条件。相似度差距主要来自哪一组？</p>

第 4 节指出，计算这些导数需要能访问网络函数，或者用足够密的观测拟合它。手头只有零散激活快照时，直接比较点云更可行。对于图像模型，还需要说明选了哪些变化方向。如果两个方向实际只引发同一种激活变化，J 就会丢秩，G 不再正定。此时上面的计算前提已经失效，先检查最小特征值比解释一个很低的相似度更重要。
