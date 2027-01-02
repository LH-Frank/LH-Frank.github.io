---
layout: post
title: "技术报告 Base Model|Densely Connected Convolutional Networks"
description: "读 CVPR 2017 最佳论文，手算 121 层的通道变化，再用 C10+、C100+ 和显存实验查清省下的是什么。"
archive_title: "DenseNet｜保留每一层的输出，为什么还能省参数？"
topic: Base Model
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/base-model/densenet/
---

Gao Huang、Zhuang Liu、Laurens van der Maaten、Kilian Q. Weinberger · CVPR 2017 Best Paper · [CVF 获奖名单](https://www.thecvf.com/?page_id=413) · [作者稿 v5](https://arxiv.org/pdf/1608.06993v5) · [显存实现研究](https://arxiv.org/pdf/1707.06990v1)

## Summary

同样标成 100 层、增长率 12，普通 DenseNet 有 700 万参数，DenseNet-BC 只剩 80 万。代价是 CIFAR-100 增强版的测试错误率从 20.20% 升到 22.27%。只看最小模型会错过这次交换，只看权重大小又容易低估拼接中间张量占用的显存。

## 领域问题

[ResNet](/blogs/base-model/resnet/) 把旧特征和新变化加到同一组通道中。两个数 3 和 −2 相加只剩 1，下一层只拿到这个和，无法单凭它恢复两项。DenseNet 让两个值各自保留一个位置，后续卷积可以给它们不同的权重。代价是输入通道随深度增加。

<div id="study" class="reading-point"></div>

## 研究动机

如果旧的边缘和纹理可以直接读取，每层或许只需增加少量新特征。这个设想需要两组证据。先看同样精度需要多少参数，再查后面的层究竟有没有用到早期输入。两者还要与实现搬运了多少数据分开。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="densenet-fig-1" %}

**稠密块。** 一个块内部保持空间尺寸不变。第 l 个单元接收块输入和前 l−1 个单元输出的通道拼接，用 BN、ReLU 和 3×3 卷积新增 k 个通道。若起始通道为 c，第 l 个单元要读 c + (l−1)k 个通道，块输出为 c + Lk。图 1 的 k 只有 4。块内 L 个单元连同块输入共有 L(L+1)/2 条直接连接，彼此传递已有特征，并未为每条边单独训练一套卷积。

**瓶颈 B。** 先用 1×1 卷积产生 4k 个通道，再用 3×3 卷积写出 k 个。输入宽度 m 时，直接卷积的核参数为 9mk，瓶颈用 4mk + 36k²。解不等式可知只有 m 大于 7.2k 才更省。k=32 时门槛为 230.4，第一块早期的 64 通道远低于它。瓶颈在较宽的后段才显出参数优势。

{% include paper-figure.html id="densenet-fig-2" %}

**压缩 C。** 跨块要改变分辨率。过渡层用 1×1 卷积压缩通道，再用 2×2 平均池化让长宽减半。BC 同时使用瓶颈和压缩。下面按 ImageNet 的 k=32、起始 64 通道、压缩率 0.5 展开。原图画三个块，表 1 的具体网络有四个。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · DenseNet-121 的尺寸与单元数，通道按文中规则复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1608.06993v5#page=4">表 1 · DenseNet-121 的尺寸与单元数，通道按文中规则复算 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">空间尺寸</th><th scope="col">单元数</th><th scope="col">输入</th><th scope="col">新增</th><th scope="col">拼接后</th><th scope="col">过渡后</th></tr></thead>
    <tbody>
      <tr><th scope="row">块一</th><td>56×56</td><td>6</td><td>64</td><td>192</td><td>256</td><td>128</td></tr>
      <tr><th scope="row">块二</th><td>28×28</td><td>12</td><td>128</td><td>384</td><td>512</td><td>256</td></tr>
      <tr><th scope="row">块三</th><td>14×14</td><td>24</td><td>256</td><td>768</td><td>1024</td><td>512</td></tr>
      <tr><th scope="row">块四</th><td>7×7</td><td>16</td><td>512</td><td>512</td><td>1024</td><td>全局平均</td></tr>
    </tbody>
  </table>
</div>

7×7 卷积和最大池化完成起始降采样。四块共有 58 个单元，每单元两层卷积，另加起始卷积、三层过渡卷积和最后的分类器，1 + 116 + 3 + 1 = 121。全局平均后，每张图用 1,024 个值预测一千类。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 参数最少和错误最少是两个目标

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 节选 · C10+、C100+ 为带数据增强的十类、百类测试错误率 % ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1608.06993v5#page=5">表 2 节选 · C10+、C100+ 为带数据增强的十类、百类测试错误率 % ↓ ↗</a></caption>
    <thead><tr><th scope="col">网络</th><th scope="col">层数</th><th scope="col">k</th><th scope="col">参数</th><th scope="col">C10+</th><th scope="col">C100+</th></tr></thead>
    <tbody>
      <tr><th scope="row">预激活 ResNet</th><td>1001</td><td>无</td><td>10.2M</td><td>4.62</td><td>22.71</td></tr>
      <tr><th scope="row">DenseNet</th><td>40</td><td>12</td><td>1.0M</td><td>5.24</td><td>24.42</td></tr>
      <tr><th scope="row">DenseNet</th><td>100</td><td>12</td><td>7.0M</td><td>4.10</td><td>20.20</td></tr>
      <tr><th scope="row">DenseNet-BC</th><td>100</td><td>12</td><td>0.8M</td><td>4.51</td><td>22.27</td></tr>
      <tr><th scope="row">DenseNet-BC</th><td>250</td><td>24</td><td>15.3M</td><td>3.62</td><td>17.60</td></tr>
      <tr><th scope="row">DenseNet-BC</th><td>190</td><td>40</td><td>25.6M</td><td>3.46</td><td>17.18</td></tr>
    </tbody>
  </table>
</div>

同为 100 层，BC 减掉约 88.6% 参数，C10+ 和 C100+ 分别多错 0.41 和 2.07 个百分点。BC 把 1×1 也计入深度，相同层数并不意味着新增特征的次数相同。换参照物到预激活 ResNet-1001，0.8M 的 BC 用约 7.8% 的参数，在两个数据集的点估计都略低。此处引用的是预激活版本，不宜拿原始 ResNet 的 110 层结果代替。

{% include paper-figure.html id="densenet-fig-3" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · ImageNet 验证错误率 % ↓，各列使用同一裁剪规则">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1608.06993v5#page=6">表 3 · ImageNet 验证错误率 % ↓，各列使用同一裁剪规则 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">单裁剪 top-1</th><th scope="col">十裁剪 top-1</th><th scope="col">单裁剪 top-5</th><th scope="col">十裁剪 top-5</th></tr></thead>
    <tbody>
      <tr><th scope="row">121</th><td>25.02</td><td>23.61</td><td>7.71</td><td>6.66</td></tr>
      <tr><th scope="row">169</th><td>23.80</td><td>22.08</td><td>6.85</td><td>5.92</td></tr>
      <tr><th scope="row">201</th><td>22.58</td><td>21.46</td><td>6.34</td><td>5.54</td></tr>
      <tr><th scope="row">264</th><td>22.15</td><td>20.80</td><td>6.12</td><td>5.29</td></tr>
    </tbody>
  </table>
</div>

Top-1 看首选是否错误，top-5 看真类是否落在前五之外。201 加到 264 层，单裁剪 top-1 降 0.43 个百分点。只给 201 层换成十裁剪就降 1.12，但要处理更多视图。图 3 统一单裁剪，约 20M 参数的 DenseNet-201 和超过 40M 的 ResNet-101 验证表现接近。右图横轴换成运算量，两张图都未测设备延迟。

### 早期特征被用了多少

{% include paper-figure.html id="densenet-fig-5" %}

作者取在 C10+ 上训练的 40 层、k=12 网络，把接收层卷积核按输入来源分组，用权重绝对值之和除以输入特征图数量。沿着同一列看，远处的早期层也有非零权重。这个统计量没有乘输入激活，归一化也会改变数值尺度。它能定位值得干预的连边，无法直接给出删去它会损失多少准确率。

### 显存为什么仍然紧张

第一块的六个输入宽度为 64、96、128、160、192、224，总计 864。若每个拼接结果都单独保存，第二块十二个输入宽度合计 3,648。一般式是 Lc + kL(L−1)/2。这里累加的是同一空间位置被复制的通道数，比较字节时还要乘空间面积、批量和精度。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Pleiss 等图 4、图 5 及正文 · DenseNet-BC，k=12。内存和耗时使用不同深度">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1707.06990v1#page=6">Pleiss 等图 4、图 5 及正文 · DenseNet-BC，k=12。内存和耗时使用不同深度 ↗</a></caption>
    <thead><tr><th scope="col">观察量</th><th scope="col">条件</th><th scope="col">共享存储后的结果</th></tr></thead>
    <tbody>
      <tr><th scope="row">训练内存</th><td>LuaTorch，160 层，对照朴素实现</td><td>约为原来的 22%</td></tr>
      <tr><th scope="row">每批时间</th><td>LuaTorch，100 层，Maxwell Titan-X</td><td>额外约 15%</td></tr>
      <tr><th scope="row">每批时间</th><td>PyTorch，100 层，Maxwell Titan-X</td><td>额外约 20%</td></tr>
    </tbody>
  </table>
</div>

后续[实现论文](https://arxiv.org/pdf/1707.06990v1#page=6)让拼接和归一化复用存储，在反向传播需要时再算中间结果。PyTorch 在当时已共享梯度存储，不能直接套用 LuaTorch 的 22%。这组结果说明张量保留策略会改变训练成本，具体倍率只适用于原文的实现和硬件。

<div id="open-question" class="reading-point"></div>

**待验证。** 固定训练好的模型，逐组遮掉来自早期层的特征，再用等量的近邻层通道作对照。记录 C10+ 的错误率变化，并在同一硬件上单独测朴素拼接与重计算的峰值显存和吞吐。前一组回答特征是否有用，后一组回答保存它的代价。
