---
layout: post
title: "技术报告 Base Model|Deep Residual Learning for Image Recognition"
description: "读 CVPR 2016 最佳论文，用相同参数量的四格对照区分优化退化、投影收益与 1202 层的过拟合。"
archive_title: "ResNet｜多加十六层，为什么连训练集都学坏了？"
topic: Base Model
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/base-model/resnet/
---

Kaiming He、Xiangyu Zhang、Shaoqing Ren、Jian Sun · CVPR 2016 Best Paper · [CVF 获奖名单](https://www.thecvf.com/?page_id=413) · [作者稿 v1](https://arxiv.org/pdf/1512.03385v1)

## Summary

在 ImageNet 上，普通卷积网络从 18 层加到 34 层，验证错误率升高 0.60 个百分点。保持卷积不变，加上无参数捷径，同样的加深操作让错误率降低 2.85 个百分点。最关键的线索来自训练集，深普通网络连见过的图片都更容易分错。

## 领域问题

如果一个 18 层网络已经能完成任务，理论上可以复制它，再让多出来的层原样传递输入。这个构造说明深网络存在一个不劣于原模型的解。优化器是否能用有限的步数找到它，是另一道题。

<div id="study" class="reading-point"></div>

## 研究动机

看到验证误差上升时，先分辨两种现象。若训练误差也升高，应先检查优化。若训练集几乎全对，测试误差却继续上升，才有理由优先查泛化。论文分别在 ImageNet 和 CIFAR-10 上给了这两幅图。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="resnet-fig-2" %}

**基本块。** 输入 x 走两条路。主路做 3×3 卷积、批归一化、ReLU，再做 3×3 卷积和批归一化。另一条路直接传递 x。对应位置逐元素相加，再做 ReLU。因此主路要拟合的是希望改变的部分 F(x)。对于上一个块经 ReLU 得到的非负输入，让 F 接近零即可近似原样传递。

**梯度经过哪里。** 在相加后的激活为正的分量上，局部导数包含恒等项和主路的导数。若相加结果为负，外侧 ReLU 仍会截断该分量。图 2 的结构保留了短路径，也保留了门控条件。

**换分辨率。** 一张 224×224 的图片经 7×7 步长 2 卷积和最大池化，进入 56×56 的第一组。34 层网络四组基本块数是 3、4、6、3。后三组开头各把长宽减半，通道从 64 依次增至 128、256、512。这时要么在捷径上按步长抽取并补零，要么做 1×1 投影。最后全局平均池化，每类输出一个分数。

{% include paper-figure.html id="resnet-fig-5" %}

**瓶颈块。** 在相同空间分辨率下，两次 64 到 64 的 3×3 卷积共有 73,728 个核权重。右侧的 256 → 64 → 64 → 256 用 1×1、3×3、1×1，只要 16,384 + 36,864 + 16,384 = 69,632 个。两者外部宽度不同。右边如果再加一个 256 到 256 的投影，单捷径就多出 65,536 个核权重。这里忽略偏置和归一化参数。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 先把深度和捷径拆开

{% include paper-figure.html id="resnet-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · ImageNet 验证集十裁剪 top-1 错误率 % ↓，残差组使用无参数方案 A">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1512.03385v1#page=5">表 2 · ImageNet 验证集十裁剪 top-1 错误率 % ↓，残差组使用无参数方案 A ↗</a></caption>
    <thead><tr><th scope="col">结构</th><th scope="col">18 层</th><th scope="col">34 层</th><th scope="col">加深后的变化（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通网络</th><td>27.94</td><td>28.54</td><td>+0.60</td></tr>
      <tr><th scope="row">残差网络</th><td>27.88</td><td>25.03</td><td>−2.85</td></tr>
      <tr><th scope="row">残差减普通</th><td>−0.06</td><td>−3.51</td><td>−3.45</td></tr>
    </tbody>
  </table>
</div>

Top-1 错误指最高分的类别猜错。先横读，再相减，得到加深效应相差 −3.45 个百分点。它和只看 34 层时的 −3.51 回答不同问题。残差组没有新增可学习参数，不能靠权重更多解释差距。图 4 中的验证曲线只用中心裁剪，表 2 用十裁剪，图用于看优化趋势，表用于算差值。图左训练误差的次序支持原文所说的退化。

### 捷径要学习投影吗

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 同一 ImageNet 十裁剪协议，错误率 % ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1512.03385v1#page=6">表 3 · 同一 ImageNet 十裁剪协议，错误率 % ↓ ↗</a></caption>
    <thead><tr><th scope="col">网络</th><th scope="col">捷径</th><th scope="col">top-1</th><th scope="col">top-5</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通 34 层</th><td>无</td><td>28.54</td><td>10.02</td></tr>
      <tr><th scope="row">34 层 A</th><td>维度变化时补零</td><td>25.03</td><td>7.76</td></tr>
      <tr><th scope="row">34 层 B</th><td>维度变化时投影</td><td>24.52</td><td>7.46</td></tr>
      <tr><th scope="row">34 层 C</th><td>全部投影</td><td>24.19</td><td>7.40</td></tr>
      <tr><th scope="row">50 层 B</th><td>瓶颈块</td><td>22.85</td><td>6.71</td></tr>
      <tr><th scope="row">101 层 B</th><td>瓶颈块</td><td>21.75</td><td>6.05</td></tr>
      <tr><th scope="row">152 层 B</th><td>瓶颈块</td><td>21.43</td><td>5.71</td></tr>
    </tbody>
  </table>
</div>

Top-5 要求正确类没有进入前五才计错。34 层从 A 到 B 再省 0.51 个 top-1 百分点，B 到 C 再省 0.33。投影带来新参数，主要差距已出现在普通网络和 A 之间。50 层开始更换块结构，无法再把差距只归给深度。常见的 3.57% 来自[表 5](https://arxiv.org/pdf/1512.03385v1#page=6)六模型集成在测试集上的 top-5 错误率，和这一列的单模型验证结果属于不同设置。

### 为什么 1202 层又变差了

{% include paper-figure.html id="resnet-fig-6" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · CIFAR-10 带增强的测试错误率 % ↓，M 为百万参数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1512.03385v1#page=7">表 6 · CIFAR-10 带增强的测试错误率 % ↓，M 为百万参数 ↗</a></caption>
    <thead><tr><th scope="col">深度</th><th scope="col">参数</th><th scope="col">测试错误率</th></tr></thead>
    <tbody>
      <tr><th scope="row">20</th><td>0.27M</td><td>8.75</td></tr>
      <tr><th scope="row">56</th><td>0.85M</td><td>6.97</td></tr>
      <tr><th scope="row">110</th><td>1.7M</td><td>最佳 6.43，五次 6.61 ± 0.16</td></tr>
      <tr><th scope="row">1202</th><td>19.4M</td><td>7.93</td></tr>
    </tbody>
  </table>
</div>

1202 层的训练错误率低于 0.1%。尽管它已经拟合训练集，测试错误率比 110 层五次均值高 1.32 个百分点。原作者将此归因于过拟合，1202 层没有给出同样的五次波动区间。图 4 和图 6 放在一起，能看出同样是“更深更差”，优先要查的问题已经变了。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7、8 · 基线 Faster R-CNN 换骨干，检测 mAP % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/1512.03385v1#page=8">表 7、8 · 基线 Faster R-CNN 换骨干，检测 mAP % ↑ ↗</a></caption>
    <thead><tr><th scope="col">骨干</th><th scope="col">VOC 2007 测试</th><th scope="col">VOC 2012 测试</th><th scope="col">COCO 验证 IoU 0.5</th><th scope="col">COCO 验证 IoU 0.5 至 0.95</th></tr></thead>
    <tbody>
      <tr><th scope="row">VGG-16</th><td>73.2</td><td>70.4</td><td>41.5</td><td>21.2</td></tr>
      <tr><th scope="row">ResNet-101</th><td>76.4</td><td>73.8</td><td>48.4</td><td>27.2</td></tr>
    </tbody>
  </table>
</div>

检测要同时猜对类别并让框和标注重叠。mAP 汇总各类别精确率与召回率曲线，COCO 最后一列还平均了多个重叠阈值。严格列从 21.2 到 27.2 是提高 6.0 个点，相对约 28.3%。这里更换整套特征骨干，验证残差网络作为检测特征的价值，不能隔离单条捷径的贡献。

<div id="open-question" class="reading-point"></div>

[DenseNet](/blogs/base-model/densenet/) 把旧特征保留在单独通道里。一个值得补做的实验是在相同训练预算下匹配两者参数量，再匹配一次峰值显存，分别记录训练和验证误差。前一个约束问权重利用率，后一个问一张卡能训练多大的模型。
