---
layout: post
title: "Sparse Upcycling｜如何让一份稠密权重长出多个专家？"
description: "从复制、路由分化到部分重置，区分启动成本和最终训练成本。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/sparse-upcycling/
---

<div id="study" class="reading-point"></div>

## 已经训练好的前馈层值多少钱

在稠密模型上继续训练，所有 token 使用同一组前馈参数。改成 MoE 可以扩大总容量，但如果把新专家全部随机初始化，会突然失去一部分已经学到的变换。Sparse Upcycling 的问题是，给定已有检查点和剩余预算，怎样扩容才划算。

<div id="mechanism" class="reading-point"></div>

## 如何用已有参数初始化稀疏层

{% include paper-figure.html id="sparse-upcycling-fig-1" %}

做法是保留注意力等共享部分，把选中的前馈层复制成多个专家，再让路由器把不同 token 分给它们。若所有专家初始完全相同且输出权重归一化，第一次组合可以接近旧前馈层。随后看到的样本和梯度不同，各专家才逐渐分化。

注意力和其余稠密层沿用已有表示，路由器需要重新学习分派。若几个专家一开始完全相同，即便选中不同分支，输出也可能接近。后续能否分化要看各自接收到哪些样本以及训练持续多久。

复制初始化还要考虑路由权重的和。假定两个专家一开始都输出向量 v，混合权重为 0.3 和 0.7，结果仍是 v。若一个专家因为容量限制被丢弃，剩下的权重又没有重新归一化，输出就会缩小。验证模型转换时，先用同一批输入比较扩容前后的逐层输出，比只检查参数复制成功更有用。

<div id="comparison" class="reading-point"></div>

## 为什么必须比较继续训练旧模型

若仅与从零训练 MoE 相比，已有权重本身就是优势。原论文还让稠密检查点在追加预算下继续训练，并比较不同扩容时点。附录 B.5 的初始化实验发现，预算有限时随机专家落后于复制初始化，预算增大后差距可以消失。附录 B.9 则显示，为了让专家不同而加入过大噪声会损害效果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="ViT-B/16 · ImageNet 10-shot 提高至少 1 个百分点，时间相对原检查点复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2212.05055v2#page=2">ViT-B/16 · ImageNet 10-shot 提高至少 1 个百分点，时间相对原检查点复算 ↗</a></caption>
    <thead><tr><th scope="col">方案</th><th scope="col">追加时间</th><th scope="col">累计时间</th></tr></thead>
    <tbody>
      <tr><th scope="row">稠密续训</th><td>58%</td><td>158%</td></tr>
      <tr><th scope="row">稀疏扩容</th><td>13%</td><td>113%</td></tr>
    </tbody>
  </table>
</div>

ImageNet 10-shot 用少量标注样本检验视觉特征能否迁移。若已有检查点，只比较追加时间，13 / 58 约为 22%。若把最初训练也计入，节省比例降至 (158 − 113) / 158 ≈ 28.5%。分母决定这组结果能回答哪一种预算问题。

### 从头训练和中途扩容，究竟给了几轮预算

附表 2 另用 L/32 视觉模型。稠密检查点先训练 7 轮，再比较追加训练方案。Expert Choice 让专家挑词元，C 是容量因子。Top-K 让词元挑专家，K 是选择数。验证集 Prec@1 看首选类别，ImageNet 10-shot 看少量标注下的迁移。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · L/32，轮数按已有训练和本次实验分别计，得分（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2212.05055v2#page=18">表 2 · L/32，轮数按已有训练和本次实验分别计，得分（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">训练方案</th><th scope="col">已有轮数</th><th scope="col">本次轮数</th><th scope="col">验证 Prec@1</th><th scope="col">ImageNet 10-shot</th></tr></thead>
    <tbody>
      <tr><th scope="row">稠密续训</th><td>7</td><td>7</td><td>49.60</td><td>73.59</td></tr>
      <tr><th scope="row">扩容，专家选择 C=2</th><td>7</td><td>7</td><td>52.80</td><td>74.83</td></tr>
      <tr><th scope="row">扩容，Top-K=2</th><td>7</td><td>7</td><td>52.88</td><td>74.91</td></tr>
      <tr><th scope="row">专家选择 C=2，从头训练</th><td>0</td><td>7</td><td>51.28</td><td>74.01</td></tr>
      <tr><th scope="row">专家选择 C=2，从头训练</th><td>0</td><td>14</td><td>55.46</td><td>75.75</td></tr>
    </tbody>
  </table>
</div>

已有检查点时，专家选择扩容相对从头训 7 轮多 0.82 个百分点的少样本准确率。把前期训练也计入，从头训 14 轮的结果反而比扩容高 0.92 个百分点。两种算法的单步时间不同，同轮数也不完全等于同一用时。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　从更早和更晚的检查点分别开始，画出达到同一准确率的累计设备小时。何时扩容最划算可能取决于已经学会的内容。</p>

## Qwen2 改变了初始化单位

Qwen2-57B-A14B 的细粒度专家比原前馈层窄。团队沿中间维打乱并切分副本，再对每个专家随机重置一半参数。这比完整复制多了两种变化。检验其价值时应固定路由器和激活宽度，分别比较直接切分、打乱切分及额外重置。除了最终损失，还应记录刚转换时的性能跌幅与恢复到原水平所需的 token 数。

---

论文原文 · [arXiv 2212.05055v2](https://arxiv.org/pdf/2212.05055v2)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }})
