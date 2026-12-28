---
layout: post
title: "Matryoshka 表示学习｜截短向量之后，为什么还能检索？"
description: "把向量前缀当成多个训练目标，分析索引容量、召回率和重排成本。"
topic: Retrieval
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/retrieval/matryoshka-representation-learning/
---

<div id="study" class="reading-point"></div>

## 任意截断为什么危险

普通嵌入模型只在完整向量上学习相似度。对所有向量做相同的正交旋转，完整向量内积不变，前 128 个维度表达的内容却可能完全不同。因此完整检索质量高，并不能保证前缀有用。

<div id="mechanism" class="reading-point"></div>

## 让每个前缀都有自己的训练信号

{% include paper-figure.html id="matryoshka-representation-learning-fig-1" %}

Matryoshka Representation Learning 对多个嵌套前缀分别施加任务损失。前 64 维既要独立承担任务，也参与 128 维及更长表示的学习。后续维度能补充细节。该目标鼓励短前缀可用，并不要求每一维都按重要性严格排序。

**为什么训练 64 维也能改变长向量。** 假定损失只在 64、128、256 三档求和。第 40 维从三档分类头都收到梯度，第 100 维只收到后两档，第 200 维只收到最后一档。梯度可能同向也可能冲突，所以这种结构提供了多尺度监督，却没有规定每一维的贡献必须随编号降低。

<div id="comparison" class="reading-point"></div>

## 为什么和独立小模型比较

如果只胜过随机截断，仍可能不如直接训练一个短向量模型。论文在 ImageNet-1K 上固定 ResNet50 和 64 维表示，比较独立训练的 FF、共享分类器参数的 MRL-E 与为前缀分别训练分类头的 MRL。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 2、8 · 64 维，单位为 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2205.13147v4#page=21">附录表 2、8 · 64 维，单位为 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">1-NN</th><th scope="col">mAP@10</th></tr></thead>
    <tbody>
      <tr><th scope="row">FF</th><td>69.41</td><td>63.26</td></tr>
      <tr><th scope="row">MRL-E</th><td>69.61</td><td>63.84</td></tr>
      <tr><th scope="row">MRL</th><td>70.17</td><td>64.69</td></tr>
    </tbody>
  </table>
</div>

相对专门训练的 FF，MRL 最近邻分类准确率高 0.76 个百分点，前十名平均精度高 1.43 个百分点。前者只检查最近的结果是否同类，后者还奖励相关结果排在前面。到 2,048 维，两种方法的最近邻准确率分别为 70.97% 和 71.21%。短前缀的优势未延伸到全部维度，视觉结果也不能直接预测中文检索。

### 压缩 32 倍能不能快 32 倍

附表 19 记录在 ImageNet-1K 全部 5 万个查询上完成近邻搜索的墙钟时间。精确 L2 会扫描候选，HNSW32 按图索引近似搜索。先在同一列改变维度，再在同一行改变索引，就能分开这两项收益。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附表 19 · 5 万个查询的总检索秒数 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2205.13147v4#page=31">附表 19 · 5 万个查询的总检索秒数 ↓ ↗</a></caption>
    <thead><tr><th scope="col">维数</th><th scope="col">精确 L2</th><th scope="col">HNSW32</th></tr></thead>
    <tbody>
      <tr><th scope="row">64</th><td>0.66</td><td>0.24</td></tr>
      <tr><th scope="row">128</th><td>0.86</td><td>0.32</td></tr>
      <tr><th scope="row">512</th><td>2.17</td><td>0.68</td></tr>
      <tr><th scope="row">2,048</th><td>7.31</td><td>2.05</td></tr>
    </tbody>
  </table>
</div>

2,048 维缩到 64 维，精确搜索约快 11.1 倍，图搜索约快 8.5 倍。向量缩短了 32 倍，但访问索引、选择候选与维护近邻集合仍需时间。把两秒多除以查询数也只能得到这次整批运行的摊销成本，无法估计在线请求的尾延迟。

## Qwen3 Embedding 的部署算例

以 8B 默认 4,096 维为例，100 万条 FP16 文档向量仅数据部分约 8.19 GB。缩至 512 维约为 1.02 GB，不含图索引、文档或元数据。若另外保留全维向量供精排，磁盘占用还要加回去。

比较时对每个前缀单独归一化，先测精确近邻下的召回，再用相同近似索引策略复测。这样能区分短表示丢失的信息与索引近似造成的损失。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　先检查短向量召回的候选是否覆盖全维近邻。再把被筛掉的正确结果强制放回，固定候选数重排。若精度随之恢复，优先改第一阶段的维度或召回数量。</p>

---

论文原文 · [arXiv 2205.13147v4](https://arxiv.org/pdf/2205.13147v4)

相关报告 · [Qwen3-Embedding]({{ '/technical-reports/qwen3-embedding/' | relative_url }})
