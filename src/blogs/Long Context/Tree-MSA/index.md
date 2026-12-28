---
layout: post
title: "技术报告 Long Context|Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention"
archive_title: "Tree-MSA｜多条训练轨迹怎样共用一段前缀"
description: "跟踪两条分支的可见范围与梯度，核对 MiniMax 在训练回放、单步更新和索引器上测到的提速。"
topic: Long Context
lang: zh-CN
date: 2026-12-16 00:00:00 +0800
permalink: /blogs/long-context/tree-msa/
---

Zihang Ma、Yudong Pan 等 · [arXiv:2612.16864v1](https://arxiv.org/abs/2612.16864v1) · 2026-12-10 · [原文 PDF](https://arxiv.org/pdf/2612.16864)

MiniMax · 第 3 至 6 节、图 7 和图 10 · [MiniMax-M4 报告解读](/technical-reports/minimax-m4/)

## Summary

一个编程助手试了两种修复办法。两次尝试都从同一份长日志开始，末尾的操作和结果不同。训练时可以只处理一遍共同的日志，但两次尝试各自得到的反馈都要保留。Tree-MSA 将这件事分为两步，先让每条分支看到原来的历史，再把共享位置上的预测结果按原始调用取回，逐条计算损失。

## 领域问题

在多轮任务里，上一轮的输出会成为下一轮输入的一部分。如果新序列完整保留旧序列，就能在一条长序列中标出各轮需要监督的位置。实际系统还会重新分词、删掉早先的图片、压缩工具结果或重试。改动即使只在末尾，也可能打破完整前缀关系。

MiniMax 稀疏注意力的索引器会扫描可见历史，选出得分最高的若干 KV 块，再由主注意力读取。把两条重叠的序列分开训练，重复的前缀也要重复扫描。将两条分支简单接起来，排在后面的分支又能读到前一个分支的结果。

<div id="study" class="reading-point"></div>

## 研究动机

{% include paper-figure.html id="tree-msa-fig-1" %}

假设每个字母代表一个完整的块。两条调用分别是 A、B、C、D 和 A、B、E。共享以后只存 A、B、C、D、E。此时 E 在物理存储里排第五，在调用里却排第三。

| 查询 | 可见块，当前块内仍按因果顺序读取 | 逻辑块序号 |
| --- | --- | ---: |
| B | A、B | 2 |
| D | A、B、C、D | 4 |
| E | A、B、E | 3 |

如果索引器先在五块中选前两块，再把无权访问的 C、D 删除，它们也许已经挤掉了 A、B。分支可见性要在选择之前生效，位置编码也要采用原路径的位置。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="tree-msa-fig-2" %}

第 3.1 节逐个匹配输入 token、预测目标和图像输入，再退回最近的完整 KV 块边界。即使输入文字相同，若最后一个位置预测的下一个 token 已经不同，也得提前分开。这样每条路径保留独立训练时的分块方式。

第 3.2 节为每次调用记录逻辑位置和物理位置的映射。共享前向计算产生一份目标负对数概率，各次调用仍使用自己的优势、采样概率、参考概率和损失权重。反向传播时，来自多次读取的梯度在共享位置相加，分支后续查询传给祖先键和值的梯度也会累积。

{% include paper-figure.html id="tree-msa-fig-6" %}

下面用一个二分类例子单独检验梯度相加。设正确类别的概率是 0.8，两个调用在这个位置的损失权重为 1 和 3。为便于检查，只保留加权负对数似然。以正确类别的 logit 为变量，另一类 logit 为零。

| 计算方式 | 损失 | 对 logit 的导数 |
| --- | ---: | ---: |
| 分别计算后相加 | 0.892574 | −0.8 |
| 共用一次预测，分别计入权重 | 0.892574 | −0.8 |
| 去重后只留第一条监督 | 0.223144 | −0.2 |

在 logit 为 ln(4) 处，以 0.00001 为步长做中心差分，得到表中的导数。这个小检查只覆盖损失汇合，完整的强化学习目标可能是非线性的，需要先按每条调用各自计算。论文证明的数学等价还依赖可见历史、位置和稀疏选块一致。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="tree-msa-fig-3" %}

显存限制每行能放多少块，超出容量就要复制部分祖先。第 3.3 节先放总块数最大的子树。表 1 在上下文管理导致的分叉上，优先放最深路径平均复制 47K 个 token，优先放最大子树只复制 14K。重新分词导致的分叉上，两种顺序都复制 40K。后者通常有一条又长又大的主路径，排序规则很少产生分歧。

加速还取决于计时从哪里开始。论文有三组容易混淆的结果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7、图 10 与第 7 节 · 三种加速比的计时范围">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.16864v1#page=11">图 7、图 10 与第 7 节 · 三种加速比的计时范围 ↗</a></caption>
    <thead><tr><th scope="col">报告位置</th><th scope="col">计时对象</th><th scope="col">加速比</th></tr></thead>
    <tbody>
      <tr><th scope="row">图 7，M3.1，192K</th><td>同轨迹回放前 90 步</td><td>约 1.31×</td></tr>
      <tr><th scope="row">图 10，512K</th><td>本地索引器前向</td><td>3.09×</td></tr>
      <tr><th scope="row">第 7 节，M4，512K 至 1M</th><td>后训练单步</td><td>1.4 至 2.5×</td></tr>
    </tbody>
  </table>
</div>

图 7 的基线保留完整前缀合并。对同一批已保存轨迹，前 90 步的总时间由 11,366 秒降至 8,703 秒。图 10 使用真实分支布局、合成的查询与键，在并行度 64 下对比路径展开方案，只计本地索引器。

把图 7 的两段时间各除以 90，完整前缀合并基线平均每步 126.29 秒，Tree MSA 为 96.70 秒，省约 29.6 秒。这一项已经包含完整前缀共享的收益，新增节省来自进一步复用。图 10 只计本地索引，索引占总时间越少，整步加速越难接近 3.09 倍。

图 7 的奖励曲线来自两次独立的端到端训练，计时来自相同轨迹的回放。后者排除了生成轨迹的时间，也避免了模型刚好生成了更短回答造成的混淆。90 步训练时间减少约 23.43%。假设原来训练只占整个流程的一半，其他环节不变，总时间只能减少约 11.7%。估算自己的节省量，先测这两个阶段分别用了多久。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　同一批树按共享深度分桶，同时记录稀疏索引、通信和反向耗时。在哪种分叉形状下，构树成本会超过节省？</p>

推理时读取旧 KV 的成本另见 [MFlashKV](/blogs/long-context/mflashkv/)。这里的树解决的是训练一批已有分支时，哪些计算可以复用。
