---
layout: post
title: "技术报告 Alignment|LoRA: Low-Rank Adaptation of Large Language Models"
description: "把固定总预算和固定注入位置分成两次比较，沿着一组小矩阵核算梯度、权重合并和推理延迟。"
archive_title: "LoRA｜同样 1,800 万个参数，该加大秩还是多改几种投影？"
topic: Alignment
lang: zh-CN
date: 2026-12-29 00:00:00 +0800
permalink: /blogs/alignment/lora/
---

Edward J. Hu 等 · [ICLR 2022，微软研究院记录](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/) · [作者预印本 v2](https://arxiv.org/abs/2106.09685v2) · [本文所用 PDF](https://arxiv.org/pdf/2106.09685v2) · [作者代码](https://github.com/microsoft/LoRA)

## Summary

在 GPT-3 的 96 层注意力里，每层都给查询矩阵一个秩 8 的更新，WikiSQL 验证准确率为 70.4%。总参数预算保持不变，查询和值矩阵各分秩 4，准确率达到 73.7%。**决定改动哪些投影，和决定每个投影给多高的秩，是两个问题。**

这是 ICLR 2022 论文，按社区影响力选读。微软的公开实现截至 2026 年 12 月 29 日约有 1.4 万个 GitHub 星标。图号、表号和数值按 2021 年 10 月 16 日的作者预印本 v2。

## 领域问题

假设有一套共享语言模型，十个业务各要保留自己的参数。全量微调要管理十份大权重。串行插入小网络可以少存参数，但又多出推理操作。能否让每个任务只存一小份改动，并在确定要服务哪个任务后，把它合回原有的线性层？

<div id="study" class="reading-point"></div>

## 研究动机

设原来的矩阵 W 有 d 行、k 列。一次更新即使改动了矩阵的每个元素，更新方向仍可能很少。两个非零向量的外积就能得到一张每个元素都改变、秩只有 1 的更新矩阵。LoRA 将这个限制施加在任务带来的差值上，原来的 W 可以保留完整的秩。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="lora-fig-1" %}

**降维与回投。** 对列向量 x，输出为 `Wx + (α/r) B(Ax)`。A 的大小为 r × k，B 为 d × r，训练量从 dk 变成 r(d+k)。例如 d = k = 4,096，r = 8，一块矩阵有 16,777,216 个权重，支路只训练 65,536 个，占 0.390625%。基座仍要参与前向和传回输入梯度，所以这个比例不能换算成整机显存比例。

**为什么第一步只让一侧动起来。** 第 4.1 节用高斯随机数初始化 A，把 B 置零，初始输出与冻结模型相同。记上游梯度为 g，缩放为 s。对 B 的梯度为 `s g(Ax)ᵀ`，对 A 的梯度为 `s Bᵀg xᵀ`。第一步 B 可以获得非零梯度。如果两边都置零，两条梯度都会变成零。

取 A = [1, −1]，x = [3, 1]ᵀ，g = [1, 2]ᵀ，s = 1，初始 B 是二行零向量。此时 Ax = 2，B 的梯度为 [2, 4]ᵀ，A 的梯度为 [0, 0]。用步长 0.1 做一次普通梯度下降，B 变成 [−0.2, −0.4]ᵀ。再输入同一个 x，更新项就是 [−0.4, −0.8]ᵀ。这是便于验算的例子，论文训练使用的优化器另有设置。

**合并与任务切换。** 固定一项任务、关闭训练时的随机操作后，可以预先计算 `W′ = W + sBA`。合并后的前向只需一次原尺寸乘法。若同一批请求使用不同任务的 A、B，就得另算分支或事先给任务分组。这种动态服务并未在下方的合并延迟实验中测量。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 固定参数预算，换注意力投影

Q 影响每个位置寻找什么，K 参与被匹配，V 提供被加权的内容，O 将多头结果投回残差流。表 5 对所有 96 层使用相同分配。WikiSQL 比较生成 SQL 的逻辑形式，MultiNLI 判断前提与假设的蕴含、矛盾或中立关系。两列都是验证准确率，越高越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · GPT-3 175B，同为约 18M 个可训练参数，验证准确率 %">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2106.09685v2#page=10">表 5 · GPT-3 175B，同为约 18M 个可训练参数，验证准确率 % ↗</a></caption>
    <thead><tr><th scope="col">投影</th><th scope="col">每块秩</th><th scope="col">WikiSQL</th><th scope="col">MultiNLI</th></tr></thead>
    <tbody>
      <tr><th scope="row">Q</th><td>8</td><td>70.4</td><td>91.0</td></tr>
      <tr><th scope="row">K</th><td>8</td><td>70.0</td><td>90.8</td></tr>
      <tr><th scope="row">V</th><td>8</td><td>73.0</td><td>91.0</td></tr>
      <tr><th scope="row">O</th><td>8</td><td>73.2</td><td>91.3</td></tr>
      <tr><th scope="row">Q、K</th><td>4</td><td>71.4</td><td>91.3</td></tr>
      <tr><th scope="row">Q、V</th><td>4</td><td>73.7</td><td>91.3</td></tr>
      <tr><th scope="row">Q、K、V、O</th><td>2</td><td>73.7</td><td>91.7</td></tr>
    </tbody>
  </table>
</div>

从 Q 单独更新到 Q、V 分摊，WikiSQL 多 3.3 个百分点。再看同为每块秩 4 的 Q、K 与 Q、V，二者的 MultiNLI 一样，WikiSQL 相差 2.3 个百分点。分散预算是否有用，取决于分到了哪个位置。表 5 的四投影组合在 WikiSQL 持平，MultiNLI 还多出 0.4 个百分点，原文强调的 Q、V 并非两列唯一最优配置。

### 固定投影，逐步增加预算

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · GPT-3 175B，沿行增加秩也会增加训练参数，验证准确率 %">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2106.09685v2#page=10">表 6 · GPT-3 175B，沿行增加秩也会增加训练参数，验证准确率 % ↗</a></caption>
    <thead><tr><th scope="col">基准与投影</th><th scope="col">r = 1</th><th scope="col">r = 2</th><th scope="col">r = 4</th><th scope="col">r = 8</th><th scope="col">r = 64</th></tr></thead>
    <tbody>
      <tr><th scope="row">WikiSQL，Q</th><td>68.8</td><td>69.6</td><td>70.5</td><td>70.4</td><td>70.0</td></tr>
      <tr><th scope="row">WikiSQL，Q、V</th><td>73.4</td><td>73.3</td><td>73.7</td><td>73.8</td><td>73.5</td></tr>
      <tr><th scope="row">MultiNLI，Q</th><td>90.7</td><td>90.9</td><td>91.1</td><td>90.7</td><td>90.7</td></tr>
      <tr><th scope="row">MultiNLI，Q、V</th><td>91.3</td><td>91.4</td><td>91.3</td><td>91.6</td><td>91.4</td></tr>
    </tbody>
  </table>
</div>

只看 Q、V，WikiSQL 从秩 1 到 64 多 0.1 个百分点，小于作者报告的典型跨种子标准差约 0.5 个百分点。两项任务足以说明这里没有单调增长的证据。它们无法给出跨语言迁移或者新模态适配所需的统一秩。表 5 和表 6 各自保留原数，例如 Q、秩 8 在 MultiNLI 上分别印为 91.0 和 90.7。

### 把全量微调放回对照组

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · GPT-3 175B，M 为百万参数，前两项为验证准确率 %，最后一列取 SAMSum 的 ROUGE-L">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2106.09685v2#page=8">表 4 · GPT-3 175B，M 为百万参数，前两项为验证准确率 %，最后一列取 SAMSum 的 ROUGE-L ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">训练参数 M</th><th scope="col">WikiSQL</th><th scope="col">MNLI-m</th><th scope="col">ROUGE-L</th></tr></thead>
    <tbody>
      <tr><th scope="row">全量微调</th><td>175,255.8</td><td>73.8</td><td>89.5</td><td>44.5</td></tr>
      <tr><th scope="row">BitFit</th><td>14.2</td><td>71.3</td><td>91.0</td><td>43.5</td></tr>
      <tr><th scope="row">Adapter H</th><td>40.1</td><td>73.2</td><td>91.5</td><td>45.1</td></tr>
      <tr><th scope="row">LoRA</th><td>4.7</td><td>73.4</td><td>91.7</td><td>45.9</td></tr>
      <tr><th scope="row">LoRA</th><td>37.7</td><td>74.0</td><td>91.6</td><td>45.1</td></tr>
    </tbody>
  </table>
</div>

BitFit 主要调偏置，Adapter H 添加串行模块，SAMSum 用对话摘要与参考文本的最长公共子序列衡量重合度，越高越好。4.7M 这一行的摘要分高于 37.7M，WikiSQL 的顺序相反。这些行帮助估算可接受的存储与质量折中，没有固定可训练参数量。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · GPT-2 medium，Quadro RTX8000，100 次单次前向的平均毫秒数，越小越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2106.09685v2#page=4">表 1 · GPT-2 medium，Quadro RTX8000，100 次单次前向的平均毫秒数，越小越好 ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">批量 32，长 512</th><th scope="col">批量 16，长 256</th><th scope="col">批量 1，长 128</th></tr></thead>
    <tbody>
      <tr><th scope="row">全量微调或合并 LoRA</th><td>1449.4 ± 0.8</td><td>338.0 ± 0.6</td><td>19.8 ± 2.7</td></tr>
      <tr><th scope="row">Adapter L</th><td>1482.0 ± 1.0</td><td>354.8 ± 0.5</td><td>23.9 ± 2.1</td></tr>
      <tr><th scope="row">Adapter H</th><td>1492.2 ± 1.0</td><td>366.3 ± 0.5</td><td>25.8 ± 2.2</td></tr>
    </tbody>
  </table>
</div>

短输入单请求下，Adapter H 多出 6.0 毫秒，按均值约 30.3%。左边的大批量长序列相对差约 3.0%。测的是 GPT-2 单次前向，不能把这些数套给 GPT-3 或当前的多租户解码服务。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同显卡上比较合并单任务、未合并单任务和同批混合八个任务。固定输入输出长度，分别报告首词延迟、逐词耗时、适配器切换成本和峰值显存。本文用小矩阵检查了梯度与合并等式，未运行论文模型。</p>

如果冻结权重本身就放不进显存，再看 [QLoRA 如何存放基座](/blogs/alignment/qlora/)。两个秩 8 的实际案例分别把支路加在[因子模型的全部线性层](/technical-reports/factorllm-1-0/)和[语音编码器的四种注意力投影](/blogs/multimodal/sherryomni/)。
