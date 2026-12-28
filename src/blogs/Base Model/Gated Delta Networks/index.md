---
layout: post
title: "Gated DeltaNet 如何改写一条记忆，又保留其他线索？"
date: 2026-12-13 00:00:00 +0800
topic: Base Model
lang: zh-CN
description: "把整体遗忘和定向纠错分开，理解线性注意力为什么需要两种更新。"
permalink: /blogs/base-model/gated-deltanet/
---

<div id="study" class="reading-point"></div>

## 同一张表里有两种过期信息

设模型已经读到「甲公司收入 80，乙公司收入 60」。接下来可能出现两句话。「甲公司更正为 90」要求只修改甲的值。「以下切换至下一财年」则意味着整张旧表都可能失效。若历史被压进一个固定大小的矩阵，这两种操作对写入规则提出了不同要求。

线性注意力用状态大小换取长序列处理效率。代价在于，写入新内容时无法总是回到原文逐条核对。若把 90 直接累加到旧记忆上，下次读甲时可能混入 80。若把整个状态衰减，乙的记录也会变弱。

<div id="mechanism" class="reading-point"></div>

## 先遗忘，再根据读出的误差写入

{% include paper-figure.html id="gated-deltanet-fig-1" %}

把一个头的状态记作 S。先用衰减门得到旧状态的保留部分 A，再用当前键 k 读出预测值 A k。简化的更新为

**S′ = A + β (v − A k) kᵀ**

其中 v 是目标值，β 控制纠错幅度。若 k 是单位向量且 β 为 1，更新后再读 k 就能得到 v。对于另一个键 q，纠错项对读数的影响正比于 kᵀq。这解释了方法的优势和边界。键彼此正交时可以精确隔离，键非常相近时更新仍会互相干扰。

把它写成一个两步更新。若 A k = 2、目标值为 6、β = 0.5，并把键归一化，本次校正只补回一半差值，再读原键得到 4。若另一键与它的内积是 0.3，就会额外接收 0.6。衰减门控制此前记录整体留下多少，校正项再决定沿当前键修补多少。

<div id="comparison" class="reading-point"></div>

## 为什么论文同时考检索和长度外推

[Gated Delta Networks](https://arxiv.org/abs/2412.06464) 将兼具两种更新的模型与 Mamba2、DeltaNet 等基线比较。检索题直接考察写进去的值能否读回。长度外推把干扰写入次数推到训练范围之外。语言建模损失则检验为检索设计的规则能否服务普通文本。作者还测试混合架构，因为单个状态的容量限制不会随更新规则一起消失。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 1.3B，4K 长度的 S-NIAH 单线索检索准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2412.06464v3#page=5">表 2 · 1.3B，4K 长度的 S-NIAH 单线索检索准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">口令</th><th scope="col">数字</th><th scope="col">UUID</th></tr></thead>
    <tbody>
      <tr><th scope="row">DeltaNet</th><td>99.0</td><td>18.6</td><td>22.4</td></tr>
      <tr><th scope="row">Mamba2</th><td>65.4</td><td>56.2</td><td>4.6</td></tr>
      <tr><th scope="row">Gated DeltaNet</th><td>91.4</td><td>92.2</td><td>27.6</td></tr>
    </tbody>
  </table>
</div>

4K 单线索检索考查能否原样找回目标。数字上组合方法比两个基线都高，口令却输给 DeltaNet 7.6 个百分点。UUID 的绝对正确率仍低。把三类字符串合在一起会掩盖记忆容量和精确复制的区别。

单线索只要求取回一个值。即便找到旧值，也不一定知道它已被更正。开头的财报例子还要多次写入同一个键，正好检验更新式里减去旧预测的作用。

### 真实文档里哪类任务还要直接回看

表 5 在 LongBench 的 14 个任务上比较递归模型与混合模型。H1 加入 2K 滑窗注意力，H2 在此基础上也使用 Mamba2。Qasper 需要根据研究论文回答问题，HotpotQA 需要跨材料推理，RepoBench-P 测试仓库上下文中的代码补全。各任务采用原评测的得分，不能把均分当成统一命中率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · LongBench，节选三个分项和原表均分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2412.06464v3#page=9">表 5 · LongBench，节选三个分项和原表均分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">Qasper</th><th scope="col">HotpotQA</th><th scope="col">RepoBench-P</th><th scope="col">14 项均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">DeltaNet</th><td>10.8</td><td>10.9</td><td>20.3</td><td>13.6</td></tr>
      <tr><th scope="row">Gated DeltaNet</th><td>14.0</td><td>13.7</td><td>22.1</td><td>16.6</td></tr>
      <tr><th scope="row">混合 H1</th><td>12.3</td><td>12.6</td><td>19.2</td><td>17.8</td></tr>
      <tr><th scope="row">混合 H2</th><td>13.0</td><td>12.7</td><td>22.1</td><td>18.4</td></tr>
    </tbody>
  </table>
</div>

H1 的总分提高 1.2，这三个分项却全都下降。原表的 TREC 从 30.0 升到 33.5，SAMSum 从 23.0 升到 26.8。若应用只关心代码补全，应直接比较对应列。换成混合设计也同时改变了各层组成，无法由均值算出某一层窗口的独立收益。

[Qwen 4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 中每四层有三层 Gated DeltaNet。第四层 QSA 提供直接回看的路径。原论文的混合实验使用了滑窗注意力等组件，无法据此断言 3∶1 对 Qwen 4 最优。

<div id="open-question" class="reading-point"></div>

## 可追加的实验（未执行）

固定文本长度，分别增加同一键的更正次数和不同键的数量。每次同时问最后一次更正的值与未更正公司的值。前者下降指向旧值残留，后者下降提示旁路干扰。再记录键向量相似度，检验误差是否真的随键重叠增加。

---

[论文原文](https://arxiv.org/pdf/2412.06464) · [Qwen 4 技术解读]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }})

延伸阅读 · [Qwen Sparse Attention 怎样学会挑出关键片段？]({{ '/blogs/base-model/qwen-sparse-attention/' | relative_url }})
