---
layout: page
title: "Qwen2｜7T 数据、分组注意力与两轮偏好优化"
permalink: /technical-reports/qwen2/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2407.10671v4](https://arxiv.org/pdf/2407.10671v4)

<div id="study" class="reading-point"></div>

同样叫 Qwen2，7B 与 57B-A14B 的训练起点和每步计算都不同。读表 1 时，我先看每层要缓存多少历史，再看每个 token 会经过哪些参数，最后才看总参数量。这三个问题分别决定长文档的缓存压力、计算量和权重容量。

<div id="mechanism" class="reading-point"></div>

## 先算一次 KV 缓存

{% include paper-figure.html id="gqa-fig-2" caption="GQA 原论文用 MHA、GQA 与 MQA 比较共享方式。下面把中间结构代入 Qwen2-7B 的具体头数计算容量。" %}

7B 的 28 层各有 28 个查询头，但只有 4 个键值头，每头 128 维。七个查询头共享一份 K、V。假设单序列、BF16、全长保留，单位 token 缓存为 28 × 4 × 128 × 2（K 和 V）× 2 字节，即 56 KiB。在 32,768 个位置上约为 **1.75 GiB**。若保留 28 个 KV 头，同口径需要 12.25 GiB。这是由配置推算的缓存容量，未包含权重和运行时工作区。

共享 K、V 仍允许不同查询头读取不同位置。它省下的是历史表示的副本。至于模型能否理解超过训练长度的相对位置，报告另用了 RoPE 基频调整、YaRN 和双分块注意力。

## 旧权重怎样变成新专家

{% include paper-figure.html id="sparse-upcycling-fig-1" caption="这是稀疏扩展原论文中的初始化思路。Qwen2 还要把复制的前馈层进一步拆分并重置部分权重。" %}

57B-A14B 在每层保留 8 个共享专家，从 64 个路由专家中再选 8 个。直接复制完整前馈层会产生大量初始功能相同的专家。第 2.2.2 节给出的处理顺序是复制稠密前馈层，沿中间维打乱并切分，再随机重置每个细粒度专家一半的参数。保留的部分提供起点，重置的部分允许分化。若要证明一半是合适比例，还需要同预算比较不同重置率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 及第 3.1 节 · 同系列训练词元量和数据起点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2407.10671v4#page=5">表 1 及第 3.1 节 · 同系列训练词元量和数据起点 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">表 1 的训练量</th><th scope="col">阅读时要注意</th></tr></thead>
    <tbody>
      <tr><th scope="row">0.5B</th><td>12T</td><td>使用放宽筛选阈值的数据</td></tr>
      <tr><th scope="row">1.5B、7B、72B</th><td>各 7T</td><td>大模型采用筛选更严的版本</td></tr>
      <tr><th scope="row">57B-A14B</th><td>4.5T</td><td>在已有稠密权重上追加训练</td></tr>
    </tbody>
  </table>
</div>

第 3.1 节提到，放宽阈值扩到 12T 后未见明显改善。数据质量与数量一起变了，不能从中确定 7T 是最优训练量。下一代扩到 18T 时，筛选和配比也一起改变了。

第 3.1 节还提到，团队用缩小的模型比较不同来源的混合比例。它与 DoReMi 的共同出发点是先用小模型试错，报告没有说采用了 DoReMi 的权重更新公式。

## 两次 DPO，样本从哪里来

超过 50 万条指令样本先做两轮监督微调。离线阶段用预先收集的优劣回答对。在线阶段则从当前模型反复采样，让奖励模型挑出最优和最差回答，再用 DPO 更新。两步都在比较回答，后一步会看到模型刚学会的行为。在线合并优化器用于缓和偏好优化造成的能力损失。

<div id="comparison" class="reading-point"></div>

## 用短窗口做负对照

预训练末期从 4K 扩到 32K，RoPE 基频从一万调到一百万。先用单条检索检查能否读到不同位置，再在长文本任务中检验读到后能否答对。

{% include paper-figure.html id="qwen2-fig-1" %}

表 12 把默认推理和 YaRN 加 DCA 放在同一模型上比较。32K 以内两组行为一致，可作负对照。LV-Eval 测长文本问答，NeedleBench 另测插入的线索能否被取回与使用。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 12 · Qwen2-7B-Instruct，分差按原表复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2407.10671v4#page=17">表 12 · Qwen2-7B-Instruct，分差按原表复算 ↗</a></caption>
    <thead><tr><th scope="col">基准与长度</th><th scope="col">默认</th><th scope="col">YaRN + DCA</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">LV-Eval 32K</th><td>46.93</td><td>46.93</td><td>0</td></tr>
      <tr><th scope="row">LV-Eval 64K</th><td>28.03</td><td>42.14</td><td>+14.11</td></tr>
      <tr><th scope="row">LV-Eval 128K</th><td>11.01</td><td>36.64</td><td>+25.63</td></tr>
      <tr><th scope="row">NeedleBench 128K</th><td>38.77</td><td>66.32</td><td>+27.55</td></tr>
    </tbody>
  </table>
</div>

联合外推在 128K 的 LV-Eval 上多 25.63 分，仍低于同模型 32K 的 46.93。缓存够放全部位置，只说明容量允许。要分辨距离和干扰的影响，可先做同题、同证据、只增加干扰段落的配对测试。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在显存充足的同一设备上分别开启 YaRN、DCA 和两者，观察各长度下的首词等待与答案得分是否一起改善。</p>

## 相关论文笔记

[GQA]({{ '/blogs/base-model/gqa/' | relative_url }}) · [RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }}) · [Sparse Upcycling]({{ '/blogs/base-model/sparse-upcycling/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }}) · [Online Merging Optimizers]({{ '/blogs/alignment/online-merging-optimizers/' | relative_url }}) · [GLU Variants]({{ '/blogs/base-model/glu-variants/' | relative_url }}) · [RMSNorm]({{ '/blogs/base-model/rmsnorm/' | relative_url }}) · [YaRN]({{ '/blogs/long-context/yarn/' | relative_url }}) · [Dual Chunk Attention]({{ '/blogs/long-context/dual-chunk-attention/' | relative_url }}) · [DoReMi]({{ '/blogs/pre-training/doremi/' | relative_url }})

同系列阅读 · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
