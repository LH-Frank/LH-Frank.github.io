---
layout: page
title: "技术报告 MiniMax|MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention"
description: "沿 40K 到 80K 的训练过程，拆开数据筛选、轨迹长度、训练与推理精度对结果的影响。"
model: MiniMax
lang: zh-CN
date: 2026-12-17 00:00:00 +0800
permalink: /technical-reports/minimax-m1/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

MiniMax · 2025-06-16 · [arXiv:2506.13585v1](https://arxiv.org/abs/2506.13585v1) · [原文 PDF](https://arxiv.org/pdf/2506.13585v1) · 2026-12-17 补录

<div id="study" class="reading-point"></div>

把输出上限从 40K 放宽到 80K，数学推理会好多少？MiniMax-M1 报告表 2 给出的 AIME 2024 平均通过率从 83.3% 升到 86.0%。但如果今天只有 40K 版本，直接把生成上限改大，你不能据此预期也能得到 2.7 个百分点。**40K 是这次训练的中间版本。** 后半程还筛过题、改过损失归一化，并继续更新权重。

<div id="mechanism" class="reading-point"></div>

## 长输入和长输出分别消耗什么

M1 从 [MiniMax-Text-01](/technical-reports/minimax-01/) 继续训练，沿用混合注意力与 MoE 架构。总参数 456B，每 token 激活 45.9B。输入上下文能到 1M，两个发布版本的思考预算为 40K 和 80K。读一百万个 token 和接着写八万个 token 对应不同的开销。后者要求模型反复根据已经生成的内容选择下一个动作。

报告图 1 右图比较生成计算量。生成长度取 100K 时，作者估算 M1 的 FLOPs 约为原版 DeepSeek-R1 的四分之一。这个位置用来比较计算量如何随长度变化。它超出了两个版本标注的思考预算，也没有把设备利用率、并发和工具耗时换算成用户等待时间。

## 同一个 token，两个概率

{% include paper-figure.html id="minimax-m1-fig-3" %}

强化学习先用推理引擎生成答案，训练时再根据同一段前缀算一遍选中 token 的概率。即便权重相同，两个概率也可能不同。图 3 把生成时的概率画在横轴，把训练时的概率画在纵轴。所有点落在对角线上才是理想状态。

作者逐层排查，发现输出头的大幅激活对精度敏感。把输出头计算提升到 FP32，图中 Pearson 相关系数从 0.987319 提高到 0.997135。两数都很高，但罕见 token 从 0.001 变成 0.002，绝对差只有千分之一，训练使用的概率比却已经翻倍。相关系数无法显示这些局部比值有多极端。

{% include paper-figure.html id="minimax-m1-eq-4-5" %}

[CISPO](/blogs/alignment/cispo/) 给这个比值设上限，保留被采到的动作对梯度的贡献。它能约束极端权重，算子误差仍需要单独查。[M4 的后训练补充材料](/technical-reports/minimax-m4/#m4-training)进一步说明，固定权重做自比较时，连正负都有的舍入误差也会在采样平均中留下方向一致的偏移。

{% include paper-figure.html id="minimax-m1-fig-2" %}

## 为什么按 8K 一次往上加

第 5 节先让 40K 模型试做候选题，过滤容易解出的样本，提高困难数学题和代码题的占比。容易产生重复模式的合成推理数据被降采样。随后按 40K、48K、56K、64K、72K、80K 分段训练。是否进入下一段，要结合生成困惑度是否趋稳，以及输出长度的第 99 百分位是否接近上限。

{% include paper-figure.html id="minimax-m1-fig-4" %}

扩窗后，失败答案比成功答案长得更快。举个简化例子，同一道题的一条成功轨迹写了 20K，另一条失败轨迹写了 60K，假设优势等幅反号。按 token 计，负优势项占四分之三，最后 40K 只有负优势项。实际梯度还取决于每个位置的概率和方向，但尾段显然缺少成功示范。

作者对重复内容提前停止生成，结合样本与 token 两种归一化，另调低梯度裁剪阈值和重要性权重上限。第 3.2 节给出的重复判据是连续 3,000 个 token 的概率均高于 0.99。它依赖生成概率，可以覆盖表面用词有变化的循环。报告没有逐项分离这些措施带来的收益。

<div id="comparison" class="reading-point"></div>

## 哪些结果随训练改变了

下表摘自表 2。AIME 为每题采样 32 次的平均通过率，LiveCodeBench 平均 16 次，不能把平均通过率读成多次尝试至少成功一次的概率。最后一列为原表分数相减。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 40K 与 80K 两个检查点和同表对照模型">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2506.13585v1#page=13">表 2 · 40K 与 80K 两个检查点和同表对照模型 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">40K</th><th scope="col">80K</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">AIME 2024</th><td>83.3</td><td>86.0</td><td>+2.7</td></tr>
      <tr><th scope="row">LiveCodeBench（2024.08 至 2025.05）</th><td>62.3</td><td>65.0</td><td>+2.7</td></tr>
      <tr><th scope="row">SWE-bench Verified</th><td>55.6</td><td>56.0</td><td>+0.4</td></tr>
      <tr><th scope="row">OpenAI-MRCR（1M）</th><td>58.6</td><td>56.2</td><td>−2.4</td></tr>
      <tr><th scope="row">TAU-bench 航空</th><td>60.0</td><td>62.0</td><td>+2.0</td></tr>
      <tr><th scope="row">TAU-bench 零售</th><td>67.8</td><td>63.5</td><td>−4.3</td></tr>
    </tbody>
  </table>
</div>

表 2 中 40K 是中间检查点。按六个任务简单平均，差值仅约 +0.18 分，却同时包含程序竞赛的提高与零售交互的下降。不同指标的等权平均只用来展示抵消效应。

### 40K 与 80K 的变化放在其他模型中怎么看

同一报告还列出了多套公开模型。DeepSeek-R1-0528 给出 64K 思考预算的参照，Qwen3-235B-A22B 对应 32K。二者的训练与推理协议都不同，适合判断跨系统的相对位置，不适合拟合输出长度的因果曲线。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 横向对照，按原表各任务得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2506.13585v1#page=13">表 2 · 横向对照，按原表各任务得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">Qwen3-235B-A22B</th><th scope="col">R1-0528</th><th scope="col">M1-40K</th><th scope="col">M1-80K</th></tr></thead>
    <tbody>
      <tr><th scope="row">AIME 2025</th><td>81.5</td><td>87.5</td><td>74.6</td><td>76.9</td></tr>
      <tr><th scope="row">ZebraLogic</th><td>80.3</td><td>95.1</td><td>80.1</td><td>86.8</td></tr>
      <tr><th scope="row">MRCR 128K</th><td>27.7</td><td>51.5</td><td>76.1</td><td>73.4</td></tr>
      <tr><th scope="row">LongBench-v2</th><td>50.1</td><td>52.1</td><td>61.0</td><td>61.5</td></tr>
    </tbody>
  </table>
</div>

在逻辑约束题 ZebraLogic 上，M1 的两个检查点差 6.7 分。在需要区分相似历史片段的 MRCR 上，80K 版低 2.7 分。LongBench-v2 则以长材料选择题计分，增加 0.5 分。输入中能准确取回什么和生成中愿意计算多久是两个不同变量。

<div id="open-question" class="reading-point"></div>

同一套工具调用评测里，两个业务方向已经出现相反变化。要回答开头的问题，可以把两个检查点各自放到相同的 40K 上限下，估算继续训练带来的变化。再固定 80K 检查点，分别用 40K 和 80K 解同一批题，记录触顶率、实际生成长度、每题成本和通过率。报告的两列还缺少这个交叉对照，本文也没有重跑。

在此基础上，[M4 的轮次惩罚](/blogs/agents/joint-length-turn-penalties/)把预算细化到工具交互。两段生成长度相近的答案，如果其中一段多等了几十次工具返回，用户实际支付的时间可能相差很远。

</div>
