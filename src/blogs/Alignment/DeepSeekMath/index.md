---
layout: post
title: "DeepSeekMath｜GRPO 为什么要给同一道题采样多次？"
description: "用一组有对有错的答案解释相对优势，以及全对、全错和奖励噪声的影响。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/deepseekmath/
---

<div id="study" class="reading-point"></div>

## 同一道题可以提供自己的基线

对一道题采四份答案，验证器给出 1、1、0、0。均值为 0.5，按总体标准差归一化时，两份正确答案的相对优势为 +1，另两份为 −1。若四份全对或全错，减去均值后都为零，这部分组内信号消失。全错题也许很重要，但需要更好的起点或更有区分度的反馈。

<div id="mechanism" class="reading-point"></div>

## 从价值预测换成同题比较

{% include paper-figure.html id="deepseekmath-fig-4" %}

GRPO 用同一问题下的相对表现代替单独训练的大型价值模型作为基线。策略更新仍要处理采样策略与当前策略的概率比、裁剪以及相对参考策略的约束。省去价值网络之后，同题多次生成和判分依然占用算力。

**同一道题有两种参照。** 奖励先在组内比较，决定哪些轨迹值得增加概率。更新时再把每一步新策略给出的概率和采样它的旧策略相比，限制一次更新的幅度。参考模型则给出另一项约束，防止多轮更新后整体分布偏离过远。旧策略会随采样刷新，参考策略起的是长期约束作用。

**反馈给哪一步。** 只判最后答案时，碰巧猜对的一条轨迹里，错误推导也会分到正向信号。如果按推导步骤判分，可以只把当前及后续步骤的奖励传给相应位置，但又要承担中间步骤误判的代价。

<div id="comparison" class="reading-point"></div>

## 为什么先看基础训练，再看强化学习

### 先学代码会不会改变数学成绩

在解释 7B 模型的强化学习收益之前，先看更小的 DeepSeek-LLM 1.3B。表 6 给了相同的 550B 词元总量，其中数学数据都是 150B。没有工具时用少样本思维链，使用 Python 时让模型写程序解题。分数是答对比例。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · 1.3B 继续预训练，准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2402.03300v3#page=16">表 6 · 1.3B 继续预训练，准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">训练顺序</th><th scope="col">GSM8K</th><th scope="col">MATH</th><th scope="col">GSM8K + Python</th><th scope="col">MATH + Python</th></tr></thead>
    <tbody>
      <tr><th scope="row">先通用后数学</th><td>19.1</td><td>14.4</td><td>14.3</td><td>6.7</td></tr>
      <tr><th scope="row">先代码后数学</th><td>21.9</td><td>15.3</td><td>17.4</td><td>9.4</td></tr>
      <tr><th scope="row">代码与数学混合</th><td>17.6</td><td>12.1</td><td>19.7</td><td>13.5</td></tr>
    </tbody>
  </table>
</div>

前两行改变前 400B 词元的来源，后两行固定代码和数学总量、改变顺序。混合训练比先代码后数学在无工具 MATH 上低 3.2 个百分点，允许 Python 时却高 4.1 个百分点。把答题协议换掉，哪种数据安排更有效的判断也跟着反转。

### 从相同指令模型起步，再看组内强化学习

DeepSeekMath 同时研究数学语料收集、继续预训练、指令训练和强化学习。要估计最后一步的变化，先从同一 7B 指令起点出发，固定无工具思维链设置，比较单次回答的准确率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 思维链、无工具，变化单位为百分点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2402.03300v3#page=12">表 5 · 思维链、无工具，变化单位为百分点 ↗</a></caption>
    <thead><tr><th scope="col">数学任务</th><th scope="col">Instruct</th><th scope="col">RL</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">GSM8K</th><td>82.9%</td><td>88.2%</td><td>+5.3</td></tr>
      <tr><th scope="row">MATH</th><td>46.8%</td><td>51.7%</td><td>+4.9</td></tr>
      <tr><th scope="row">MGSM 中文</th><td>73.2%</td><td>79.6%</td><td>+6.4</td></tr>
      <tr><th scope="row">CMATH</th><td>84.6%</td><td>88.8%</td><td>+4.2</td></tr>
    </tbody>
  </table>
</div>

MGSM 中文增加 6.4 个百分点，高于 MATH 的 4.9。强化学习使用英文数学题，中文结果提示了迁移的可能。要排除题目难度和翻译的影响，还需对照同一道题的中英文版本。这张表也缺少同预算 PPO 对照，无法单独量出 GRPO 的贡献。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　同题全对或全错时，组内缺少排序信号。按初始通过率分层报告有奖励差异的组占比，再比较增加组大小和增加题数。</p>

## 两代 Qwen 怎么挑问题

Qwen2.5 在线阶段每题取八个回答，优先选择回答得分方差高的问题。Qwen3 推理阶段从冷启动模型尚能学会的难题中构造 3,995 个题目与验证器组合。共同点是寻找有区分力的反馈。一个实际检查是把同一回答重复交给判分器。若评分自身的波动就足以产生高方差，采更多回答只会放大奖励噪声。

---

论文原文 · [arXiv 2402.03300v3](https://arxiv.org/pdf/2402.03300v3)

相关报告 · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
