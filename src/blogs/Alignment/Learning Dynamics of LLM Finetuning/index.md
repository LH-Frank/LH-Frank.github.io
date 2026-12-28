---
layout: post
title: "技术报告 Alignment|Learning Dynamics of LLM Finetuning"
archive_title: "微调动力学｜DPO 偏好拉开了，首选答案的概率去哪了？"
description: "ICLR 2025 杰出论文。用三分类算例检查负梯度，再看先学两种答案的实验为何在第四轮占优。"
topic: Alignment
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/alignment/learning-dynamics-llm-finetuning/
---

Yi Ren、Danica J. Sutherland · [ICLR 2025 Outstanding Paper](https://blog.iclr.cc/2025/04/22/announcing-the-outstanding-paper-awards-at-iclr-2025/) · [会议版 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/afe1aa79e5eea7955f553c61a307273e-Paper-Conference.pdf)

## Summary

假设首选答案的概率从 19% 降到约 11.4%，被拒答案从 1% 降到约 0.18%。两者的概率比从 19 拉大到约 62。排序更有把握了，首选答案却更难被采到。这组数来自下文的三分类演算。

论文把一个常见的训练困惑变成了可检查的问题。只记录首选与被拒答案的差距，会漏掉第三种去向。**模型原本最偏爱的输出可能拿走了大部分概率。**

## 领域问题

[直接偏好优化](/blogs/alignment/direct-preference-optimization/)比较两条答案相对参考模型的对数概率差。固定参考模型时，只要被拒答案掉得更快，这个差就可能增大。实际产品生成时，用户却不会把标准答案和一个反例都附在问题后面，让模型只在这两条里选。

<div id="study" class="reading-point"></div>

## 研究动机

若模型把概率分给首选回答的多种合理改写，标准答案的概率降低也未必有害。若概率集中到某些原本常见的词上，重复表达就可能加重。作者因此在训练过程中额外跟踪改写、无关回答和逐位置最高概率词元。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 一次更新要穿过三层关系

{% include paper-figure.html id="learning-dynamics-llm-finetuning-fig-1" caption="原论文用 MNIST 分开展示单步和累积影响。下面的三分类例子只演算其中一个局部变化，语言模型的长期走势还需要另做比较。" %}

第 3 节用一阶近似分解一步参数更新。训练样本上的损失决定各输出受到的推力。训练样本和观察样本对共享参数的梯度有多一致，决定这股影响传过去多少。最后，观察样本上所有词元的分数要一起归一化，才能得到单个词元的对数概率。两个样本在文字上相似，并不保证它们的参数梯度完全一致。

### 只留下负向更新，看看概率去了哪里

设三个类别依次是原本最常见的答案、首选答案、被拒答案。初始概率 p 为 (0.80, 0.19, 0.01)，取分数 z = log p。只做一步降低第三类对数概率的更新，步长为 1，直接更新分数。

```python
import numpy as np

p = np.array([0.80, 0.19, 0.01])
z = np.log(p) + p - np.array([0., 0., 1.])
q = np.exp(z) / np.exp(z).sum()
print(q, q[1] / q[2])
```

复算得到 (0.88407, 0.11409, 0.00185)，首选与被拒的比值为 61.83。第二类自己的分数上升了 0.19，但第一类上升了 0.80。归一化后，第二类仍然丢掉概率。

这一步只演示第 3.3 节讨论的负向作用。完整 DPO 还会主动提高首选答案的相对得分，序列中不同位置的前缀也不同。附录 E 在逻辑回归下分析的性质，不能直接当作整段文本生成的定理。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 最高概率的词变得更确定，回答也更好吗

{% include paper-figure.html id="learning-dynamics-llm-finetuning-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 9 页图 4 后的数值 · 八轮中的对数似然，越接近零表示各步所选词元的条件概率乘积越大">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.iclr.cc/paper_files/paper/2025/file/afe1aa79e5eea7955f553c61a307273e-Paper-Conference.pdf#page=9">第 9 页图 4 后的数值 · 八轮中的对数似然，越接近零表示各步所选词元的条件概率乘积越大 ↗</a></caption>
    <thead><tr><th scope="col">训练与计分对象</th><th scope="col">起始</th><th scope="col">第 8 轮</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">监督微调，首选答案</th><td>约 −130</td><td>约 −90</td><td>+40</td></tr>
      <tr><th scope="row">DPO，给定首选前缀的最高概率词</th><td>约 −113</td><td>约 −63</td><td>+50</td></tr>
    </tbody>
  </table>
</div>

注意第二行的取法。每一步都给模型首选答案的真实前缀，再取当前位置概率最大的词元。把这些词元拼起来，后一个词看到的前缀可能并非前一个词的实际输出。对数似然多增加的 10 不能算成 DPO 相对监督微调的质量收益，因为两行连计分的词都不同。最后一格的黑线上升，能说明在给定前缀时概率越来越集中，生成回答能否赢得偏好比较要看下面的实验。

### 为什么作者在监督阶段也教被拒答案

{% include paper-figure.html id="learning-dynamics-llm-finetuning-fig-5" %}

图 5 和附录 F.3 用 Qwen1.5-1.8B，从 Anthropic-HH 训练集抽 5,000 例。基线在监督阶段只学首选答案，扩展组还学同题的被拒答案。两组都做两轮监督微调，之后沿用相同的 DPO 设置。动机是先把被拒答案移出极低概率区域，再观察负向更新的影响。

表 1 给出扩展组相对基线的胜率，裁判型号取自附录第 40 页。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 与附录 F.3 · 扩展组相对基线的胜率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.iclr.cc/paper_files/paper/2025/file/afe1aa79e5eea7955f553c61a307273e-Paper-Conference.pdf#page=40">表 1 与附录 F.3 · 扩展组相对基线的胜率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">DPO 轮数</th><th scope="col">GPT-3.5 Turbo</th><th scope="col">Claude 3 Haiku</th></tr></thead>
    <tbody>
      <tr><th scope="row">0</th><td>47.29%</td><td>46.79%</td></tr>
      <tr><th scope="row">2</th><td>65.18%</td><td>51.51%</td></tr>
      <tr><th scope="row">4</th><td>69.28%</td><td>60.45%</td></tr>
      <tr><th scope="row">6</th><td>66.67%</td><td>54.32%</td></tr>
    </tbody>
  </table>
</div>

两位裁判都在第四轮给出最高胜率，但第二轮相差 13.67 个百分点。第四轮到第六轮，GPT-3.5 Turbo 给出的胜率下降 2.61 个百分点，Claude 3 Haiku 估计的降幅却是 6.13 个点。即便最优轮数相同，对继续训练的代价仍有分歧。

附录从 Anthropic-HH 测试集抽了 1,000 个问题，排除了退化回答，实际比较数少于 1,000。剔除退化样本会漏掉一部分训练代价，胜率也看不出首选序列的绝对概率是否上升。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同问题上把首选、拒绝和第三类高频续写的对数概率与自由生成结果配对，检查训练后期胜率下滑集中在哪种概率迁移。</p>

我会补一组总训练词元相同、只增加首选回答改写的对照，并同时报告所有问题上的退化率和有效回答之间的胜率。这样才能分开额外训练量、答案多样性和被拒答案起始概率的作用。本文运行了上面的 NumPy 算例，未复训模型。
