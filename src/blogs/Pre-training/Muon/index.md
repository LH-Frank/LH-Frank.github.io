---
layout: post
title: "Muon｜为什么优化器要知道权重矩阵的形状？"
description: "比较更新方向和步幅，理解 Qwen3.8-Next 为什么保留一部分 AdamW。"
topic: Pre-training
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/pre-training/muon/
---

<div id="study" class="reading-point"></div>

## 同样的学习率，不同的更新幅度

若一个动量矩阵有很强的主方向，直接沿它更新可能让其他方向变化很小。Muon 对矩阵动量作近似正交化，可把它理解为保留主要的左右方向，同时压平非零奇异值之间的尺度差异。实际训练用 Newton–Schulz 迭代近似这个过程，避免每步做完整奇异值分解。

<div id="mechanism" class="reading-point"></div>

## 从动量矩阵到不同形状的更新

{% include paper-figure.html id="muon-algorithm-1" %}

对于 m×n 的满秩矩阵，若正交化后所有非零奇异值都是 1，平方和就是 min(m,n)。除以元素总数再开方，每个元素的均方根约为 1/√max(m,n)。所以相同学习率下，不同形状的投影仍可能得到不同步幅。

分布式实现先在分片上累积动量，再凑齐矩阵进行 Newton–Schulz 迭代，最后只取本地权重需要的更新。若在各分片上独立做矩阵变换，通常得不到完整矩阵变换后的对应部分。

**为什么预训练与微调要分开检查。** 预训练决定了微调开始时的参数位置，微调优化器决定从这个位置再往哪里走。如果同时把两个阶段都换掉，最后的分差既可能来自更好的起点，也可能来自后续更新更适合这一起点。

<div id="comparison" class="reading-point"></div>

## 为什么分别消融权重衰减和缩放

{% include paper-figure.html id="muon-fig-2" %}

图 2 单独比较有无权重衰减。表 1 再用两种方式修正不同形状矩阵的更新幅度。直接调更新范数和按形状调学习率瞄准的是同一个尺度问题。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · Muon 更新尺度消融，训练与验证损失 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.16982v1#page=6">表 1 · Muon 更新尺度消融，训练与验证损失 ↓ ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">训练损失</th><th scope="col">验证损失</th></tr></thead>
    <tbody>
      <tr><th scope="row">未修正基线</th><td>2.734</td><td>2.812</td></tr>
      <tr><th scope="row">规范更新幅度</th><td>2.720</td><td>2.789</td></tr>
      <tr><th scope="row">按形状调学习率</th><td>2.721</td><td>2.789</td></tr>
    </tbody>
  </table>
</div>

两个方案的验证损失在展示精度下都降低 0.023。再换成 AdamW 对照，表 4 的 Moonlight-A 和 Moonlight 都训练了 1.2T 词元，检验更换优化方案后下游任务是否一起改善。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · Moonlight-A 与 Moonlight，分差据原表复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.16982v1#page=8">表 4 · Moonlight-A 与 Moonlight，分差据原表复算 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">AdamW</th><th scope="col">Muon</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">HumanEval</th><td>29.3</td><td>37.2</td><td>+7.9</td></tr>
      <tr><th scope="row">MBPP</th><td>49.2</td><td>52.9</td><td>+3.7</td></tr>
      <tr><th scope="row">GSM8K</th><td>43.8</td><td>45.0</td><td>+1.2</td></tr>
      <tr><th scope="row">BBH</th><td>45.3</td><td>43.2</td><td>−2.1</td></tr>
    </tbody>
  </table>
</div>

两项代码生成的通过率和 GSM8K 的数学得分都提高，BBH 综合推理却低了 2.1 分。优化器的跨任务变化和更新尺度消融回答不同问题，训练吞吐还需计入矩阵迭代与通信。

### 只在监督微调时改用 Muon 会怎样

表 6 让两个 1.2T 词元检查点分别用两种优化器在同一份 Tulu-3 指令混合数据上微调两轮。MMLU 为零样本思维链精确匹配，HumanEval 与 MBPP 看一次生成通过测试的比例，GSM8K 是五示例答案精确匹配。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · 预训练与监督微调交叉对照，任务得分（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.16982v1#page=10">表 6 · 预训练与监督微调交叉对照，任务得分（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">预训练</th><th scope="col">微调</th><th scope="col">MMLU</th><th scope="col">HumanEval</th><th scope="col">MBPP</th><th scope="col">GSM8K</th></tr></thead>
    <tbody>
      <tr><th scope="row">AdamW</th><td>AdamW</td><td>52.0</td><td>53.1</td><td>55.2</td><td>64.6</td></tr>
      <tr><th scope="row">AdamW</th><td>Muon</td><td>55.3</td><td>53.7</td><td>55.5</td><td>62.1</td></tr>
      <tr><th scope="row">Muon</th><td>AdamW</td><td>50.2</td><td>52.4</td><td>55.2</td><td>64.9</td></tr>
      <tr><th scope="row">Muon</th><td>Muon</td><td>55.7</td><td>57.3</td><td>55.6</td><td>68.0</td></tr>
    </tbody>
  </table>
</div>

从 AdamW 预训练起步，微调换成 Muon 后 GSM8K 低 2.5 个百分点。从 Muon 起步，同样的更换反而高 3.1。两次变化相差 5.6 个百分点。这个现象值得进一步控制学习率和更新幅度复测，两个阶段的收益很难用一个固定常数相加。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　换成相同训练时长后，正交化增加的迭代成本会抵消多少收益？同时报告达到指定损失所需的词元和秒数。</p>

## Qwen3.8-Next 的例外

报告对主要线性映射采用 Muon，却把嵌入、输出头、路由器和部分低秩门控投影留给 AdamW。路由器在训练早期使用 Muon 时出现更强波动。仅靠张量是二维这一条，无法决定它该用哪种优化器。

做小规模复现时，可以按参数组记录权重和更新的均方根比值、路由负载和梯度尖峰。若先发生路由集中，之后才出现损失异常，就有理由优先检查路由器的更新策略。

---

论文原文 · [arXiv 2502.16982v1](https://arxiv.org/pdf/2502.16982v1)

相关报告 · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})
