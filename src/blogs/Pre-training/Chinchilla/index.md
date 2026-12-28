---
layout: post
title: "Chinchilla｜算力固定时，应该增加参数还是多读数据？"
description: "理解等计算量曲线，以及 Qwen2.5 为什么还要预测学习率和批量。"
topic: Pre-training
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/pre-training/chinchilla/
---

<div id="study" class="reading-point"></div>

## 一个固定预算的选择

对稠密 Transformer 的粗略估计，训练计算量与参数量 N 和训练 token 数 D 的乘积近似成正比。若预算不变，参数翻倍往往意味着能读的数据接近减半。只比较训练步数相同的两款模型，会让较大模型天然获得更多计算。

<div id="mechanism" class="reading-point"></div>

## 为什么要画多条等计算量曲线

{% include paper-figure.html id="chinchilla-fig-1" %}

Chinchilla 团队训练了四百多个不同规模的模型。原文第 3 节从训练曲线、固定计算预算的切片，以及参数和数据共同决定损失的拟合模型三个角度估计最优分配。固定一档算力后，模型太小会受容量限制，太大又可能训练不足。把各档最低点连起来，才得到随预算变化的建议。

只要在一个预算下比较，大模型和小模型的胜负就可能随训练长度改变。训练曲线的下包络挑出每个预算时已经出现的最低损失，等算力切片直接找谷底，联合拟合则把参数和数据两项放进同一个损失函数。三种估计互相校验，也都依赖实际试过的规模范围。

设训练计算量近似正比于参数量 N 和词元数 D 的乘积。若预算翻四倍，参数与数据各翻倍刚好用尽预算，但把参数扩大四倍、数据保持不动也同样可行。乘积关系只画出了预算边界，沿边界找到验证损失最低处才需要实测。

<div id="comparison" class="reading-point"></div>

### 用接近的训练计算量检验分配建议

作者用约 70B 参数、1.4T token 的 Chinchilla 与约 280B 参数、300B token 的 Gopher 做大规模验证。前者的参数量约为后者四分之一，训练词元约为 4.7 倍。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6、7 · 相近训练计算量下的准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2203.15556v1#page=11">表 6、7 · 相近训练计算量下的准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">Gopher</th><th scope="col">Chinchilla</th><th scope="col">变化（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMLU，5-shot</th><td>60.0</td><td>67.6</td><td>+7.6</td></tr>
      <tr><th scope="row">LAMBADA，零样本</th><td>74.5</td><td>77.4</td><td>+2.9</td></tr>
      <tr><th scope="row">RACE-m，少样本</th><td>75.1</td><td>86.8</td><td>+11.7</td></tr>
      <tr><th scope="row">RACE-h，少样本</th><td>71.6</td><td>82.3</td><td>+10.7</td></tr>
    </tbody>
  </table>
</div>

MMLU 看多学科选择题，LAMBADA 要从长语境猜末词，RACE 按阅读材料选择答案。两档阅读理解都提高十多个百分点，末词预测只多 2.9 个百分点。每参数约 20 个 token 是这个训练点的比值，依赖语料、架构与优化目标。长期部署的推理开销也可能让小模型更有优势。

### 三种拟合方法到底同意到哪一位

表 2 把最优参数量和数据量分别写成计算预算 C 的幂，指数为 a 和 b。前者越大，新增算力越倾向投给更大的模型。下表在原文指数旁边列出一个换算，预算扩大 16 倍时，最优模型和数据各扩大多少。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 中心估计，末两列由 16 的相应次幂换算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2203.15556v1#page=8">表 2 · 中心估计，末两列由 16 的相应次幂换算 ↗</a></caption>
    <thead><tr><th scope="col">估计方法</th><th scope="col">参数指数 a</th><th scope="col">数据指数 b</th><th scope="col">参数倍数</th><th scope="col">数据倍数</th></tr></thead>
    <tbody>
      <tr><th scope="row">训练曲线最低点</th><td>0.50</td><td>0.50</td><td>4.00</td><td>4.00</td></tr>
      <tr><th scope="row">等算力切片</th><td>0.49</td><td>0.51</td><td>3.89</td><td>4.11</td></tr>
      <tr><th scope="row">参数化损失拟合</th><td>0.46</td><td>0.54</td><td>3.58</td><td>4.47</td></tr>
      <tr><th scope="row">Kaplan 等人的估计</th><td>0.73</td><td>0.27</td><td>7.57</td><td>2.11</td></tr>
    </tbody>
  </table>
</div>

三种拟合都偏向同时扩展模型和数据，但第三种更倾向增加数据。对比旧估计，即使预算相同，参数规模也可能差出近一倍。指数描述预算变化时的趋势，缺少拟合常数、数据质量与推理约束，不能据此推出所有任务都应采用固定词元比。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　若新增语料只能来自旧数据重复，保持总词元数和更新步数一致，改变重复比例。等算力最优点还会向小模型移动吗？</p>

## 用这个框架读 Qwen

Qwen2.5 第 3.2 节先估计不同模型和数据规模的学习率与批量，再比较预测损失。Qwen3 推理预训练阶段又调整了语料与学习率。把几个发布型号直接画成规模曲线会把这些差异混进去。对于 MoE，激活参数影响每步计算，总参数影响存储和容量，通信也有额外成本。套用稠密模型的单一参数量会漏掉关键变量。

---

论文原文 · [arXiv 2203.15556v1](https://arxiv.org/pdf/2203.15556v1)

相关报告 · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen3-Embedding]({{ '/technical-reports/qwen3-embedding/' | relative_url }})
