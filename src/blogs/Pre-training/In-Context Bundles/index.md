---
layout: post
title: "技术报告 Pre-training|HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services"
description: "从复制示例框的失败出发，对照两种问答排版、三种评分规则，以及表 18 里实际只用了五个示例的行。"
archive_title: "视觉上下文学习｜给两张示例图，为什么反而答错？"
topic: Pre-training
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /blogs/pre-training/in-context-bundles/
---

NAVER CLOUD HyperCLOVA X Team · 2026 年 12 月 24 日提交，12 月 29 日列入 arXiv 公告 · [arXiv:2612.43893v1](https://arxiv.org/abs/2612.43893v1) · [原文 PDF](https://arxiv.org/pdf/2612.43893v1) · [报告解读](/technical-reports/hyperclova-x-omni/)

## Summary

两张示例图足以让一个早期模型在 13 项测试上的均分从 71.0 降到 46.0。另一个模型在预训练里看过成组的示例，同样加两例，均分从 71.8 变为 72.1。这个实验最清楚的结果是**避免示例造成损失**。想知道模型有没有从示例里学到新规则，还得让问题本身缺少一条必要信息。

## 领域问题

给第一张图里的杯子画框，再请模型在第二张图里找同类物体。如果杯子始终在左上角，直接复制原框也能答对。换一张杯子在右下角的图片，就能让两种行为分开。报告第 3.2 节记录过复制示例框的错误，杯子是这里用来解释它的例子。

<div id="study" class="reading-point"></div>

## 研究动机

模型需要从示范里弄清要找什么，同时保留对当前图像的依赖。消息边界又带来一个变量。把两组问答塞进一条用户消息，和让助手轮流回答两次，对人来说表达了同一条规则，对训练过角色标记的模型却是两段不同的序列。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="hyperclova-omni-fig-5" %}

**组内采样。** 在图中的第一阶段，作者把已有记录组织成每组 1 至 8 条的样本，示例与查询相似。成组数据约占预训练词元的 5.6%。这里的单位是训练词元，不能直接解释成 5.6% 的图片都被重复过。

**单轮序列。** 在同一条用户消息中先放“图甲、问题甲、答案甲”，再放第二组和待回答的问题。回答示例和问题同属用户消息。模型要辨认哪一组还缺答案。

**多轮序列。** 把每条示例问题置于用户消息，把对应答案置于助手消息。最后的查询单独起一轮。两种写法都进入训练，避免模型只在熟悉的消息边界上利用示例。报告没有公开组内相似度检索的具体算法。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 两个示例到底帮了什么

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.2 节 · 早期预训练对照，13 项测试平均分 ↑，末列按前两列相减">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=10">第 3.2 节 · 早期预训练对照，13 项测试平均分 ↑，末列按前两列相减 ↗</a></caption>
    <thead><tr><th scope="col">训练数据</th><th scope="col">零例</th><th scope="col">两例</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">不含分组示范</th><td>71.0</td><td>46.0</td><td>−25.0</td></tr>
      <tr><th scope="row">含分组示范</th><td>71.8</td><td>72.1</td><td>+0.3</td></tr>
    </tbody>
  </table>
</div>

零例的起点相差 0.8，两例相差 26.1。再扣去起点差得到 25.3 点，这是对示例敏感度的差，不能把它当成新模型加两例带来的收益。作者还报告，只用一种格式训练的模型换格式会损失 13.5 点。该段未列出逐项分数或随机种子误差。

### 同样两例，只换消息边界

{% include paper-figure.html id="hyperclova-omni-fig-8" %}

VL-ICL 让模型根据示例推断规则，六个子任务各自评分后取平均。按[附录 C.1](https://arxiv.org/pdf/2612.43893v1#page=62)，末行、最后一个框选答案或最后一个数字命中参考都可算对。下表全部关闭推理，取同一个两例条件，让格式成为各行内部改变的变量。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 18 · VL-ICL，六任务平均分 ↑，末列为多轮减单轮">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=57">表 18 · VL-ICL，六任务平均分 ↑，末列为多轮减单轮 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">零例</th><th scope="col">两例单轮</th><th scope="col">两例多轮</th><th scope="col">格式差</th></tr></thead>
    <tbody>
      <tr><th scope="row">HyperCLOVA X Omni</th><td>49.5</td><td>79.9</td><td>74.5</td><td>−5.4</td></tr>
      <tr><th scope="row">Qwen4-35B-A3B</th><td>24.6</td><td>45.1</td><td>69.2</td><td>+24.1</td></tr>
      <tr><th scope="row">Qwen3.6-35B-A3B</th><td>20.7</td><td>43.5</td><td>67.2</td><td>+23.7</td></tr>
      <tr><th scope="row">Qwen3.5-35B-A3B</th><td>26.5</td><td>43.4</td><td>56.0</td><td>+12.6</td></tr>
      <tr><th scope="row">Gemma 4 26B-A4B</th><td>23.0</td><td>24.7</td><td>56.1</td><td>+31.4</td></tr>
      <tr><th scope="row">Nemotron 3 Nano Omni</th><td>39.5</td><td>30.5</td><td>47.3</td><td>+16.8</td></tr>
    </tbody>
  </table>
</div>

只用单轮模板评估 Nemotron，会得到“加例子反而掉 9.0 点”。改成多轮，相对零例就高出 7.8 点。对 Omni，单轮反而多 5.4 点。这样的反转足以要求评估时保存完整消息序列。不同模型还有不同的预训练来源，不能用行间差距反推谁训练过哪些模板。

### 找到物体和学会规则是两种测试

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 18 · IPLoc 为平均框 IoU × 100，TrueMICL 为完全匹配率 %，均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=57">表 18 · IPLoc 为平均框 IoU × 100，TrueMICL 为完全匹配率 %，均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">任务与模型</th><th scope="col">零例</th><th scope="col">一例</th><th scope="col">两例</th><th scope="col">四例</th></tr></thead>
    <tbody>
      <tr><th scope="row">IPLoc · Omni</th><td>58.1</td><td>66.7</td><td>68.8</td><td>66.5</td></tr>
      <tr><th scope="row">IPLoc · Qwen4</th><td>53.2</td><td>52.7</td><td>54.7</td><td>61.1</td></tr>
      <tr><th scope="row">TrueMICL · Omni</th><td>47.5</td><td>69.8</td><td>78.8</td><td>88.2</td></tr>
      <tr><th scope="row">TrueMICL · Gemma 4</th><td>45.5</td><td>77.5</td><td>82.2</td><td>92.0</td></tr>
    </tbody>
  </table>
</div>

IPLoc 用多轮框选示例指明物体，预测框与参考框的交集除以并集。Omni 从两例到四例回落 2.3 点。TrueMICL 用单轮展示规则，要求答案完全匹配，四例时 Gemma 4 领先 3.8 点。两列测试各有不同的得分单位和难点。

图上最右端的“八例”还要读脚注。VL-ICL 有一项任务只能给五例，带 † 的模型设置甚至在六项任务上都只给了五例。拿没有这个差异的两例和四例做横向比较更清楚。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定查询图和任务，把示例框挪到错误物体，再另做一组只换角色边界的输入。分别报告复制示例坐标的比例、当前图像 IoU 和格式错误率。本文复算了表差，未运行模型。</p>
