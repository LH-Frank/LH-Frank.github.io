---
layout: post
title: "技术报告 Long Context|Dory2.0 4B: A Looped Language Model That Teaches Itself"
description: "按键值头和层数复算 256K 缓存，比较十项准确率与两种提示长度下的投机解码。"
archive_title: "Dory｜四轮推理只存一份历史，损失集中在哪里？"
topic: Long Context
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/long-context/dory-last-loop/
---

Faisal Ladhak、Shantanu Acharya 等，NVIDIA · [Dory2.0 v1](https://arxiv.org/pdf/2612.47240v1) · [模型总览](/technical-reports/dory-2-4b/)

## Summary

四轮 Dory 的注意力历史可以从 15 份层缓存降到 6 份。十项平均分损失 1.4 分，长文 AA-LCR 却掉了 5.7 个百分点。另一个常被并列引用的数字是吞吐提升到 1.78 倍。前一项实验改了读取的历史，后一项改了生成候选词元的办法。

## 领域问题

同一组注意力权重重复运行，投影矩阵可以共享。每次运行拿到的隐状态却已经变化，同一个历史词元投影出来的键和值可以各不相同。保存多少份取决于下一次查询要找哪个深度的过去。

<div id="study" class="reading-point"></div>

## 研究动机

若把输入记在第 t 步，正常情况下第 i 轮查询历史位置时，读取相同 i 轮产生的键值。上下文很长时，仅为了让少数共享层对齐深度就要保存大量数据。如果只保留过去每个位置的最终表示，省下的空间和答题损失如何量化？

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dory2-fig-2" caption="三个全注意力层在共享块内，三个在块外。图下方的层类型决定了哪些位置需要逐词元保存历史。" %}

**写入时覆盖。** 每个共享注意力层只保留一套缓存。历史中已经处理完的词元用末轮键值，同一前向步骤内处理的新词元仍读当前轮的键值。第二轮会覆盖第一轮对新位置的写入。GDP 仍为各轮维护独立的定长状态，历史长度不会改变每个矩阵的尺寸。

**按元素算容量。** 假设 BF16 的 K 和 V 各占两字节，每层有 8 组键值头，每头 128 维。一个位置一层需要 2 × 2 × 8 × 128 = 4,096 字节。一个请求恰好 262,144 个位置时，每份为 1 GiB。下面只算连续、未压缩的注意力缓存。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 5.1 节与表 1 · 按配置推算，单请求 262,144 个位置，BF16">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=18">第 5.1 节与表 1 · 按配置推算，单请求 262,144 个位置，BF16 ↗</a></caption>
    <thead><tr><th scope="col">策略</th><th scope="col">块外份数</th><th scope="col">块内份数</th><th scope="col">注意力缓存</th><th scope="col">相对一轮</th></tr></thead>
    <tbody>
      <tr><th scope="row">一轮</th><td>3</td><td>3</td><td>6 GiB</td><td>1.0×</td></tr>
      <tr><th scope="row">二轮各存</th><td>3</td><td>6</td><td>9 GiB</td><td>1.5×</td></tr>
      <tr><th scope="row">四轮各存</th><td>3</td><td>12</td><td>15 GiB</td><td>2.5×</td></tr>
      <tr><th scope="row">四轮覆盖</th><td>3</td><td>3</td><td>6 GiB</td><td>1.0×</td></tr>
    </tbody>
  </table>
</div>

四轮覆盖省了 9 GiB，即该项开销的 60%。模型权重、GDP 状态、分页对齐以及验证候选时的临时空间都没算进来。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 同一最终权重，十项评测得分 ↑，变化为覆盖减逐轮保留">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=19">表 5 · 同一最终权重，十项评测得分 ↑，变化为覆盖减逐轮保留 ↗</a></caption>
    <thead><tr><th scope="col">评测</th><th scope="col">一轮</th><th scope="col">四轮各存</th><th scope="col">四轮覆盖</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">银行任务成功率</th><td>10.7</td><td>19.7</td><td>21.0</td><td>+1.3</td></tr>
      <tr><th scope="row">Terminal-Bench 2.1</th><td>14.5</td><td>30.1</td><td>30.3</td><td>+0.2</td></tr>
      <tr><th scope="row">HLE 无工具</th><td>8.5</td><td>15.8</td><td>13.9</td><td>−1.9</td></tr>
      <tr><th scope="row">GPQA Diamond</th><td>65.7</td><td>75.6</td><td>75.3</td><td>−0.3</td></tr>
      <tr><th scope="row">AIME 2026</th><td>72.8</td><td>93.4</td><td>91.2</td><td>−2.2</td></tr>
      <tr><th scope="row">SciCode 子任务</th><td>20.3</td><td>35.2</td><td>33.2</td><td>−2.0</td></tr>
      <tr><th scope="row">LiveCodeBench v6</th><td>57.8</td><td>77.4</td><td>74.3</td><td>−3.1</td></tr>
      <tr><th scope="row">SWE-bench Verified</th><td>47.1</td><td>65.5</td><td>65.2</td><td>−0.3</td></tr>
      <tr><th scope="row">IFBench</th><td>67.0</td><td>76.0</td><td>76.5</td><td>+0.5</td></tr>
      <tr><th scope="row">AA-LCR</th><td>57.0</td><td>73.0</td><td>67.3</td><td>−5.7</td></tr>
      <tr><th scope="row">平均</th><td>42.1</td><td>56.2</td><td>54.8</td><td>−1.4</td></tr>
    </tbody>
  </table>
</div>

从十行展示值先求均分，依次是 42.14、56.17、54.82，深度收益保留 (54.82 − 42.14) ÷ (56.17 − 42.14) ≈ 90.4%。AA-LCR 用裁判判断长文回答是否正确，只保留 10.3 ÷ 16 ≈ 64.4%。银行任务和终端操作的上升说明代价并不均匀。表中没有按长度匹配之后的对照，不能直接把原因归给输入长短。

{% include paper-figure.html id="dory2-fig-10" %}

**把同一模型用作草稿和验证器。** 一轮路径连续起草四个词元，四轮路径一次并行验证。采样模式下，用双方概率决定是否接受并校正拒绝，在精确算术下保持目标分布。测速使用贪心解码。作者在 SPEED-Bench 的定性子集用批量一试了 1 至 6 个草稿，选出 4 个，接受率 77%，每次验证连同验证器自己的词元平均提交 4.09 个。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 10 和第 5.2 节 · SPEED-Bench 吞吐子集，相对普通四轮自回归解码 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=20">图 10 和第 5.2 节 · SPEED-Bench 吞吐子集，相对普通四轮自回归解码 ↑ ↗</a></caption>
    <thead><tr><th scope="col">批量</th><th scope="col">1,024 词元提示</th><th scope="col">8,192 词元提示</th></tr></thead>
    <tbody>
      <tr><th scope="row">1</th><td>1.73×</td><td>1.78×</td></tr>
      <tr><th scope="row">64</th><td>1.29×</td><td>1.45×</td></tr>
    </tbody>
  </table>
</div>

每个请求生成 512 个词元，只计输出位置 64 至 448，三次配对测量取几何平均。批量 64 时短提示的增益缩至 29%。每次验证能提交四个左右的词元，仍须支付串行草稿和并行验证的时间。这个窗口没有测首词元延迟，也没有给出两种缓存各自搭配投机解码的交叉结果。

<div id="open-question" class="reading-point"></div>

**待验证。** 将是否覆盖和是否使用投机解码交叉成四组，在同一批长文题上再改变预填充分块长度。若历史和当前块使用不同轮次的键值，改变分块就可能改变输出。记录首个不一致的位置、整题正确率和峰值显存，能直接检查这一推断。
