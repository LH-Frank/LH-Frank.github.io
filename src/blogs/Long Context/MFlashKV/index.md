---
layout: post
title: "技术报告 Long Context|MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving"
archive_title: "MFlashKV｜提前两层读 SSD，能直接套在旧模型上吗？"
description: "对照未适配与继续训练的检查点，再按每 token 延迟预算比较多轮服务吞吐。"
topic: Long Context
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /blogs/long-context/mflashkv/
---

MiniMax · 2026-12-06 · arXiv 2612.09588v1 · [原文 PDF](https://arxiv.org/pdf/2612.09588v1)

## Summary

提前选块可以让 SSD 读取与计算重叠。在未经适配的检查点上同时启用提前选块和索引压缩，多键检索准确率却掉了 49 个百分点。

## 领域问题

把长对话里很少访问的 KV 放到 SSD 上，只有在注意力用它之前取回来，才可能维持生成速度。麻烦在于，哪一块历史有用，通常要到当前层选完才知道。提前读就得提前做决定，模型还能找到同一条证据吗？

[MiniMax M4](/technical-reports/minimax-m4/) 的配套论文把这个问题做成了两组实验。一组改模型看检索精度，另一组回放多轮会话看服务吞吐。对旧模型直接加速，第一组尤其重要。

<div id="study" class="reading-point"></div>

## 研究动机

假设第一轮要定位某次提交，第二轮要追问几千行之前的配置。今天没入选的块，下一轮仍可能被读到。稀疏注意力减少了单步要取的内容，却没有替系统找出能永久丢弃的历史。缓存未命中时，等待慢存储会卡住这一层的计算。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 两层的提前量花在了哪里

{% include paper-figure.html id="mflashkv-fig-6" %}

图 7 到图 9 给出了时序。第 n 层的索引器使用第 n−2 层进入 MoE 前的残差，经重新归一化后选块。显存保留压缩索引，完整历史可以放在 SSD。每块 16 个 token，主 KV 对齐到 4 KiB 的读取单位。

| 时刻 | 系统正在做什么 |
| --- | --- |
| 第 n−2 层 | 提前为第 n 层确定选块结果，复用已在显存里的块 |
| 中间计算期间 | 将缺失请求去重，预留槽位，异步读取 |
| 第 n 层消费前 | 检查完成状态，未到齐就等待 |

这里的选块结果会真正交给注意力使用。若把它当成猜测，到了第 n 层再重新精算一次，漏猜的块仍要在最紧张的时刻补读。另一项改动是把每块 16 个索引键池化成 4 个，降低常驻索引开销。提前选和压缩索引都可能影响检索，因而需要拆开测试。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 表 4 和表 5 为什么不能接成同一条曲线

表 4 固定一个尚未适配的早期 32K 预训练检查点，直接切换组件。MK 是 RULER-32K 多键检索的精确匹配率，PPL 是智能体轨迹困惑度，越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 固定 32K 检查点后直接切换组件，MK ↑、PPL ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.09588v1#page=26">表 4 · 固定 32K 检查点后直接切换组件，MK ↑、PPL ↓ ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">MK（%）</th><th scope="col">PPL</th></tr></thead>
    <tbody>
      <tr><th scope="row">原始检查点</th><td>81.8</td><td>1.19568</td></tr>
      <tr><th scope="row">只提前两层，2-M</th><td>70.2</td><td>1.19599</td></tr>
      <tr><th scope="row">只做四倍 Softmax Pool</th><td>53.2</td><td>1.19594</td></tr>
      <tr><th scope="row">两者同时开启</th><td>32.8</td><td>1.19638</td></tr>
    </tbody>
  </table>
</div>

合用后 MK 下降 **49.0 个百分点**，PPL 却只差 0.00070。大部分常见 token 仍然容易预测，少数必须从远处精确取回的键值对可能已丢失。只看平均语言建模损失会放过这种退化。

表 5 换成了后期长上下文检查点，先提前两层，再引入四倍池化。每行都从该次切换之前的结果重新起算。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 分阶段切换，取回与长文任务得分（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.09588v1#page=26">表 5 · 分阶段切换，取回与长文任务得分（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">改动和基准</th><th scope="col">切换前</th><th scope="col">刚启用</th><th scope="col">继续训练后</th></tr></thead>
    <tbody>
      <tr><th scope="row">提前两层 · RULER-32K MK</th><td>100.0</td><td>100.0</td><td>100.0</td></tr>
      <tr><th scope="row">提前两层 · RULER-128K MK</th><td>98.0</td><td>97.6</td><td>99.8</td></tr>
      <tr><th scope="row">四倍池化 · RULER-256K 均分</th><td>79.5</td><td>76.8</td><td>79.9</td></tr>
      <tr><th scope="row">四倍池化 · RULER-512K 均分</th><td>78.5</td><td>70.2</td><td>78.2</td></tr>
      <tr><th scope="row">四倍池化 · LongBio-512K</th><td>71.7</td><td>64.6</td><td>72.1</td></tr>
      <tr><th scope="row">四倍池化 · MRCR-512K</th><td>10.5</td><td>11.0</td><td>10.8</td></tr>
    </tbody>
  </table>
</div>

RULER-512K 子任务均分先掉 8.3 个百分点，适配后收回 8.0，约占跌幅的 96%。同长度下 MRCR 刚切换时反而上升。若不增加等量续训且不开池化的分支，很难判断恢复中多少来自继续学习。表 4 的 32.8 和这里的 78.2 也无法相减，序列长度、指标和权重都变了。

### 服务端究竟什么时候受益

第 8 节回放来自 429 个 DeepSWE 会话的 51,225 个请求，以记录下来的输出和思考间隔模拟多轮负载，各方案采用相同的投机接受模拟。768 个会话时，完整历史还能放进显存，全显存方案为每秒 38.8 千 token，MFlashKV 为 38.5 千。优势要等到更多历史挤占显存时才显现。

表 3 按输出每个 token 的耗时中位数（TPOT）设门槛，再找各系统达到门槛的最高实测吞吐。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 最高实测输出吞吐，单位为千 token/秒 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.09588v1#page=23">表 3 · 最高实测输出吞吐，单位为千 token/秒 ↑ ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">TPOT ≤ 20 ms</th><th scope="col">TPOT ≤ 25 ms</th></tr></thead>
    <tbody>
      <tr><th scope="row">全显存</th><td>38.8</td><td>38.8</td></tr>
      <tr><th scope="row">HiCache</th><td>38.5</td><td>38.6</td></tr>
      <tr><th scope="row">MFlashKV（DRAM）</th><td>42.9</td><td>42.9</td></tr>
      <tr><th scope="row">MFlashKV（SSD）</th><td>47.6</td><td>53.8</td></tr>
    </tbody>
  </table>
</div>

这些是不同负载点下的最高测量值。它们衡量的是共享存储能容纳多少活跃历史，不能推出单次 SSD 读取比显存快，也没有承诺第 99 百分位延迟。

<div id="open-question" class="reading-point"></div>

移植前我会先跑一个尚未执行的测试。用自己的请求长度和到达间隔，逐级增加并发，联合记录多键检索率、读等待比例和尾延迟。若检索已经退化，先处理训练适配。若历史始终装得下显存，表 3 的最大吞吐就很难成为迁移理由。
