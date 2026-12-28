---
layout: post
title: "技术报告 Long Context|DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression"
archive_title: "CSA2｜跨层共用 KV，为什么还要重新选位置？"
description: "跟踪 DeepSeek 解码器的候选池和 Top-512，分析何时能找回漏掉的证据。"
topic: Long Context
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /blogs/long-context/csa2/
---

DeepSeek-V4.1-Flash 第 2.3 节 · 2026-12-14 获取 · [原文 PDF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf)

## Summary

CSA2 可以共享缓存内容，又允许部分层重新挑选读取位置。后层能否修正早期选择，取决于线索有没有留在更大的候选池里。

## 领域问题

一份 300 页财报里，正文给了本年收入，附注又把去年的数据按新口径重列。浅层先找到收入表，深层才发现还需要那条附注。如果所有层共用一份 KV，后面还有机会把附注找回来吗？

<div id="study" class="reading-point"></div>

## 研究动机

[DeepSeek-V4.1-Flash](/technical-reports/deepseek-v4-1-flash/) 的回答取决于两个集合。附注只要还在候选池里，后面的重排层就有机会选中它。如果它在建池时已被排除，同一次查询中受该池限制的深层索引器就无法通过这条全局路径把它补回。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 图 4 里有三种可以复用的东西

{% include paper-figure.html id="deepseek-v4-1-flash-fig-4" %}

主 KV 保存注意力实际读取的内容，索引键用于低成本地评估相关性，Top-K 列表则记录这次选中了哪些位置。把三者分开，才能理解为什么复用缓存后仍有必要计算一次新索引。

| CSA2 模式 | 主 KV 与索引键 | 读取位置 |
| --- | --- | --- |
| Full | 本层生成 | 本层打分选择 |
| Reindex | 沿用最近 Full 层的结果 | 用本层索引查询重新打分 |
| Reuse | 沿用最近 Full 层的结果 | 直接沿用最近一份匹配的选择 |

三种模式都计算本层的主查询和滑窗 KV。即使 Reuse 读的是完全相同的一批位置，主查询变化也会让注意力权重发生变化。共享选点并不会让层输出相同。这里 Full 表示完成整套索引流程，最终仍只读选中的全局条目。

### 16,384 个候选从哪里来

{% include paper-figure.html id="deepseek-v4-1-flash-fig-5" %}

第 2.3.2 节图 5 中，解码器第一个 Full 层为所有可见全局位置打分。它一边选出自己要读的位置，一边用块内最高分建立后续层的候选池。把图中每层的 512 个最终位置和第 12 页的选块算例放在一起，可以算出重排会留下多大比例的候选。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 2.3.2 节与图 5 · 示例中的选择预算">
  <table>
    <caption class="evidence-note"><a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf#page=12">第 2.3.2 节与图 5 · 示例中的选择预算 ↗</a></caption>
    <thead><tr><th scope="col">步骤</th><th scope="col">数量</th><th scope="col">留给下一步的范围</th></tr></thead>
    <tbody>
      <tr><th scope="row">选块</th><td>2,048 块</td><td>每块 8 个位置</td></tr>
      <tr><th scope="row">合并候选</th><td>16,384 个位置</td><td>池外位置不进入本次重排</td></tr>
      <tr><th scope="row">Reindex 精读</th><td>512 个位置</td><td>占候选池的 1/32</td></tr>
    </tbody>
  </table>
</div>

池内第一次落选的线索还有重排机会。若已在池外，后续受该池限制的层再换打分函数，也找不回这条线索。

假设一块的八个分数是 0.98 和七个 0.02。最大值是 0.98，均值只有 0.14。另一块八个位置都是 0.20。若只保留一块，最大值规则留下第一块，让那条孤立的高分证据继续参与竞争。代价是一个偶然的高分也能让另外七个位置占用候选名额。这是对选块规则的演算，未使用报告评测数据。

固定池大小后，加长文档不会增加后续每个索引器要重打分的位置上限，但首层仍要扫描全文。不能从 512 个最终读出位置推出整个网络只做 512 次比较。报告还明确候选限制在后训练时就已启用，训练中能学到后续层实际面对的搜索范围。

<div id="comparison" class="reading-point"></div>

## 实验分析

在报告表 1 的 LongBench-V2 上，三个基础模型采用一次示例和精确匹配计分。它给出了整机长文能力的参照，下面要问的是哪一步决定了某条证据能否被用上。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · LongBench-V2，1-shot EM ↑">
  <table>
    <caption class="evidence-note"><a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf#page=24">表 1 · LongBench-V2，1-shot EM ↑ ↗</a></caption>
    <thead><tr><th scope="col">基础模型</th><th scope="col">精确匹配分</th></tr></thead>
    <tbody>
      <tr><th scope="row">V4-Flash</th><td>44.7</td></tr>
      <tr><th scope="row">V4-Pro</th><td>51.5</td></tr>
      <tr><th scope="row">V4.1-Flash</th><td>45.2</td></tr>
    </tbody>
  </table>
</div>

V4.1-Flash 相对同档提高 0.5 分，距 Pro 还有 6.3 分。模型规模和训练同时变化，无法用这三行估算 Reindex 单独贡献了几分。

<div id="open-question" class="reading-point"></div>

### 如何找出证据消失在哪一层

一个尚未执行的诊断是给正文和附注分别标位置，固定问题、总长度与最终读取数，先统计两处能否同时进入候选池，再测进入池后能否同被某层选中。最后只在两条证据都被读取的样本里看重算正确率。若第一项已经很低，就该测建池大小或选块方式。若前两项都高，问题更可能在口径理解或算术。

把线索按首层排名分到已读、池内落选与池外三组。比较替换为 Reuse 后的答案损失，才看得出二次选择值多少。

[MiniMax 的 MFlashKV](/blogs/long-context/mflashkv/)也把索引与内容分开，目标却是为 SSD 留出读取时间。对比这两种设计时，先看究竟限制了可选位置，还是把决定读取位置的时刻提早了。
