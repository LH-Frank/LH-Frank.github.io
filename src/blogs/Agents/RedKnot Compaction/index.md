---
layout: post
title: "技术报告 Agents|REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash"
description: "对照算法 2 和图 11，逐项计算匹配、边界保护、差异块、批量门槛与冷启动代价。"
archive_title: "跨前缀复用｜找到了 3,584 个相同词元，为什么只跳过 3,072 行？"
topic: Agents
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/agents/redknot-compaction/
---

小红书 RedKnot 团队等 · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46785v1](https://arxiv.org/abs/2612.46785v1) · [报告 PDF](https://arxiv.org/pdf/2612.46785v1)

## Summary

[REDKNOT-MLA](/technical-reports/redknot-mla/) 的第 10 页给了一个 4,096 行的例子。文件匹配率 87.5%，允许跳过 75%。如果同批再来一段不重复的输入，文件本身没有变化，整个批次的收益却可能掉到启用线以下。

## 领域问题

把多个角色的输入拆开看，角色指令短，重复文档长。但文件名相同不代表本次读到的内容相同，内容相同也不意味着新角色下所有层的表示相同。缓存命中率只能回答其中一部分。

<div id="study" class="reading-point"></div>

## 研究动机

预填充要为一整段输入建立模型状态。压紧序列之前也要付出索引查找、差异计算、各卡同步与数据搬移的成本。因此需要分开回答哪些行可以略过，以及这一批值不值得略过。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="redknot-mla-fig-3" %}

**定位候选。** 一条路径按文件标识准备缓存页，另一条先处理普通前缀命中，再从剩余 token 中用 32 个 token 的锚点查找已完成的位置，扩展匹配并核对实际 token 与页状态。注册下限为 160。最后一个采样位置要保留。预取成功只代表数据可取。

**复算前三层。** 在新前缀下运行 L0–L2，把隐藏向量投到 64 维。式 4 对每个位置计算新旧投影之差的二范数，除以原投影范数与 0.00001 中较大者。每块分数为平均相对差加最大相对差的一半。因此一个特别敏感的位置就可能让整块留下。

{% include paper-figure.html id="redknot-mla-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="按式 4–6 复算第 10 页例子 · 区间左闭右开，单位为 token 行">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=10">按式 4–6 复算第 10 页例子 · 区间左闭右开，单位为 token 行 ↗</a></caption>
    <thead><tr><th scope="col">处理步骤</th><th scope="col">区间或算式</th><th scope="col">数量</th></tr></thead>
    <tbody>
      <tr><th scope="row">完整块</th><td>[0, 4096)</td><td>4,096</td></tr>
      <tr><th scope="row">匹配文件</th><td>[256, 3840)</td><td>3,584</td></tr>
      <tr><th scope="row">保留首尾</th><td>128 + 128</td><td>256</td></tr>
      <tr><th scope="row">待选内部</th><td>[384, 3712)</td><td>3,328</td></tr>
      <tr><th scope="row">按 256 行分块</th><td>3,328 ÷ 256</td><td>13 块</td></tr>
      <tr><th scope="row">保留高差异块</th><td>向上取整 13 × 0.06</td><td>1 块</td></tr>
      <tr><th scope="row">深层跳过</th><td>3,328 − 256</td><td>3,072</td></tr>
      <tr><th scope="row">深层仍算</th><td>4,096 − 3,072</td><td>1,024</td></tr>
    </tbody>
  </table>
</div>

首部紧跟新角色指令，窗口会横跨边界。末尾要为后续位置留下新状态。若区段从整段输入起点开始，前保护可以为零。表中 6% 是内部块的选择比例，实际选中 1/13，不能直接乘整段长度。前三层仍照常算，75% 也不能直接解释成端到端省时。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="redknot-mla-fig-11" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 11b、d 与第 3.7 节 · 16K–64K 上下文，首字速度比大于 1 才快于基线">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=25">图 11b、d 与第 3.7 节 · 16K–64K 上下文，首字速度比大于 1 才快于基线 ↗</a></caption>
    <thead><tr><th scope="col">可跳比例</th><th scope="col">首字速度比</th><th scope="col">含义</th></tr></thead>
    <tbody>
      <tr><th scope="row">0%</th><td>0.93–0.95×</td><td>首次登记有额外开销</td></tr>
      <tr><th scope="row">10%</th><td>约 1.03–1.05×</td><td>净收益很小</td></tr>
      <tr><th scope="row">20%</th><td>1.18–1.20×</td><td>默认门槛</td></tr>
      <tr><th scope="row">50%</th><td>1.62–1.67×</td><td>重复占主要部分</td></tr>
      <tr><th scope="row">90%</th><td>3.25–3.57×</td><td>仍需前三层和重排</td></tr>
    </tbody>
  </table>
</div>

正式条件要求全批至少跳过 256 行且占比达到 20%，各卡同意后才执行。构造一组总计 8,192 行的批次，第一段有 1,536 行可跳，第二段全新。第一段单独占 37.5%，混批后只有 18.75%，将完整执行。这个算例遵守表 1 每步最多 8,192 行的设置。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 11d · 定位步长消融，召回率越高越好，主机索引内存相对默认值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=25">图 11d · 定位步长消融，召回率越高越好，主机索引内存相对默认值 ↗</a></caption>
    <thead><tr><th scope="col">锚点步长</th><th scope="col">可复用 token 召回率</th><th scope="col">相对内存</th></tr></thead>
    <tbody>
      <tr><th scope="row">16</th><td>99.6%</td><td>2.0×</td></tr>
      <tr><th scope="row">32</th><td>98.9%</td><td>1.0×</td></tr>
      <tr><th scope="row">64</th><td>91.4%</td><td>0.5×</td></tr>
    </tbody>
  </table>
</div>

步长减半只多找回 0.7 个百分点，却要两倍索引内存。这里测的是能否定位已有内容。找回短片段后，首尾保护还可能把它全部留下。继续看[跨过边界的键值怎样修复](/blogs/long-context/redknot-dual-bank/)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定到达时间和任务集合，只改变相同文件请求是否同批。分别记录批次启用率、等待组批的时间、首字延迟第 95 百分位和最终任务正确率。本文只复算行数，没有模拟调度器。</p>
