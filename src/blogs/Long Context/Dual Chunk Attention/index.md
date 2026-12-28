---
layout: post
title: "Dual Chunk Attention｜分块之后，怎样让相邻两句话保持相邻？"
description: "用跨边界的单位和数字，解释三类相对位置映射与分块归一化。"
topic: Long Context
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/long-context/dual-chunk-attention/
---

<div id="study" class="reading-point"></div>

## 边界是最容易被忽略的反例

设块长为 8，第 7 个位置是「单位」，第 8 个位置是「万元」。把每一块的局部编号重置为零，这两个本来相邻的位置突然变成 7 与 0。若对所有历史直接取模，前几块的相同偏移也会重叠。

<div id="mechanism" class="reading-point"></div>

## 三种距离分别怎样编码

{% include paper-figure.html id="dual-chunk-attention-fig-2" %}

DCA 分开处理三类关系。块内沿用原始相对距离。查询面对紧邻的上一块时，专门保留跨界近邻的局部顺序。面对更早的块时，把远距离映射到训练可覆盖的范围，牺牲部分远端距离精度，保留直接访问其内容的机会。

## 三块各算一次注意力，能否直接平均

每块单独做 softmax 后，权重之和都是 1。若一块几乎没有相关词，直接平均仍会给它固定份额。设两块未归一化的指数权重之和分别为 9 和 1，合并子结果时应分别占九成与一成。分块算法保留局部归一化信息，才能恢复全体候选间的竞争关系。

**边界上的两个词。** 假设一块放 1,024 个词元，位置 1,023 是人名，1,024 是指代它的代词。两者的真实距离只有 1。若每块都从零编号，位置编号却从 1,023 跳到 0。相邻块的专门计算保护的正是这类词对。更远的块可以压缩距离，但要保住参与归一化的机会，否则上一段的九成权重也无从谈起。

<div id="comparison" class="reading-point"></div>

## 原论文为什么既看困惑度又看检索

PG19 这类连续长文可检查分块是否破坏自然叙事的衔接，远端检索则要求具体线索真正参与回答。两项指标可能分离。一个模型可以依靠最近一段把文字续写得很好，却找不到第一章中的数字。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · Llama 2 7B，不微调，PG19 困惑度 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2402.17463v2#page=6">表 1 · Llama 2 7B，不微调，PG19 困惑度 ↓ ↗</a></caption>
    <thead><tr><th scope="col">推理方案</th><th scope="col">16K</th><th scope="col">32K</th><th scope="col">64K</th></tr></thead>
    <tbody>
      <tr><th scope="row">PI + YaRN</th><td>11.75</td><td>42.42</td><td>超过 100</td></tr>
      <tr><th scope="row">NTK + YaRN</th><td>9.82</td><td>11.74</td><td>41.57</td></tr>
      <tr><th scope="row">DCA</th><td>7.64</td><td>7.89</td><td>15.87</td></tr>
    </tbody>
  </table>
</div>

同一基座只换推理方式，可以比较位置处理的退化速度。32K 到 64K，DCA 虽然一直领先，困惑度也从 7.89 增至 15.87，约翻了一倍。远端精确取回还要另放可定位的线索测试。

### 跨块能读到，还要读得准

{% include paper-figure.html id="dual-chunk-attention-fig-4" %}

图 4 从仅块内注意力开始，先加入普通跨块注意力，再单独加入相邻块处理。右图在长文里放一段指定口令，按能否原样取回计分。只在块内看，左图的困惑度一直很低，但右图的取回率随长度下滑。直接加入跨块路径，困惑度反而升高。三条路径齐用，才能同时维持下一词预测和远端检索。

还有一个更强的基线。若模型已经接受过长文训练，再加 DCA 是否仍然有用？表 2 把 16K 训练的 Code Llama 与 32K 训练的 Together 分别和自身比较。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · PG19 验证集，7B，困惑度 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2402.17463v2#page=7">表 2 · PG19 验证集，7B，困惑度 ↓ ↗</a></caption>
    <thead><tr><th scope="col">基座与推理方式</th><th scope="col">32K</th><th scope="col">64K</th><th scope="col">128K</th><th scope="col">192K</th></tr></thead>
    <tbody>
      <tr><th scope="row">Code Llama</th><td>8.36</td><td>8.65</td><td>9.87</td><td>24.78</td></tr>
      <tr><th scope="row">Code Llama + DCA</th><td>8.36</td><td>8.13</td><td>8.66</td><td>9.83</td></tr>
      <tr><th scope="row">Together</th><td>7.64</td><td>超过 100</td><td>超过 100</td><td>超过 100</td></tr>
      <tr><th scope="row">Together + DCA</th><td>7.64</td><td>7.59</td><td>7.67</td><td>7.83</td></tr>
    </tbody>
  </table>
</div>

两对模型在 32K 的分数相同，差距在更长输入上才拉开。Code Llama 在 192K 降低了 14.95，但仍高于自己的 32K 结果。不能仅凭长度上限判断延伸后还剩多少可用信息。

<div id="open-question" class="reading-point"></div>

Qwen2.5-1M 还在预填充中筛选少数关键位置。DCA 回答距离怎样编码，稀疏内核回答哪些点积值得执行。单独使用分块位置映射并不会自动减少全部历史交互。建议把同一句关键证据逐 token 平移过边界，观察是否出现周期性的错误峰值。

把指代词与对应名词一起移动，始终保持两者间距不变。如果跨块时损失突然跳升，比只拉长文档更能指向边界处理。

---

论文原文 · [arXiv 2402.17463v2](https://arxiv.org/pdf/2402.17463v2)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }})
