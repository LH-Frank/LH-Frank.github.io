---
layout: page
title: "Qwen2.5-1M｜训到 256K 后，怎样读完一百万 token？"
permalink: /technical-reports/qwen2-5-1m/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2501.15383v1](https://arxiv.org/pdf/2501.15383v1)

<div id="study" class="reading-point"></div>

读入一百万 token 涉及三笔成本。模型要学会处理相距很远的证据，推理时要能表示训练范围以外的位置，预填充还要在可接受的时间内完成。这三件事在报告中分别用训练阶段对照、位置映射和稀疏计算处理。

<div id="mechanism" class="reading-point"></div>

## DCA 负责位置，稀疏预填充负责算量

{% include paper-figure.html id="qwen2-5-1m-fig-2" %}

**位置映射。** DCA 保留块内相对位置，对邻块边界和更远历史分别映射。YaRN 配合外推。这样能控制模型遇到的相对距离，但全量点积的计算还在。

{% include paper-figure.html id="qwen2-5-1m-fig-4" %}

**预填充。** 报告利用 MInference 的思路，从注意力图的纵列与斜线找重要位置，再分块控制工作区大小。若位置已经过分块映射，寻找关键列时使用的坐标也会影响哪些线索入选。

<div id="comparison" class="reading-point"></div>

## 把训练长度和测试长度分开

模型从 Qwen2.5 的中间权重起步，经历 4K、32K、64K、128K、256K 五档训练。后三档各用 75% 当前最长序列和 25% 较短序列。表 2 把 14B 模型的不同训练检查点放回同一个 128K 测试，因而能看到延长课程的实际作用。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 14B 的 RULER 得分 ↑，括号内为较上一阶段的变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.15383v1#page=4">表 2 · 14B 的 RULER 得分 ↑，括号内为较上一阶段的变化 ↗</a></caption>
    <thead><tr><th scope="col">训练至</th><th scope="col">测试 4K</th><th scope="col">测试 64K</th><th scope="col">测试 128K</th></tr></thead>
    <tbody>
      <tr><th scope="row">32K</th><td>96.8</td><td>76.4</td><td>37.6</td></tr>
      <tr><th scope="row">64K</th><td>96.5（−0.3）</td><td>86.7（+10.3）</td><td>56.0（+18.4）</td></tr>
      <tr><th scope="row">128K</th><td>96.5（0）</td><td>93.0（+6.3）</td><td>83.8（+27.8）</td></tr>
      <tr><th scope="row">256K</th><td>95.6（−0.9）</td><td>91.9（−1.1）</td><td>87.6（+3.8）</td></tr>
    </tbody>
  </table>
</div>

测试固定在 128K 时，训练覆盖到这个长度的一步增加 27.8 分，再翻倍只多 3.8 分。较短的 4K 和 64K 测试在最后一段都回落。RULER 需要在受控长输入里找回并处理线索，不能据此预测百万长度的开放式问答。各阶段还改变了 RoPE 基频并追加训练量，因而也不能单独归因于训练长度。

### 百万长度上，关键位置还找得到吗

图 6 专门选用对信息丢失较敏感的 7B 模型。直接套用原始稀疏方案，超过 400K 后部分检索准确率降到 60% 或更低。选择关键位置时改用连续相对位置并细化稀疏配置，恢复了大部分检索表现，报告称预填充约加速四倍。这个数字不适用于整段对话的每一步生成。

## 为什么后训练还用短题

长文本预训练和指令训练之后，离线强化学习复用了不超过 8K 的短样本。LongBench-Chat 评估长对话回答的质量，可用来观察这一步的收益能否迁移。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · LongBench-Chat，增量按报告原列保留">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.15383v1#page=4">表 3 · LongBench-Chat，增量按报告原列保留 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">强化学习前</th><th scope="col">强化学习后</th><th scope="col">报告增量</th></tr></thead>
    <tbody>
      <tr><th scope="row">7B-Instruct-1M</th><td>7.32</td><td>8.08</td><td>+0.75</td></tr>
      <tr><th scope="row">14B-Instruct-1M</th><td>8.56</td><td>8.76</td><td>+0.20</td></tr>
      <tr><th scope="row">Turbo</th><td>7.60</td><td>8.34</td><td>+0.74</td></tr>
    </tbody>
  </table>
</div>

7B 行按显示值相减为 0.76，与表中增量差 0.01，未舍入分数没有列出。短样本有机会改善跨长度共享的回答习惯，但这项对照保留了之前的长文本课程，无法证明只靠短题就能学会百万长度检索。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　比较相同总训练词元、不同长样本占比的模型，在固定距离上改变证据条数。把记得远和组合得多拆成两项。</p>

## 相关论文笔记

[RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }}) · [YaRN]({{ '/blogs/long-context/yarn/' | relative_url }}) · [Dual Chunk Attention]({{ '/blogs/long-context/dual-chunk-attention/' | relative_url }}) · [MInference]({{ '/blogs/long-context/minference/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }})

同系列阅读 · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})

</div>
