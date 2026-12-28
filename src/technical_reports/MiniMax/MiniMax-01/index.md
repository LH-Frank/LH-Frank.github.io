---
layout: page
title: "技术报告 MiniMax|MiniMax-01: Scaling Foundation Models with Lightning Attention"
description: "从相近吞吐下的混合注意力对照，追到 1M 训练和 4M 检索各自验证的能力。"
model: MiniMax
lang: zh-CN
date: 2026-12-17 00:00:00 +0800
permalink: /technical-reports/minimax-01/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

MiniMax · 2025-01-14 · [arXiv:2501.08313v1](https://arxiv.org/abs/2501.08313v1) · [原文 PDF](https://arxiv.org/pdf/2501.08313v1) · 2026-12-17 补录

<div id="study" class="reading-point"></div>

把“某座城市的特殊数字是 729”插进几百万个 token，再让模型把这个数字找出来。假定它每次都能答对，你会让它在同样长的合同里查找两条互相冲突的条款吗？

MiniMax-01 的作者也遇到了类似的判断问题。简单检索在训练早期就接近满分，后续训练有没有改善长文理解，从这条曲线上很难看出来。报告同时介绍文本和视觉语言模型，本文沿着后来 [MiniMax-M1](/technical-reports/minimax-m1/) 使用的文本底座，核对架构选择和长上下文实验。

<div id="mechanism" class="reading-point"></div>

## 七层压缩历史，一层重新查找

{% include paper-figure.html id="minimax-01-fig-3" %}

MiniMax-Text-01 有 80 层。每七层 Lightning Attention 后接一层完整 softmax 注意力。前者把历史键值的贡献累积到固定大小的状态中，后者允许当前位置直接比较此前各位置。也就是说，十层仍保留了完整的两两比较。单个线性注意力层的计算量随长度线性增长，整套混合模型里仍有二次项。

{% include paper-figure.html id="minimax-01-fig-5" %}

同一层里的前馈网络另由 MoE 路由。报告给出 32 个专家、456B 总参数、每个 token 激活 45.9B。稀疏路由控制参与计算的参数量，注意力决定怎样读取历史。两项设计分别影响不同的计算开销。[Lightning Attention-2 的分块算例](/blogs/long-context/lightning-attention-2/)展示了历史如何跨块传递。

<div id="comparison" class="reading-point"></div>

## 在接近的速度下，滑窗会丢掉多少信息

若想知道保留历史状态是否值得付费，合适的对手是也定期插入完整注意力的滑窗模型。滑窗让局部层只能读取最近若干位置，线性层则让更早的输入以压缩形式继续影响当前输出。第 2.2.3 节表 4 测了 256、512、1,024 三种窗口。下面取吞吐最接近的 1,024 窗口，按参数规模分开比较。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3、4 · 滑动窗口与混合线性注意力的吞吐和任务分数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.08313v1#page=11">表 3、4 · 滑动窗口与混合线性注意力的吞吐和任务分数 ↗</a></caption>
    <thead><tr><th scope="col">模型规模与局部层</th><th scope="col">每卡每秒 token</th><th scope="col">NIAH 加权准确率</th><th scope="col">常识推理均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">1B 滑窗</th><td>33,600</td><td>53.9%</td><td>48.02</td></tr>
      <tr><th scope="row">1B Lightning</th><td>33,400</td><td>95.7%</td><td>49.55</td></tr>
      <tr><th scope="row">3B 滑窗</th><td>15,400</td><td>41.6%</td><td>53.44</td></tr>
      <tr><th scope="row">3B Lightning</th><td>15,100</td><td>98.0%</td><td>55.16</td></tr>
    </tbody>
  </table>
</div>

1B 对照里，吞吐相差约 0.6%，检索准确率相差 41.8 个百分点，常识推理只差 1.53 分。换成另一个能传递状态的基线，差距又会变小。表 3 的 1B Hybrid-hgrn2 检索为 91.8%，常识均分 49.87，还略高于 Lightning 的 49.55。这里支持的选择是，在给定吞吐下优先保留远处信息。把 41.8 个百分点直接写给 456B 成品，会用错对照组。

3B 上同样用 Lightning 减去滑窗，NIAH 检索高 56.4 个百分点，常识推理只多 1.72 分。两种规模下，收益都集中在需要取回窗口以外信息的题目。

## 为什么普通检索只能验收第一步

表 6 把长上下文继续预训练分成三段。训练长度从 128K 到 512K 再到 1M，对应 300B、32B、26B 个训练 token。超过 128K 的长样本占比从 0 到 30% 再到 40%，最后一段仍保留 30% 的短样本。每段最后五分之一的训练还混入 10% 高质量长问答。扩窗时，数据分布和监督内容也跟着变了。

图 14 把普通单针检索测到 4M。它验证模型在超过训练长度的输入里还能找回一条特定信息。作者随后把相似请求分别放进对话的四分之一、二分之一和四分之三处，最后要求复述指定的一次回答。第 5.7.2 节的 MR-NIAH 把答案拆成三个要点计分。模型即使找对了话题，也可能把不同轮次的内容拼到一起。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9、10 · 长上下文检索及问答，按各自任务计分">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.08313v1#page=32">表 9、10 · 长上下文检索及问答，按各自任务计分 ↗</a></caption>
    <thead><tr><th scope="col">测试</th><th scope="col">原文位置</th><th scope="col">MiniMax-Text-01 的结果</th></tr></thead>
    <tbody>
      <tr><th scope="row">RULER 的 13 类任务，含多跳追踪与聚合</th><td>表 9</td><td>128K 为 0.947，512K 为 0.928，1M 为 0.910</td></tr>
      <tr><th scope="row">LongBench v2 的长文本子集</th><td>表 10</td><td>无思维链 43.5，使用思维链 47.2</td></tr>
      <tr><th scope="row">LongBench v2 全集</th><td>表 10</td><td>无思维链 52.9，使用思维链 56.5</td></tr>
    </tbody>
  </table>
</div>

这三行的分母不同。表 9 可以沿长度看同一套任务怎样退化。表 10 可以在同一子集内比较答题方式。没有一行给出 4M 条件下核对冲突条款的准确率。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让同一段历史包含越来越多同名实体，并固定答案和问题的距离，观察状态容量何时成为瓶颈。</p>

若为开头的合同场景做验收，我会在同一文本上依次要求找回条款、区分两个修订版本、依据生效日期指出冲突，并要求返回两处证据。这样才能分辨究竟丢了远处的原文，还是找到了原文却用错版本。这组合同测试尚未执行。

</div>
