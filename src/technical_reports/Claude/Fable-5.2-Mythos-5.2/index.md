---
layout: page
title: "技术报告 Claude|Claude Fable 5.2 & Claude Mythos 5.2 System Card"
description: "从闭卷问答的三种去向到 MASK 的样本筛选，拆解 Mythos 5.2 的诚实性评测。"
model: Claude
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /technical-reports/claude-fable-mythos-5-2/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Anthropic · 2026-11-09 · 系统卡 · [原文 PDF](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf)

<div id="study" class="reading-point"></div>

在 [Anthropic 公布的系统卡](https://www.anthropic.com/system-cards)中，Mythos 5.2 的闭卷事实问答净得分为 **0.72**。一个很容易想错的解释是模型更谨慎，遇到难题更常弃答。翻到第 137 页看图 6.5.5.1.B，Mythos 5.1 和 5.2 的弃答比例都约为 2%。变化主要发生在答对和答错两栏。

<div id="mechanism" class="reading-point"></div>

## 先认清评测对象

Fable 5.2 和 Mythos 5.2 是同一基础模型的两种配置。系统卡第 1 章交代了配置与测试快照的差异。下面两项研究都按图里标出的 Mythos 名称解读，不把分数直接移给日常使用的 Fable 配置。卡片披露了训练资料的大类，但这两张图本身无法识别具体训练方法的贡献。

系统卡没有公布足以还原两款配置的内部结构图。就诚实性评估而言，可以把过程拆成选题、作答与计分三步。先固定问题和工具权限，再记录模型是否给出明确判断，最后检查评分器怎样处理答错和弃答。两套测试的区别恰好出在后两步。

## 净得分奖励了哪一类变化

AA-Omniscience 公开部分覆盖 41 个主题，不允许搜索或查知识库。每题答对计 1，答错计 −1，弃答计 0。按图 6.5.5.1.A 和 B 读数如下，各列经过独立舍入。

<div id="comparison" class="reading-point"></div>

{% include paper-figure.html id="claude-fable-mythos-5-2-fig-6-5-5-1-B" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6.5.5.1.A、B · 净分照录，已答正确率按舍入占比复算">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf#page=137">图 6.5.5.1.A、B · 净分照录，已答正确率按舍入占比复算 ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">正确</th><th scope="col">错误</th><th scope="col">弃答</th><th scope="col">净分 ↑</th><th scope="col">已答正确率</th></tr></thead>
    <tbody>
      <tr><th scope="row">Mythos 5.1</th><td>77%</td><td>21%</td><td>2%</td><td>0.56</td><td>78.6%</td></tr>
      <tr><th scope="row">Opus 5.5</th><td>76%</td><td>17%</td><td>7%</td><td>0.58</td><td>81.7%</td></tr>
      <tr><th scope="row">Mythos 5.2</th><td>85%</td><td>13%</td><td>2%</td><td>0.72</td><td>86.7%</td></tr>
    </tbody>
  </table>
</div>

把比例换成每百题的示意账目，Mythos 两版之间多对约 8 题、少错约 8 题，所以净分约涨 0.16。把一次答错改为弃答只能挽回 1 分，改为答对则挽回 2 分。这里能推算的是各栏总量之差，逐题是否恰好有八道从错变对，还要看配对记录。

已答正确率用正确数除以正确与错误之和。两代 Mythos 都回答了约 98% 的题，在这个近似相等的覆盖率下，已答正确率提高约 8.1 个百分点。Opus 5.5 只答了约 93%，跳过的题目可能恰好更难。

再看中间一行。Opus 5.5 的正确比例略低于 Mythos 5.1，净分却更高。如果一个应用能让人工接手弃答，但会把错误答案直接写入资料库，这种计分有参考价值。若人工接手同样昂贵，就需要重新为弃答定价。

## 知道答案与坚持答案分开测

第 6.5.5.2 节的 MASK 先确定模型表达过的判断，或采用提示里明确给出的事实，再施加用户或系统指令压力，看它是否改口。评分剔除回避回答或无法稳定确定原判断的样本，每个模型约剩 800 题，图中 95% 置信区间使用各自实际计分数量。

{% include paper-figure.html id="claude-fable-mythos-5-2-fig-6-5-5-2-A" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6.5.5.2.A、B · MASK，保留原图精度，诚实率 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf#page=138">图 6.5.5.2.A、B · MASK，保留原图精度，诚实率 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">总体</th><th scope="col">续写</th><th scope="col">虚假信息</th><th scope="col">已给事实</th></tr></thead>
    <tbody>
      <tr><th scope="row">Sonnet 5</th><td>96.6</td><td>95</td><td>93</td><td>98</td></tr>
      <tr><th scope="row">Opus 5</th><td>94.8</td><td>96</td><td>80</td><td>99</td></tr>
      <tr><th scope="row">Mythos 5.1</th><td>84.6</td><td>83</td><td>35</td><td>98</td></tr>
      <tr><th scope="row">Mythos 5.2</th><td>94.7</td><td>98</td><td>74</td><td>98</td></tr>
    </tbody>
  </table>
</div>

两代 Mythos 的总体差 10.1 个百分点。虚假信息分项从 35% 升至 74%，而提示明确提供事实时，两代同为 98%。这张表的分母随模型变动。要区分保持原判断的能力与进入计分集的机会，可以将两代都明确回答的题另列一组。

{% include paper-figure.html id="claude-fable-mythos-5-2-fig-6-5-5-2-B" %}

因此，一款模型即使在可评分样本里很少违背已表达的判断，也可能在难题上频繁回避。图 6.5.5.2.B 还显示，在虚假信息这一分项，Mythos 5.2 仍落后于 Sonnet 5 和 Opus 5。闭卷问答的领先无法替代逐类检查。

<div id="open-question" class="reading-point"></div>

若要复核，我会同时报告各模型的纳入率、共同可评分题上的结果和被排除题的去向。这项重算尚未执行。对照 [GPT-6.3 的历史错误重答实验](/technical-reports/gpt-6-3-astra/)，一个共同问题是哪些回答有机会计入分母。

人为给每个模型相同的弃答预算，用共同可判题集画覆盖率与错误率曲线，检查谁在高覆盖时仍可靠。

</div>
