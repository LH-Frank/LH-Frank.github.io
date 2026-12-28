---
layout: post
title: "技术报告 Agents|MiniMax Code: Harness Engineering for Agent Efficiency"
archive_title: "MiniMax Code｜工具检索与程序化调用"
description: "对照 162 个工具的声明预算与 GDPval 的失败样本，解释请求增多时输入总量为什么仍会下降。"
topic: Agents
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /blogs/agents/tool-search-ptc/
---

MiniMax Code · arXiv:2612.13801v1 · 2026-12-08 · [论文与版本](https://arxiv.org/abs/2612.13801v1) · [原文 PDF](https://arxiv.org/pdf/2612.13801)

[MiniMax Code](/technical-reports/minimax-code/) · 第 3.2 至 3.4 节、表 3 与表 4

## Summary

把工具说明改成按需检索后，M4 在一组配对实验中平均多发 3.5 次请求，总输入却减少了约 46%。程序化工具调用则直接减少模型往返。两项改动可以分别验证，尤其要保留那些提前结束、看起来最省 token 的失败任务。

## 领域问题

假设要从 25 份商品记录里找出缺少价格的条目。模型每次发请求都要读工具说明和此前的对话。如果把 162 个工具的说明都放在开头，即使最后只用两个工具，剩余说明也会随每次请求重新进入计费范围。若每次只取一份记录，前面已经取过的内容还会越积越多。

<div id="study" class="reading-point"></div>

## 研究动机

有两种开销可以分开量。第一种来自每轮都相同的工具声明，适合减少每次发送的内容。第二种来自模型反复读中间结果、决定下一次调用，适合合并独立操作。后一项优化要等任务做完才能评价，因为程序提前终止也会让请求数下降。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="minimax-code-fig-3" caption="重点看请求层。工具声明要在多轮中重复读取，程序化调用会改变下一次回到模型的时机。" %}

### Tool Search 缩短每次请求

文件、搜索和命令行等常用工具直接保留。对于大窗口下的普通调用，扩展工具的说明超过约 27,500 个 token，或数量超过 64 个时，框架将整组扩展工具改为按需加载。小窗口和程序化调用另有预算。

为什么还要带一小份目录？第 3.2 节的离线实验用中文查询英文工具说明，BM25 的 Recall@5 只有 0.111。按确切名称检索则命中 24 次中的全部 24 次。系统为此留下不超过 2,000 个 token 的分组目录，帮助模型知道哪些服务可以查。目录过长时按服务列工具数量，避免列一半让模型以为其余工具不存在。

当前历史压缩周期内，目录被冻结。新查到的参数定义跟在工具结果里，连接变化也放在消息尾部。这样不会因为在最前面改了一行工具名，就让后面很长的历史失去前缀缓存。

### 程序化调用减少往返

开启 PTC 后，模型可以写一段受限程序，批量调用工具并在程序里筛选结果。上面的商品例子只需把缺少价格的记录标识交回模型。报告第 3.3 节给出的一个采集案例中，收集 25 份记录用了 3 次程序请求，整条任务共 14 次请求。逐步采集时分别是 69 和 93 次。这个例子只解释节省发生在哪一层。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 3 主套件固定 M4、直接工具调用及 162 个工具，涉及 40 道可评分任务的 200 对结果。输入量包括重复读到的历史。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 每会话均值，末两行按均值之比复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.13801v1#page=14">表 3 · 每会话均值，末两行按均值之比复算 ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">全量声明</th><th scope="col">按需检索</th></tr></thead>
    <tbody>
      <tr><th scope="row">请求次数</th><td>13.3</td><td>16.8</td></tr>
      <tr><th scope="row">总输入，千 token</th><td>1,016</td><td>545</td></tr>
      <tr><th scope="row">未缓存输入，千 token</th><td>34.9</td><td>29.0</td></tr>
      <tr><th scope="row">通过率 ↑</th><td>88.5%</td><td>93.0%</td></tr>
      <tr><th scope="row">每请求输入约千 token</th><td>76.4</td><td>32.4</td></tr>
      <tr><th scope="row">未缓存占总输入</th><td>3.4%</td><td>5.3%</td></tr>
    </tbody>
  </table>
</div>

按请求加权后，每次少读约 44k，抵消了多出的检索请求。总输入降约 46%，未缓存输入只降约 17%。缓存读取折扣越大，输入账单的降幅越接近后一个数字。

{% include paper-figure.html id="minimax-code-fig-10" %}

通过率差的 95% 区间为 [−0.5, +10.5] 个百分点，下界高于预设的 −5 点门槛，但区间包含零。现有证据支持达到非劣效要求，无法确定打开检索一定提高通过率。

### 程序化调用少了多少次完整运行

表 4 的 PTC 实验让 M4 在最高推理档下对 63 道 GDPval 任务各跑三次。评分把失败计零，用量只统计完成的运行。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · GDPval 的用量和评分使用不同分母">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.13801v1#page=15">表 4 · GDPval 的用量和评分使用不同分母 ↗</a></caption>
    <thead><tr><th scope="col">PTC</th><th scope="col">完成次数</th><th scope="col">完成者平均用量</th><th scope="col">全部运行得分 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">关闭</th><td>189/189</td><td>14.92M</td><td>81.9</td></tr>
      <tr><th scope="row">开启</th><td>188/189</td><td>8.36M</td><td>80.2</td></tr>
    </tbody>
  </table>
</div>

去掉受超时或提前终止影响的配对后，剩下 184 对，分差缩到 −0.7 分。这能帮助定位故障，却改变了被评价的任务集合。PTC 实验事前也没有规定能接受多大的质量损失。要决定是否默认启用，应该先规定门槛，再把所有分配的任务连同失败成本一起记账。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按真实缓存命中率重放相同任务，将声明读取、检索失败重试和执行时间分别计费。工具数量从多少开始值得检索？</p>
