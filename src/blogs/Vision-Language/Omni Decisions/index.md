---
layout: post
title: "技术报告 Vision-Language|HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services"
description: "逐位展开 111 个前缀，核对点、框和文字三类任务，再分开看裁剪、推理引擎与高分辨率重读。"
archive_title: "Omni Decisions｜一个点击坐标为什么能快七倍？"
topic: Vision-Language
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /blogs/vision-language/omni-decisions/
---

NAVER CLOUD HyperCLOVA X Team · 2026 年 12 月 24 日提交，12 月 29 日列入 arXiv 公告 · [arXiv:2612.43893v1](https://arxiv.org/abs/2612.43893v1) · [原文 PDF](https://arxiv.org/pdf/2612.43893v1) · [报告解读](/technical-reports/hyperclova-x-omni/)

## Summary

同一张 384 × 384 的图，Edge 写出一个坐标需要 148.4 毫秒，Decisions 读出一个点需要 20.8 毫秒。两套系统的图像首词时间却只从 44.0 降到 40.0 毫秒。**首词快约一成，完整点位快约七倍。** 要解释差距，必须看答案怎么读出来。

## 领域问题

自然语言可以有很多正确表达。点击位置的候选空间却可以预先列出。若每个轴用三位数字表示千分位，下一个数字可能接在哪些前缀后面是已知的。按从左到右的顺序生成一条答案，还会丢掉另一个有用的信息，即正确区域内所有候选位置一共占多少概率。

<div id="study" class="reading-point"></div>

## 研究动机

裁掉层数有可能损伤定位之外的文字能力。进一步说，就算保留了定位精度，逐位生成仍要等待上一位。NAVER 把两个问题分开，先压缩得到通用的 Edge，再把特定任务变成读出有限候选的决策。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="hyperclova-omni-fig-4" %}

**压缩两路输入。** 语言主干来自更早的检查点。作者先缩窄专家，再用正交匹配追踪选取组合、用非负最小二乘拟合合并权重，最后按激活重要性精简通道，每步后做蒸馏。视觉塔保留全局注意力层，贪心选择窗口层，在共享的主成分坐标系里缩窄通道，再用一亿张图做特征蒸馏。Edge 与 Omni 的分词器不同，直接使用 Omni 生成的答案做数据，跳过逐词元多教师蒸馏。

**选择可修复的层。** 再裁剪时，看移除候选层后模型能否从少量示例学规则。保留注意力层，移除部分占 Edge 参数的 6.1%，用四张 A100 做约 25 分钟低秩监督微调修复。报告第 8 页指出，每词元解码时间没有变。这一步能改善首词时间，无法单独解释七倍的差距。

**枚举前缀。** 以横坐标 372 为例，其概率为 `P(3) × P(7|3) × P(2|37)`，均以同一个图像和指令为条件。每轴有空前缀 1 个、一位前缀 10 个、两位前缀 100 个。先共享一次输入前向，再把这 111 个前缀的条件分布并行读出，组合成 1,000 个候选值。111 是每轴要处理的前缀数，既不需要串行调用 111 次，也不能把第二次前向看成只算一个词元。

取一个手算例子。假设以 3 起头的概率为 0.6，后两位均匀分布，每个完整坐标只有 0.006。以 4 起头的概率为 0.4，后两步分别有 0.9 的概率选中 1 和 2，完整坐标 412 的概率便是 0.324。第一步贪心选 3，会直接丢掉这个候选。

**从点到区域。** 框标注只说明哪里都能点，训练鼓励把概率放进框内。模型还要回答当前分辨率是否够用，训练时以自身落入正确区域的概率是否至少一半构造标签。推理时只有不确定的图片才需要暂缓或重读。框的四条边各读一次相应的分布，多选题则读选项编码。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 速度来自哪一步

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 · 单张 A100，单请求，384 × 384，中位耗时毫秒 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=35">表 15 · 单张 A100，单请求，384 × 384，中位耗时毫秒 ↓ ↗</a></caption>
    <thead><tr><th scope="col">输出</th><th scope="col">Edge 原版</th><th scope="col">裁剪并修复</th><th scope="col">Decisions</th><th scope="col">同方法 Qwen3.5-0.8B</th><th scope="col">同方法 Qwen3.5-2B</th></tr></thead>
    <tbody>
      <tr><th scope="row">图像首词</th><td>44.0</td><td>40.5</td><td>40.0</td><td>—</td><td>—</td></tr>
      <tr><th scope="row">完整点位</th><td>148.4</td><td>—</td><td>20.8</td><td>30.8</td><td>40.3</td></tr>
      <tr><th scope="row">完整框</th><td>113.7</td><td>—</td><td>24.9</td><td>—</td><td>—</td></tr>
    </tbody>
  </table>
</div>

点位的系统耗时比为 7.13，框为 4.57。原版与裁剪版用 vLLM，决策版用专用引擎，裁剪版还缺完整点位计时。不能用两行相减给各项优化单独分配收益。表 14 另测 Edge 和 Qwen3.5-2B 读取 1,280 × 720 图像，两者都收到 880 个视觉位置，首词分别用 107、83 毫秒。若只想生成一段文字，低点位延迟不能保证更快出字。

### 写答案与读决策分别值多少分

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 · 原版写坐标，后三列直接读决策，%，越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=35">表 15 · 原版写坐标，后三列直接读决策，%，越高越好 ↗</a></caption>
    <thead><tr><th scope="col">测试</th><th scope="col">Edge</th><th scope="col">Decisions</th><th scope="col">Qwen3.5-0.8B</th><th scope="col">Qwen3.5-2B</th></tr></thead>
    <tbody>
      <tr><th scope="row">五组点位</th><td>66.3</td><td>71.9</td><td>67.0</td><td>73.3</td></tr>
      <tr><th scope="row">RefCOCO 系列八个划分</th><td>82.9</td><td>85.0</td><td>84.6</td><td>89.0</td></tr>
      <tr><th scope="row">Mind2Web 点击</th><td>—</td><td>77.8</td><td>73.6</td><td>78.8</td></tr>
      <tr><th scope="row">MiniWoB++ 单击</th><td>—</td><td>63.2</td><td>54.1</td><td>70.8</td></tr>
      <tr><th scope="row">20 项多选</th><td>47.3</td><td>47.3</td><td>45.6</td><td>49.2</td></tr>
    </tbody>
  </table>
</div>

[附录 C.3](https://arxiv.org/pdf/2612.43893v1#page=63) 说明，点位在 5,354 张图上判定点击是否命中，框在一百万像素下统计 57,457 条表达中 IoU 达 0.5 的比例。Mind2Web 是 6,056 个离线步骤，MiniWoB++ 是 750 次在线任务。多选覆盖 17,011 题，分数校正了随机猜中概率，选项排版也不同。Qwen3.5-2B 在这四个定位或点击指标都更高，但返回一个点更慢。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 · 仍要求书面回答时的准确率 % ↑，同一 Edge 系列">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=35">表 15 · 仍要求书面回答时的准确率 % ↑，同一 Edge 系列 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">原版</th><th scope="col">裁剪并修复</th><th scope="col">决策训练后</th></tr></thead>
    <tbody>
      <tr><th scope="row">AI2D 图解题</th><td>75.42</td><td>69.04</td><td>73.09</td></tr>
      <tr><th scope="row">ChartQA 图表问答</th><td>78.88</td><td>74.28</td><td>58.16</td></tr>
      <tr><th scope="row">DocVQA 文档问答</th><td>87.55</td><td>85.62</td><td>75.50</td></tr>
    </tbody>
  </table>
</div>

ChartQA 先少 4.60 点，再少 16.12 点。AI2D 在第二步却恢复了 4.05 点。若工作流要求先看准图例再解释数值，可以把点位交给 Decisions，把最终文字交回能处理图表的模型。

### 哪些图值得重读

[第 34 页](https://arxiv.org/pdf/2612.43893v1#page=34) 用 AUROC 衡量能否把对和错的预测排开。自检达到 0.82，已生成答案的概率只有 0.55。给自检不通过的 36.5% 图片再读一次百万像素输入，点位准确率从 71.9% 到 78.2%。按第一次 384²、第二次额外一百万像素估算，平均每题读入约 51.25 万像素。像素预算和实际延迟之间还隔着第二次启动、缓存和预处理。报告没有给出目标设备上的实测。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定引擎和图像分辨率，分别让原版、修复版、决策版逐位生成或并行读出。另用相同的 36.5% 重读预算比较随机挑图和自检挑图。报告命中率、P95 延迟和额外读取次数。本文仅复算前缀、概率和表格，未执行模型。</p>
