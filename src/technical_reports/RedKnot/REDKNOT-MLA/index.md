---
layout: page
title: "技术报告 RedKnot|REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash"
description: "重算八项质量、十项吞吐和八组十分钟完成量。区分前缀命中、深层状态复用和单轮长文问答的代价。"
model: RedKnot
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /technical-reports/redknot-mla/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape | replace: '|', '|<wbr>' }}

小红书 RedKnot 团队等 · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46785v1](https://arxiv.org/abs/2612.46785v1) · [报告 PDF](https://arxiv.org/pdf/2612.46785v1)

<div id="study" class="reading-point"></div>

八个任务的平均分都是 82.0。单看三个自动改代码的工作流，复用深层状态以后，三个分数分别下降 1.7、0.6 和 0.4 个百分点。如果准备把这个策略用到代码库里，这三个差值比总均分更接近要做的决定。

这是小红书等团队的推理系统报告。作者在 8 张昇腾 950DT 上运行 DeepInfer，表 1 指定 [DeepSeek-V4.1-Flash](/technical-reports/deepseek-v4-1-flash/) 的 **1017 版本**。实验没有换模型权重，比较的是相同权重下两套缓存策略。不能据此宣称 DeepSeek 发布了新模型，或 1214 版也有相同增益。

<div id="mechanism" class="reading-point"></div>

## Reader 看过的文件，Coder 能直接复用吗

{% include paper-figure.html id="redknot-mla-fig-2" %}

**第一层判断是文本是否相同。** Reader 的输入是“阅读任务 A + 文件 X”，Coder 收到“修改任务 B + 文件 X”。传统前缀缓存从开头找连续相同的 token，A 和 B 处分叉后，文件即使完全相同也可能要再处理。新系统为重复内容准备缓存，分词后核验实际匹配的区段，先保留普通前缀缓存的命中。

**第二层判断是隐状态是否还适用。** 输入位置和左侧上下文都变了。先在新前缀下算满 L0 至 L2，在 L3 入口比较新旧隐状态的低维投影。除了首尾保护区，差异最大的内部块也要重算。真正移出深层计算的是剩下的行。详见[一段 3,584 token 文件怎样省下 3,072 行](/blogs/agents/redknot-compaction/)。

**第三层判断是哪些缓存还能读。** 局部窗口只看近邻，跨过重算边界时要恢复邻居的位置。全局缓存压缩过远处信息，前缀多一个 token 就可能改变成对池化的分组。系统分别修复两部分，再用同一个归一化分母合并。[两组键值的对齐与注意力](/blogs/long-context/redknot-dual-bank/)给出奇数错位例子。

**第四层是执行。** 八卡对是否压紧当前批次达成一致，余下行才进入深层投影、注意力和专家计算。解码直接沿用原路径。对照组已启用原生前缀缓存，实验并未拿关闭所有缓存的慢路径作起点。两套配置还涉及内存管理与算子，吞吐收益属于完整系统。

<div id="comparison" class="reading-point"></div>

## 哪些错误被 82.0 抵消了

{% include paper-figure.html id="redknot-mla-fig-6" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6 与第 3.2 节 · 温度 0，推理力度 75，原始百分制分数越高越好，末列为复算差值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=18">图 6 与第 3.2 节 · 温度 0，推理力度 75，原始百分制分数越高越好，末列为复算差值 ↗</a></caption>
    <thead><tr><th scope="col">工作流与测试集</th><th scope="col">实际指标</th><th scope="col">前缀缓存</th><th scope="col">跨前缀复用</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">ChatEval · FairEval</th><td>与人一致率</td><td>55.0</td><td>56.3</td><td>+1.3</td></tr>
      <tr><th scope="row">AutoGen · LongBench</th><td>词元 F1</td><td>69.2</td><td>69.0</td><td>−0.2</td></tr>
      <tr><th scope="row">Claude Code · SWE-Pro V2</th><td>补丁解决率</td><td>96.7</td><td>95.0</td><td>−1.7</td></tr>
      <tr><th scope="row">Pi Agent · SWE-Pro V2</th><td>补丁解决率</td><td>100</td><td>99.4</td><td>−0.6</td></tr>
      <tr><th scope="row">OpenCode · SWE-Pro V2</th><td>补丁解决率</td><td>100</td><td>99.6</td><td>−0.4</td></tr>
      <tr><th scope="row">RepoQA · ReactPy</th><td>代码定位准确率</td><td>100</td><td>100</td><td>0</td></tr>
      <tr><th scope="row">Society-of-Mind · MuSiQue</th><td>问答 F1</td><td>73.2</td><td>73.7</td><td>+0.5</td></tr>
      <tr><th scope="row">CAMEL · BroadQA</th><td>问答 F1</td><td>61.9</td><td>63.0</td><td>+1.1</td></tr>
    </tbody>
  </table>
</div>

按图面数字，两列都合计 656.0，除以八得 82.0。正向的 2.9 点恰好抵消负向的 2.9 点。三种编程工作流的等权均值从 98.90 降到 98.00。它们共用基准，不能当成三份独立的统计证据。第 3.2 节未在图边列出每组题量、逐题翻转和置信区间，这些高解决率只描述作者的工作流，不能当作公开榜单全量复现。

## 4.12 倍能换来多少额外任务

{% include paper-figure.html id="redknot-mla-fig-7" %}

图 7 每次运行一条完整的多步轨迹，按各自基线归一化。十个比值等权平均为 2.636，峰值 4.12 来自 OpenCode。图 8 另把每个请求的输出固定为 64 个 token，32 个同时到达时最多允许 16 个活跃，故时延还包含排队。图 9 则固定十分钟和并发 16，直接计数完成量。

{% include paper-figure.html id="redknot-mla-fig-9" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7、9 对读 · 第一数列为单轨迹 QPS 倍数，后两列为并发 16 时每十分钟完成数，末列按整数复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=22">图 7、9 对读 · 第一数列为单轨迹 QPS 倍数，后两列为并发 16 时每十分钟完成数，末列按整数复算 ↗</a></caption>
    <thead><tr><th scope="col">工作流</th><th scope="col">单轨迹</th><th scope="col">前缀缓存</th><th scope="col">跨前缀复用</th><th scope="col">增加</th></tr></thead>
    <tbody>
      <tr><th scope="row">Society-of-Mind</th><td>2.15×</td><td>315</td><td>542</td><td>227</td></tr>
      <tr><th scope="row">CAMEL</th><td>1.99×</td><td>271</td><td>439</td><td>168</td></tr>
      <tr><th scope="row">ChatDev</th><td>2.65×</td><td>296</td><td>443</td><td>147</td></tr>
      <tr><th scope="row">Pi Agent</th><td>2.87×</td><td>286</td><td>416</td><td>130</td></tr>
      <tr><th scope="row">OpenCode</th><td>4.12×</td><td>295</td><td>418</td><td>123</td></tr>
      <tr><th scope="row">RepoQA</th><td>3.11×</td><td>203</td><td>269</td><td>66</td></tr>
      <tr><th scope="row">Claude Code</th><td>2.55×</td><td>311</td><td>410</td><td>99</td></tr>
      <tr><th scope="row">GPT-Researcher</th><td>2.46×</td><td>310</td><td>388</td><td>78</td></tr>
    </tbody>
  </table>
</div>

八组分别计时。把完成数加总，2,287 变为 3,325，增幅 45.39%。先算各组相对增幅再平均，按图上整数为 45.0468%，正文报 45.1%。图 9 的个别百分比也和整数重算有末位差异，比如 OpenCode 为 123 ÷ 295 ≈ 41.69%，图标 41.8%。这里保留计数。**完成量没有区分成功与失败**，质量实验也没有覆盖完全相同的八组，不能直接折算成正确任务数。

## 单次长文抽取更容易暴露近似误差

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 11c 与第 3.7 节 · P1 长文问答，16K–128K。准确分数越高越好，首个 token 用时越短越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=25">图 11c 与第 3.7 节 · P1 长文问答，16K–128K。准确分数越高越好，首个 token 用时越短越好 ↗</a></caption>
    <thead><tr><th scope="col">全局恢复策略</th><th scope="col">重算比例</th><th scope="col">P1 ↑</th><th scope="col">首字秒数 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">跳过恢复</th><td>0%</td><td>36.76</td><td>9.80</td></tr>
      <tr><th scope="row">随机</th><td>13.3%</td><td>41.02</td><td>11.95</td></tr>
      <tr><th scope="row">CacheBlend</th><td>12.6%</td><td>48.36</td><td>13.75</td></tr>
      <tr><th scope="row">按层与区块选择</th><td>约 13%</td><td>57.32</td><td>11.45</td></tr>
      <tr><th scope="row">Deep3-Turbo</th><td>20.8%</td><td>68.16</td><td>18.80</td></tr>
    </tbody>
  </table>
</div>

相近预算下，按块选择比 CacheBlend 高 8.96 点，首字时间少约 16.7%。换用[第 4.2 节的全量重算](https://arxiv.org/pdf/2612.46785v1#page=27)作对照，作者按一位小数报 80.4 对 57.3，仍差 23.1 点。工具反馈有机会修正的多步任务和只读一次的抽取任务，应分开决定是否开启复用。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定 1017 权重和服务配置，按文件长度、角色前缀差异和工具反馈分层。逐题配对记录两种方案各自独赢的题数、总等待和成功任务成本。报告实测限于单机显存复用。跨节点传输、SSD 大规模换入及图 1 的商业价格估算需要另行验证。本文复算图表，未运行八卡服务。</p>

</div>
