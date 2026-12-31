---
layout: page
title: "技术报告 DeepSeek|DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression"
description: "分开核算全局缓存、滑动窗口和持久化成本，再看长上下文评测。"
model: DeepSeek
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /technical-reports/deepseek-v4-1-flash/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

DeepSeek-AI · 2026-12-14 获取 · 官方模型仓库技术报告 · [原文 PDF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf)

<div id="study" class="reading-point"></div>

按 100 万个 token 算，890 字节乘以一百万，约为 890 MB，折合 849 MiB。这个数回答的是**一条序列随上下文增长的全局 KV 占用**。要用它决定一张卡可以并发几条请求，还得加上局部窗口、模型权重、批处理工作区和服务端的分配开销。

[DeepSeek 官方模型页](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)所附报告把三个经常混用的成本分开了。本文对应 V4.1-Flash 原报告，未将其他日期的权重更新视为同一轮实验。

<div id="mechanism" class="reading-point"></div>

## 一次工具调用回来，哪些层要重新算

{% include paper-figure.html id="deepseek-v4-1-flash-fig-3" %}

设智能体读完仓库后，又收到一大段测试输出。旧前缀能否命中缓存，决定了这次要预填充多少 token。第 2.2 节的因果编码器与解码器（CED）把 40 层平分。前 20 层照常按因果顺序处理输入，后半段全局注意力需要的 KV 可以从第 20 层输出投影得到。这样，新输入的大部分位置就能省去穿过整个解码器的成本。

局部路径还有一个例外。每层的滑动窗口要用该层自己的状态，刚生成第一个字时就需要窗口内的历史。第 3.2.2 节让解码器补算最近一个窗口，重放时截掉越过起点的局部依赖。提示长度远大于窗口时，大头是前半网络的计算。报告给出的每 token 激活参数为预填充 8B、解码 16B，二者不能直接替代真实的首字等待时间。

## 三笔账分别省在哪里

{% include paper-figure.html id="deepseek-v4-1-flash-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="技术报告 · 区分全局、滑窗与跨轮状态">
  <table>
    <caption class="evidence-note"><a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf#page=8">技术报告 · 区分全局、滑窗与跨轮状态 ↗</a></caption>
    <thead><tr><th scope="col">对象</th><th scope="col">省下的存储</th><th scope="col">剩下的成本</th></tr></thead>
    <tbody>
      <tr><th scope="row">全局 KV</th><td>跨层共享，主 KV 用 FP4</td><td>首次索引仍要扫描</td></tr>
      <tr><th scope="row">层内滑窗</th><td>局部 KV 使用 FP8</td><td>随层数和并发增长</td></tr>
      <tr><th scope="row">跨轮持久化</th><td>长期保留全局状态</td><td>缺失局部状态时重放</td></tr>
    </tbody>
  </table>
</div>

全局路径共享主 KV 和索引键，主 KV 经过量化感知训练再以 FP4 保存。滑窗仍在各层独立计算。跨轮复用时，编码器的局部状态可以短期缓存，缺失后再重放，命中的前缀边界就可能影响恢复出的隐藏状态。

报告首页给出的两个比例都以 V4-Flash 为参照。常驻高带宽显存的全局 KV 降到约四分之一，持久化 KV 降到约八分之一。后者还受滑窗存储策略影响，两个比例不能连乘。至于同一份 KV 怎样让不同层读出不同证据，见 [CSA2 的三种读取方式](/blogs/long-context/csa2/)。

<div id="comparison" class="reading-point"></div>

## 压缩后能否继续读懂长文

表 1 用统一评测框架比较基础模型。以下两行都用精确匹配，列名省略 Base。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 三个基础模型的精确匹配得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf#page=24">表 1 · 三个基础模型的精确匹配得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">V4-Flash</th><th scope="col">V4-Pro</th><th scope="col">V4.1-Flash</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMLU-Pro，5-shot</th><td>68.3</td><td>73.5</td><td>74.1</td></tr>
      <tr><th scope="row">LongBench-V2，1-shot</th><td>44.7</td><td>51.5</td><td>45.2</td></tr>
    </tbody>
  </table>
</div>

对照 V4-Flash，同档升级在 MMLU-Pro 知识题上增加 5.8 分，在 LongBench-V2 长文上只多 0.5。换成 V4-Pro 来检验能否替代大模型，前者仍高 0.6 分，后者却低 6.3 分。模型规模、45T token 多模态预训练和架构一起变化，这张表无法量出 FP4 或重放分别损失多少。

## 2026-12-15 补记 · 1214 版的工具调用与耗时

[DeepSeek-V4.1-Flash-1214 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md)更新了任务表现和用时。该版本仓库未见独立架构报告。下面只比较模型卡中的两个发布版本，不能从这些成绩判断 KV 压缩方案有无改变。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="官方 1214 模型卡 · 同表两个版本的编程任务成绩">
  <table>
    <caption class="evidence-note"><a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md">官方 1214 模型卡 · 同表两个版本的编程任务成绩 ↗</a></caption>
    <thead><tr><th scope="col">模型卡中的任务</th><th scope="col">1017</th><th scope="col">1214</th></tr></thead>
    <tbody>
      <tr><th scope="row">Terminal-Bench 4.1</th><td>39.2</td><td>61.1</td></tr>
      <tr><th scope="row">Terminal-Bench Science 0.1</th><td>11.3</td><td>46.5</td></tr>
      <tr><th scope="row">OSWorld V2.1 离线子集</th><td>74.9</td><td>83.3</td></tr>
    </tbody>
  </table>
</div>

卡片注明 1214 的编程智能体评测使用 Claude Code。OSWorld 这两个带星号的成绩均来自 82 个无需联网的任务。同表中没有星号的成绩引自各方报告，不能据此排列离线子集名次。

[官方耗时图](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/assets/dsv41_pareto.png)右图横轴是完成任务的小时数，纵轴是 pass@1。按图估读，Terminal-Bench 4.1 的 Max 档从约 1.46 小时降至约 0.97 小时，同时得分提升。左图的 DeepSWE v1.1 则给了一个反例，1214 从 High 调到 Max 多花时间，图上得分没有继续上升。

作者称两版总输出长度相近，1214 会并行调用工具，从而减少等待轮次。例如两次独立读取各需 3 秒和 5 秒，忽略调度开销，串行要等 8 秒，同时发起只等 5 秒。若第二次依赖第一次的返回值，就省不了这 3 秒。这是时间演算，模型卡没有给出同一权重关闭并行调用的消融。要估计并行本身的贡献，还应固定执行框架和工具延时。可对照 [MiniMax Code 的执行框架实验](/technical-reports/minimax-code/)。

<div id="open-question" class="reading-point"></div>

要验证缓存策略，我会固定权重、题目和解码设置，把同一条长输入分别做完整前向、不同前缀边界的缓存命中及局部状态丢失后的重放，记录首个输出位置的概率分布差异、证据引用正确率和首字延迟。这项验证尚未执行。报告明确重放是近似计算，即使平均质量接近，也应单独检查窗口边界附近的例子。

延迟以外还要记峰值显存。若局部缓存缺失时的瞬时工作区很大，按持久化 KV 体积推算的并发数就会偏高。

[小红书的 REDKNOT-MLA 实验](/technical-reports/redknot-mla/)在 1017 权重上更换了推理缓存策略。它给出了不同角色反复读取同一文件的对照，不能直接外推到 1214 权重。

</div>
