---
layout: post
title: "技术报告 Agents|Meet Kimi K3.2 Flash, Our First Flash Model for Everyday Work"
archive_title: "Pro 和 Flash 分工｜四个助手并行，谁来付复核成本？"
description: "用四张图表推算并行耗时、整批正确率和执行费用，给出需要升级复核的条件。"
topic: Agents
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /blogs/agents/kimi-pro-flash/
---

Moonshot AI · [Kimi K3.2 Flash 发布博客，2026-12-22](https://www.kimi.com/en/blog/kimi-k3-2-flash) · [成绩表解读](/technical-reports/kimi-k3-2-flash/)

## Summary

让四个助手各读一张图，再由主助手写结论。前三张图很快读完，第四张图把累计值当成当月值，复核时只能重读。最慢的一支决定初次等待多久，复核规则决定能否把这组结果交出去。

Kimi 建议用 K3.1 Pro 分解任务与复核，让 K3.2 Flash 并行执行。下文给出一组可复算的调度例子。时长、输入规模和正确率都是假设，单价取自发布公告。

## 领域问题

[早期 Kimi 的 PARL](/blogs/agents/parallel-agent-rl/)研究如何训练协调者。此次公告描述了两种模型如何协作，未公布 Flash 的协调训练目标。要判断这种组合是否值得用，先得把任务依赖、费用和交付条件写清楚。

<div id="study" class="reading-point"></div>

## 研究动机

若四张图独立，四个助手可以并发。如果第四张图要先拿到前三张的汇总值才能确定查询范围，它就必须等待。即使任务独立，主助手也需要拿到足够证据去发现读错单位的情况。只回传四个最终数字，复核时很可能省不了重新读图的时间。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 把总工作量与等待时间分开

{% include paper-figure.html id="kimi-k2-5-fig-3" caption="这是早期 Kimi K2.5 报告中的并行调度示例。它用来说明谁分派任务、谁在等待。K3.2 Flash 公告只给出与 Pro 分工的建议，下面的时长由本文设定。" %}

假设规划用 6 秒，四个执行任务各用 12、15、18、27 秒，复核用 10 秒。忽略排队、网络和重试，保持各阶段耗时不变。

| 安排 | 执行部分的计算 | 总耗时 |
| --- | --- | ---: |
| 依次执行 | 12 + 15 + 18 + 27 | 88 秒 |
| 四支独立 | 四个时长的最大值 27 | 43 秒 |
| 第四支等前三支 | 18 + 27 | 61 秒 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

四支独立时加速约为 2.05 倍。若第四支在复核后还需要单独重做 27 秒，再复核 10 秒，合计就是 80 秒。这时再多开一个执行助手，也不能缩短已经串起来的返工过程。

### 让复核者能够定位错误

给每支分配一张图和固定的问题，要求返回页码、横坐标、图例、数值、单位和是否累计。主助手先检查时间粒度与单位，再检查加总是否满足图中可见的约束。若两个图的统计范围不同，就暂停合并并只重看冲突项。涉及文件的任务还应限制每个执行者可读写的目录。

<div id="comparison" class="reading-point"></div>

## 实验分析

公告给出的每百万词元单价为普通输入 0.30 美元、缓存命中输入 0.006 美元、输出 1.20 美元。假设四支各用 12,000 输入和 1,000 输出词元，普通输入合计 0.0144 美元，输出 0.0048 美元，Flash 部分合计 **0.0192 美元**。

若输入全部命中，读取与输出相加为 0.005088 美元，下降 73.5%。公告所说的 98% 只针对命中部分的输入单价。四张不同的图很难让全部输入复用，这个极端例子也没计缓存写入、Pro 的规划和复核费用。完整报价还需要这些用量。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="发布时单价代入正文四支假设负载，美元，不含 Pro 及缓存写入费，非服务实测">
  <table>
    <caption class="evidence-note"><a href="https://www.kimi.com/en/blog/kimi-k3-2-flash">发布时单价代入正文四支假设负载，美元，不含 Pro 及缓存写入费，非服务实测 ↗</a></caption>
    <thead><tr><th scope="col">输入命中率</th><th scope="col">输入费用</th><th scope="col">输出费用</th><th scope="col">Flash 总计</th></tr></thead>
    <tbody>
      <tr><th scope="row">0%</th><td>0.014400</td><td>0.004800</td><td>0.019200</td></tr>
      <tr><th scope="row">50%</th><td>0.007344</td><td>0.004800</td><td>0.012144</td></tr>
      <tr><th scope="row">100%</th><td>0.000288</td><td>0.004800</td><td>0.005088</td></tr>
    </tbody>
  </table>
</div>

按公告单价和正文负载，输入命中一半只会使 Flash 总费用下降 36.75%，因为输出照常计价。若每次返工一支且不命中缓存，执行成本是 0.0048 美元。额外复核带来的平均节省还要乘以它实际避免的返工次数。

假设每支一次做对的概率都是 95%，错误彼此独立，四支必须全对才交付，整批一次通过率就只有 0.95 的四次方，约 81.45%。若希望整批达到 95%，同样假设下单支约需 98.73%。共享同一条误导性指令会让错误相关，此时应该直接统计整批正确率。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　同批图表随机分配给全部复核和冲突才复核两组，盲验遗漏错误。先匹配交付质量，再比较每个合格成品的总费用与等待时间。</p>

实际评测可同时跑单模型、混合串行、混合并行三组，固定图表与总输出上限，记录每个合格结果的总费用、首轮全对比例和第 95 百分位耗时。本文只核算了示例，未实测服务性能。
