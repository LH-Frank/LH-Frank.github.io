---
layout: post
title: "技术报告 Agents|Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises"
description: "用一个三段轨迹复算损失权重，区分异步过滤、上下文替换和低质量步骤掩码。"
archive_title: "智能体训练｜历史压成摘要后，前面的动作还算数吗？"
topic: Agents
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/agents/rollout-episodes/
---

Korea Telecom · [arXiv:2612.37199v1](https://arxiv.org/abs/2612.37199v1)，图 6、第 5.1–5.2 节、第 8.6 节 · [Mi:dm K 3.0 Pro](/technical-reports/midm-k-3-pro/)

## Summary

一个智能体查完前十张工作表，把结果写成摘要，接着处理剩下两张。若只训练最后一份对话，前十张的查找和摘要动作就消失了。KT 把整次任务保留为一个评分单位，每次上下文被改写时切出新的训练序列，再按各段有效生成词元数合并。

## 领域问题

这里有两个容易改变样本权重的环节。第一个发生在任务之间，短任务先返回，可能占满最先更新的几个批次。第二个发生在任务内部，需要反复压缩上下文的长任务会产生多段记录。若每段都按一整题算，分段多的题反而获得更多权重。

<div id="study" class="reading-point"></div>

## 研究动机

设一批希望同时看到 4 道指令题和 4 道工具题。采样端各发出 8 组，过滤全对、全错等组后还剩 6 组和 2 组。照完成顺序取完，工具题占比从计划的 50% 降到 25%。重新排队能延后部分指令题，无法凭空产生另外两组有效工具题。运行时还需要记录队列等待和数据供给。

<div id="mechanism" class="reading-point"></div>

KT 在图 6 中把组批放到打分和过滤之后。在线通过率用来估计同一任务里的题目难度。组内全对或全错的样本被排除，余下的按任务、难度和生成长度组织。图中没有给出队列不足时具体等多久，前面的数字用于展示约束。

{% include paper-figure.html id="rollout-episodes-fig-6" %}

## 方法分析

一轮从接题到终止的完整尝试叫 rollout，内部连续使用同一段历史的部分叫 episode。普通工具返回追加到末尾时可以留在同一段。摘要替换、删除或修改旧记录会改变模型实际看到的前缀，此时开始新段。

拿工作表任务举例。第一段读数据并生成摘要，第二段基于摘要写入结果，随后旧记录被编辑，第三段重试并交付。把所有历史拼在一起，会让重试看到当时已被删除的原始表格。只留末段，又失去了生成摘要的学习信号。

| 序列 | 新生成词元 | 有效权重 | 假设段均损失 |
| --- | ---: | ---: | ---: |
| 检索与摘要 | 60 | 60% | 0.2 |
| 写入 | 30 | 30% | 0.4 |
| 重试 | 10 | 10% | 1.0 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

工具返回和复制到下一段的历史只作条件，损失掩码为零。若把三段等权，结果是 0.533。按有效生成词元加权则为 0.6 × 0.2 + 0.3 × 0.4 + 0.1 × 1.0 = **0.34**。把第一段再拆成两段，只要各位置的损失和掩码保持不变，总值仍为 0.34。

为此，系统保留每次调用真实的输入、生成词元、行为策略的对数概率、权重版本和训练掩码。整次尝试只取得一份归一化优势，摘要与重试也分享这份信号。这个设计避免重复计数，但任务失败时，单靠这个标量仍难判定最早犯错的是检索、摘要还是写入。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 6 在 Nano 30B-A3B 上固定公开数据源、全局批量 512 和余弦学习率计划，改变是否筛选轨迹。筛选器检查参数规范和行动质量，也可以只屏蔽不合格的步骤。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="KT 表 6，Nano 30B-A3B，函数调用评测分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37199v1#page=18">KT 表 6，Nano 30B-A3B，函数调用评测分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">监督轨迹</th><th scope="col">BFCL v2</th><th scope="col">BFCL v3</th></tr></thead>
    <tbody>
      <tr><th scope="row">筛选前</th><td>35.53</td><td>29.02</td></tr>
      <tr><th scope="row">筛选后</th><td>38.18</td><td>31.20</td></tr>
    </tbody>
  </table>
</div>

BFCL 比较工具选择和参数调用，两个版本的提升分别为 2.65 和 2.18 分。KT 的 Nano 对照固定数据源和训练计划，改变的是监督样本筛选。即使两列都提高，也没有测到强化学习队列是否缓解了长任务采样不足。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　对同一批轨迹人为增加摘要切点，保持生成词元与掩码一致，核对每题损失及梯度是否保持不变。再独立改变返回顺序测试组批偏差。 另查压缩后的动作能否读到已被移除的原文，避免把上下文泄漏误认作恢复能力。</p>

本文只验证了加权算例，没有在 KT 训练系统上执行这组测试。
