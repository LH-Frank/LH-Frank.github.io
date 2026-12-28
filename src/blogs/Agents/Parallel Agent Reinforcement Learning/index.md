---
layout: post
title: "技术报告 Agents|Kimi K2.5: Visual Agentic Intelligence"
archive_title: "PARL｜多开一个智能体，真的能更快吗？"
description: "从关键步骤公式推算三种分工，对照 BrowseComp 的上下文管理基线和 WideSearch 的同分耗时。"
topic: Agents
lang: zh-CN
date: 2026-12-21 00:00:00 +0800
permalink: /blogs/agents/parallel-agent-rl/
---

Kimi Team · [Kimi K2.5 报告 v2，第 3 节和第 5.2 节](https://arxiv.org/pdf/2602.02276) · [技术报告解读](/technical-reports/kimi-k2-5/)

## Summary

要从十份年报提取同一个字段，再核对合并口径。让十个助手分别读一份，很可能缩短等待。让十个助手都查最难的同一张表，可能收到十份几乎相同的结果。Kimi K2.5 的 PARL 让负责分工的模型学习什么时候拆、拆给谁、如何汇总。理解它的训练信号，先要分清总步数和关键步骤。

## 领域问题

任务最后只返回一个成绩。漏掉了一家公司，可能因为主智能体根本没分配它，也可能因为助手读错表格，或汇总时去重失误。把相同的负反馈分给所有参与者，会连带惩罚已经交出正确结果的分支。所有参与者同时更新时，协调者还要不断适应助手能力的变化。

<div id="study" class="reading-point"></div>

## 研究动机

图 3 固定了一个训练边界。子智能体来自冻结的中间检查点，协调者可以动态创建角色、布置任务、接收结果。子智能体的输出作为环境观测，内部生成轨迹不进入这次策略优化。训练初期使用较小的子模型，再切换到较大的模型。冻结只在所用检查点内成立。

这个设计让实验更接近「现有执行者不变，能否学会更好的调度」。它仍然依赖助手的能力。若所有助手都用同一种错误方法读取合并报表，多分几个分支也无法补回缺失的信息。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="kimi-k2-5-fig-3" %}

### 怎样避免模型为了奖励空开任务

第 3 节把任务结果、创建并行分支的奖励、子任务完成率放在一起。开始时鼓励探索分工，避免协调者一直独自执行。只奖励创建，模型可以大量分派无意义任务，完成率项要求至少把子任务做完。两个辅助项的系数最终都退火到零，让任务结果决定后期优化。

合成训练题覆盖广泛检索、多条推理路径、长文档处理等。提示不直接命令模型并行，但题目本身偏向串行执行很难在预算内完成的工作。要把这个策略用于短问答，应该另外测量没有拆分价值的题目。

{% include paper-figure.html id="kimi-k2-5-fig-4" %}

### 同样的工作，有几步必须等

报告第 6 页对每个阶段先加主智能体步数，再加这一阶段最长分支的步数，最后跨阶段求和。设第一阶段派工用 1 步，第二阶段汇总用 1 步，所有助手同时启动，各步耗时相同。下表为自拟演算。

| 分支步数 | 总步骤 | 关键步骤 |
| --- | ---: | ---: |
| 8、2、2 | 14 | 10 |
| 4、4、4 | 14 | 6 |
| 8、2、2、2 | 16 | 10 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

第二行把长任务拆匀，节省了 4 个关键步骤。第三行只是加了一个短助手，工作总量反而增加。若第四份报告要等第一份提供名单，它就属于下一阶段，不能直接放进同一个最大值。真实检索里网络等待、生成长度和排队时间不同，关键步骤只是一种资源约束。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 4 和表 6 给 BrowseComp 留下三个参照点。带上下文管理的单体能排查一种替代解释，即协调者只是少背了许多无关历史。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="K2.5 表 4，BrowseComp 正确率（%）">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v2#page=12">K2.5 表 4，BrowseComp 正确率（%） ↗</a></caption>
    <thead><tr><th scope="col">执行方式</th><th scope="col">正确率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通单体</th><td>60.6</td></tr>
      <tr><th scope="row">单体加上下文管理</th><td>74.9</td></tr>
      <tr><th scope="row">Agent Swarm</th><td>78.4</td></tr>
    </tbody>
  </table>
</div>

BrowseComp 按最终答案是否正确计分。群体相对普通单体高 17.8 个点，换成带上下文管理的单体后只高 3.5 个点。这个差距说明基线很关键，无法把 14.3 个点直接解释成群体内部的记忆贡献。WideSearch 的同分耗时另测速度。 图 7 还在不同步数下与 Discard-all 比较。群体方案让助手保留本地历史，只把相关结果交回协调者，实际也改变了主上下文的压力。

WideSearch 图 8 固定条目级 F1，看达到目标要等多久。目标为 30%、50%、70% 时，标注的单智能体与群体耗时比分别约为 3.0、3.2、4.5。末项相当于群体方案用时约为单智能体的 22%。它没有给出完成同一题的全部设备时长。若后台同时占用更多资源，等待减少也可能伴随费用上升。

{% include paper-figure.html id="kimi-k2-5-fig-8" %}

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让单体和群体共用同一压缩器，分别固定总调用数与墙钟时间，记录重复检索率、答案命中率和最慢分支耗时。</p>

实际选型时，我会给各方案同样的总词元和搜索调用上限，另设一组只约束截止时间。前一组看成本固定时多找回了哪些条目，后一组看时间固定时多花了多少资源，并核对重复引用的来源。这里仅复算了论文差值与步骤示例，未运行多智能体任务。
