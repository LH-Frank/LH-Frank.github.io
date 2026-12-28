---
layout: post
title: "技术报告 Alignment|MiniMax-M4: Scaling Model Intelligence Under Compute Constraints"
archive_title: "MOPD｜每个领域抽一样多的题，学生就学得一样多吗？"
description: "从 MiniMax M4 采样 token 的对数概率差，算到轨迹留存率和各领域实际参与更新的 token 数。"
topic: Alignment
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /blogs/alignment/multi-teacher-on-policy-distillation/
---

MiniMax-M4 第 6.3 节 · arXiv 2612.11484v1 · [原文 PDF](https://arxiv.org/pdf/2612.11484v1)

## Summary

学生先行动，领域教师再对学生选择的 token 打分。比较各领域的学习机会，要同时看采样次数、轨迹留存率和有效长度。

## 领域问题

两位教师各负责一半题目。一位教修仓库，另一位教短问答。每轮各抽 100 题，就能让学生在两个领域平衡学习吗？[MiniMax M4](/technical-reports/minimax-m4/) 第 6.3 节把这个问题分成了三步。先决定谁生成轨迹，再看教师如何给单个动作打分，最后才知道一轮优化里各领域真正占了多少位置。

<div id="study" class="reading-point"></div>

## 研究动机

教师自己解题时，可能一开始就打开了正确文件。学生却先翻了两个无关目录。若只模仿教师的成功记录，学生很少看到如何从自己的错误状态回来。[广义知识蒸馏](/blogs/alignment/generalized-knowledge-distillation/)讨论过这种训练与生成时所见前缀的差异。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="minimax-m4-fig-2" %}

M4 的多教师在线蒸馏（MOPD）先由学生采样，保留提示、已生成内容、工具返回和环境观察。每条样本按领域交给一位专家。教师在完全相同的前缀上给已采出的 token 打分，不需要自己再运行一遍工具。多位教师分担不同样本，一条轨迹没有向所有教师投票。

{% include paper-figure.html id="minimax-m4-horizon" %}

### 同一个动作，为什么有时应该少学一点

按式 32，对已经采到的 token，取教师概率与采样时学生概率之比，再取自然对数。下面的概率是演算值。

| 教师概率 | 学生采样概率 | 对数概率差 | 在这条前缀下的信号 |
| ---: | ---: | ---: | --- |
| 0.6 | 0.2 | 约 +1.10 | 教师更支持该选择 |
| 0.2 | 0.2 | 0 | 该项没有差异 |
| 0.1 | 0.4 | 约 −1.39 | 教师更少做这个选择 |

式 33 将过大的正负差分别截断，避免少数分歧极大的 token 主导更新。式 34 另用 CISPO 限制当前策略与采样策略之间过大的重要性权重。前者针对师生分歧，后者针对采样后学生自身的变化。这两个比值的分子不同。

教师只需返回采样 token 的打分，省去了传输整张词表的分布。代价是这次观测只告诉学生已选动作相对受不受支持。若教师在学生误入的目录里也缺乏经验，一串大负值可能只是上下文偏离太远。这里没有任务是否最终通过验收的独立保证。

### 一半的题，八成的有效 token

沿用开头的假设，代码题有 60 条轨迹通过过滤，每条平均保留 4,000 个参与损失计算的 token。短问答有 100 条通过，每条 600 个。前者贡献 24 万，后者 6 万。按 token 汇总时，代码占 **80%**。这只是损失项数量的份额，实际梯度还受优势大小和方向影响。

报告第 6.3.2 节提到环境失败、打分失败、截断和过滤都会改变留存。训练过程中若某个领域一直追不上教师，先看留存轨迹及有效长度，再判断要不要增加采样。修复一个经常超时的评测环境可能比多抽一倍题更直接。

{% include paper-figure.html id="minimax-m4-length-gap" %}

<div id="comparison" class="reading-point"></div>

## 实验分析

### 更新惯性会让教师信号来不及纠偏吗

图 18 固定多教师蒸馏任务，比较 Muon 动量系数 0.95、0.80 和 0.50 下的平均对数概率差。先看补充文章给出的曲线，再用报告中的更新式解释。

{% include paper-figure.html id="minimax-m4-momentum" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="式 36 · 正交化前当前梯度的线性系数，本文复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.11484v1#page=42">式 36 · 正交化前当前梯度的线性系数，本文复算 ↗</a></caption>
    <thead><tr><th scope="col">动量 μ</th><th scope="col">1 − μ²</th><th scope="col">相对 0.95 的倍数</th></tr></thead>
    <tbody>
      <tr><th scope="row">0.95</th><td>0.0975</td><td>1.00</td></tr>
      <tr><th scope="row">0.80</th><td>0.36</td><td>3.69</td></tr>
      <tr><th scope="row">0.50</th><td>0.75</td><td>7.69</td></tr>
    </tbody>
  </table>
</div>

0.95 出现明显的早期下探，后期差距也更大。把动量降到 0.80 后，当前梯度的系数约增至原来的 3.69 倍。再降到 0.50，系数又翻了一倍多，两条曲线却进入接近的平台。系数描述该实现的更新过程，不能当成任务正确率，也不能据此为所有优化器选定同一个动量。

可以固定学生采样结束到更新开始的间隔，再调整动量。若早期下探仍在，采样滞后就不能单独解释它。这项检验尚未执行。

### 什么时候停止只教前缀

{% include paper-figure.html id="minimax-m4-fig-19" %}

图 19 先让学生学早期决策，再延长轨迹，补上末尾的检查和验证。值得同时记录前段与尾段的师生差、末轮验收率和每 GPU 小时的有效 token。前段差值收敛但末轮经常漏测时，继续只练开头几乎看不到目标行为。

三幅图把从第一步就跑完整轨迹作为基线。作者在图 19 下方给出按完整训练 GPU 小时归一的两个阶段。这里的“缩小八成”指学生与领域专家的初始分差减少了八成。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 19 与第 6.3.4 节 · 按完整轨迹训练的 GPU 小时归一，数值为作者概述">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.11484v1#page=43">图 19 与第 6.3.4 节 · 按完整轨迹训练的 GPU 小时归一，数值为作者概述 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">累计算力占比</th><th scope="col">相对领域专家</th></tr></thead>
    <tbody>
      <tr><th scope="row">首次延长前</th><td>约 10% 至 15%</td><td>已缩小约八成或更多初始差距</td></tr>
      <tr><th scope="row">逐步延长后</th><td>40% 以内</td><td>接近或略高于专家</td></tr>
      <tr><th scope="row">从头全长训练</th><td>100%</td><td>前两项仍低于专家</td></tr>
    </tbody>
  </table>
</div>

假设一次测试起点 60 分，专家 75 分。消除八成分差只需达到 72 分，并不等于 80% 的任务已经成功。图中 ProgramBench 的红线在末端仍略低于专家线。若上线要求必须追平专家，平均节省的 GPU 小时无法代替单域检查。

<div id="open-question" class="reading-point"></div>

另一种做法是像 [Nemotron-Cascade](/blogs/alignment/nemotron-cascade/) 那样，把各领域奖励依次交给同一个模型。两篇论文使用的模型、预算和任务不同。要比较方案，需要从相同初始权重出发，并把领域教师的训练也计入预算。这个对照尚未执行。
