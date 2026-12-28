---
layout: post
title: "技术报告 Evaluation|Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"
archive_title: "RLVR｜一次更容易答对，为什么试 256 次反而少解几题？"
description: "NeurIPS 2025 最佳论文亚军。对照六种算法与三个训练检查点，区分单次命中率、覆盖率和真实的选答能力。"
topic: Evaluation
lang: zh-CN
date: 2026-12-21 00:00:00 +0800
permalink: /blogs/evaluation/rlvr-pass-at-k/
---

Yang Yue、Zhiqi Chen、Rui Lu 等 · [NeurIPS 2025 主会 Best Paper Runner-up](https://neurips.cc/virtual/2025/awards_detail) · [会议版论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/537d5aa768c2d534016a4d06f87bc8fb-Paper-Conference.pdf) · [论文集条目](https://proceedings.neurips.cc/paper_files/paper/2025/hash/537d5aa768c2d534016a4d06f87bc8fb-Abstract-Conference.html)

## Summary

假设有两道题。训练前，模型答对每题的概率都是 10%。训练后，一题升到 60%，另一题降到千分之一。随机做一次，平均正确率从 10% 涨到 30.05%。每题各给 256 次机会，只要答对一次就算覆盖，结果却从接近 100% 降到约 61.3%。

这是本文构造的两题算例。它解释了论文里看似矛盾的两条曲线。**模型可以把大部分概率集中到已经比较会做的题上，同时让另一些题的正确解变得更难采到。** 仅凭两条曲线的交叉，无法判断那条低概率解法已经消失。

## 领域问题

可验证奖励强化学习（RLVR）用答案核验器或测试用例反馈结果。用户只提交一次答案时，最关心单次成功率。研究训练是否扩大了解题范围时，还想知道多给一些机会后，模型有没有可能找到正确路径。这两个问题使用不同的统计量。

<div id="study" class="reading-point"></div>

## 研究动机

多数投票会把少数正确答案淘汰，另训一个打分器也会引入排序误差。作者改问候选集合里有没有通过验证的解答。这相当于评估时可以查标准答案。产品没有同样可靠的验证器时，就算 256 个候选里有一个正确，也未必能把它交给用户。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="rlvr-pass-at-k-fig-1" %}

### 用同一批候选计算多种预算

附录 A.2 对每道题先生成 n 条回答，其中 c 条正确。从中无放回地取 k 条，全错的组合数是 C(n−c, k)，总组合数为 C(n, k)。用 1 减去两者的比值，再对题目取平均，即得 pass@k 的估计。

例如 8 条里答对 2 条，抽 1 条的命中率是 25%。抽 2 条时，28 种组合中有 15 种全错，因此命中率为 13/28，约 46.4%。抽满 8 条时，这道题计 1 分。它和八条全对的题得到同一分数，稳定性差异只有在较小的 k 上才显出来。

开头的例子假定独立重复生成，用已知单次成功概率 p 计算 1 − (1 − p)ᵏ。千分之一的成功概率在 256 次下约有 22.6% 的命中机会。必须先按题计算再平均。把两道题的平均成功率代入，会把那道几乎采不到解的题藏起来。

### 看检查点，再看算法

第 4.3 节统一在 VeRL 中实现六种算法，移除 KL 项，每批 256 个提示，每个提示采样 8 条，训练时单条上限 8,192 词元。Omni-MATH-Rule 划出 2,000 道训练题、821 道同分布测试题，另用 MATH500 检查跨数据集迁移。训练时的 8 条与评估时的 256 条承担不同职责。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="rlvr-pass-at-k-fig-2" %}

附录表 4 的 Omni-MATH 测试集给出了同一条 GRPO 训练轨迹。最后一列另取分布外测试，三列均按百分数读。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 4 · Qwen2.5-7B 在同域和跨域测试上的 pass@k ↑">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/537d5aa768c2d534016a4d06f87bc8fb-Paper-Conference.pdf#page=21">附录表 4 · Qwen2.5-7B 在同域和跨域测试上的 pass@k ↑ ↗</a></caption>
    <thead><tr><th scope="col">Qwen2.5-7B</th><th scope="col">同域 @1</th><th scope="col">同域 @256</th><th scope="col">MATH500 @256</th></tr></thead>
    <tbody>
      <tr><th scope="row">基座</th><td>10.2</td><td>69.1</td><td>96.2</td></tr>
      <tr><th scope="row">150 步</th><td>25.1</td><td>68.3</td><td>97.2</td></tr>
      <tr><th scope="row">300 步</th><td>27.1</td><td>66.6</td><td>96.0</td></tr>
      <tr><th scope="row">450 步</th><td>28.3</td><td>63.9</td><td>95.4</td></tr>
    </tbody>
  </table>
</div>

从基座到 450 步，同域 pass@1 提高 **18.1 个百分点**，pass@256 降低 **5.2 个百分点**。把 5.2% 乘以 821 约等于净少覆盖 43 题，但不能由净差判断具体失去哪些题、又新解出了哪些题。分布外 150 步的结果甚至比基座高 1 分。

### 换一种训练算法，覆盖率仍然下降吗？

把基准固定在 Omni-MATH 测试集，把预算固定在每题 256 次，换用附录表 3 中另外三种更新方法。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 3，Omni-MATH 测试集 pass@256（%）">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/537d5aa768c2d534016a4d06f87bc8fb-Paper-Conference.pdf#page=21">附录表 3，Omni-MATH 测试集 pass@256（%） ↗</a></caption>
    <thead><tr><th scope="col">更新方式</th><th scope="col">至少一条正确 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">基座</th><td>69.1</td></tr>
      <tr><th scope="row">Reinforce++</th><td>69.7</td></tr>
      <tr><th scope="row">PPO</th><td>69.2</td></tr>
      <tr><th scope="row">RLOO</th><td>69.2</td></tr>
    </tbody>
  </table>
</div>

Omni-MATH 的一条训练轨迹到 450 步时只剩 63.9%，但附录里三个算法都略高于基座。0.1 个百分点的优势可能落在抽样波动内。pass@256 默认有人能挑中正确答案，实际部署若只能提交一次，还取决于选答器。 六种算法在 MATH500 上的这一列也都略高于 96.2，不能从一条训练曲线推论所有算法都会缩小覆盖面。

### 答案蒙对和真正解出，怎么分

第 3.1 节人工检查了 GSM8K 中成功率大于零且低于 5% 的难题。基座命中的 25 题里有 24 题至少出现一次有效推理，强化学习模型相应为 23/25。这项抽查支持低概率正确路径确实存在，范围只覆盖特定子集。图 7 还给出从更强教师蒸馏的模型，其曲线在图示范围内持续高于基座。引入教师轨迹改变了训练信息的来源。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把题目分成新解出、仍能解、丢失和始终未解四组，独立重复采样，再用同一个盲选器测这些组的最终命中率。</p>

若要研究训练有没有带来新解法，我会保存每题的候选和判分，拆成两者都解出、仅基座解出、仅训练后解出、都未解出四组。只在后两组追加采样会改变组间预算，应给两个模型对称追加，并请人盲审推理路径。线上另报真实选择器选出的正确率和总生成量。本文复算了组合数、概率和表格差值，未训练或调用模型。若任务允许多个合理答案，还应检查[多抽几次究竟得到了多少种不同想法](/blogs/evaluation/artificial-hivemind/)。
