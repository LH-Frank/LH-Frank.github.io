---
layout: post
title: "技术报告 Alignment|Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models"
archive_title: "Nemotron-Cascade｜按顺序做强化学习，模型忘了什么？"
description: "NeurIPS 2026 最佳论文。追踪统一 8B 模型的六个检查点，观察偏好、约束与代码能力如何相互影响。"
topic: Alignment
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /blogs/alignment/nemotron-cascade/
---

NeurIPS 2026 Best Paper · 精读 arXiv 2512.13607v2 · [原文 PDF](https://arxiv.org/pdf/2512.13607v2)

## Summary

在统一 8B 模型上，先训练偏好让指令约束分数掉了 20.7 分，随后专门训练约束又追回 40.3 分。只看最终成绩会漏掉中途的冲突。

## 领域问题

给模型一条要求，只写三行、每行八个字，同时准确概括材料。偏好评审可能喜欢一段完整的解释，格式检查器却会给第四行判错。把两套奖励加权相加，首先得决定多解释一句值不值得违规。Nemotron-Cascade 选择先后训练，冲突因此变成一个可以实测的问题。**教完下一门课，上一门还剩多少？**

本文对应 [NeurIPS 2026 主会最佳论文](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)，数值取自作者 2026 年 3 月 27 日更新的预印本。下文始终读统一 8B 这一列，以免将纯推理模型的实验拼进来。

<div id="study" class="reading-point"></div>

## 研究动机

一道数学题可以核验末尾的答案，软件修复却需要准备仓库、执行测试，再判断补丁有没有引入新的失败。一起训练时，快慢环境共享采样预算，难以区分是某种奖励起作用，还是便宜的题更容易占满一批数据。按领域顺序训练可以给每一阶段配不同的验证器、长度和采样方式，也留下了检查先前能力的机会。

<div id="mechanism" class="reading-point"></div>

## 方法分析

图 2 从监督微调出发，先做基于人类偏好的强化学习（RLHF），再训练指令约束（IF-RL），随后依次练数学、程序题和软件工程。这个顺序还有一个动机。先减少重复和冗长输出，在固定生成长度里，后续的推理有更多机会走到可以验证答案的那一步。

{% include paper-figure.html id="nemotron-cascade-fig-2" %}

<div id="comparison" class="reading-point"></div>

## 实验分析

### 看六个检查点，比只看首尾多发现了什么

下表重排论文表 2、4、5、6、7、8。IFEval 使用非思考模式，其他列用思考模式。ArenaHard 由 GPT-4 Turbo 评判，IFEval 用严格的整条提示判定，后者与 LiveCodeBench v6 均为 avg@8，SWE-bench Verified 为 avg@4。各列都是分数，宜纵向看同一任务。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2、4–8 · 统一 8B 模型六个阶段的逐项成绩">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2512.13607v2#page=14">表 2、4–8 · 统一 8B 模型六个阶段的逐项成绩 ↗</a></caption>
    <thead><tr><th scope="col">刚完成的阶段</th><th scope="col">ArenaHard</th><th scope="col">IFEval</th><th scope="col">代码 v6</th><th scope="col">SWE</th></tr></thead>
    <tbody>
      <tr><th scope="row">监督微调</th><td>70.0</td><td>70.8</td><td>56.7</td><td>26.1</td></tr>
      <tr><th scope="row">偏好</th><td>90.1</td><td>50.1</td><td>67.2</td><td>28.2</td></tr>
      <tr><th scope="row">指令约束</th><td>88.0</td><td>90.4</td><td>66.7</td><td>28.3</td></tr>
      <tr><th scope="row">数学</th><td>87.0</td><td>92.1</td><td>67.4</td><td>30.6</td></tr>
      <tr><th scope="row">程序题</th><td>87.8</td><td>90.7</td><td>71.5</td><td>31.6</td></tr>
      <tr><th scope="row">软件工程</th><td>87.9</td><td>90.2</td><td>71.1</td><td>37.2</td></tr>
    </tbody>
  </table>
</div>

第一处转折发生在 RLHF。偏好分数提高 20.1 分，约束分数却下降 20.7 分。IF-RL 又把后者抬高 40.3 分，代价是偏好分数回落 2.1 分。只对比开头和结尾，会以为两项一直都在变好。

进入数学阶段后，两列分别变化 −1.0 和 +1.7 分。IFEval 已经超过第一次下跌前的水平，仍需逐题检查原来能遵循的约束有没有恢复。若新通过了另一批题，总分上升也可能伴随旧技能流失。

第二处转折更小，却直接影响停止训练的决定。从程序题切到软件工程后，SWE 增加 5.6 分，代码 v6 回落 0.4 分。若读者要部署的是自动修仓库的模型，最后一个阶段很有价值。若只做算法题，0.4 分的差额还需用重复评测估计波动，不能据此宣告发生了遗忘。

### 恢复指令遵循靠了什么

第 4.4 节说明了一个细节。统一模型先在两种模式做 RLHF，再**只在非思考模式做 IF-RL**。单纯检查字数或列表项数，可能鼓励内容空洞但格式无误的答案。把规则奖励放在更短的回答模式里，作者希望减少这种取巧。纯思考模型走另一条路，把人类偏好和规则结果共同用于奖励。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4、5 · 同一模型从 RLHF 到 IF-RL 的变化，两个指标都希望提高">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2512.13607v2#page=21">表 4、5 · 同一模型从 RLHF 到 IF-RL 的变化，两个指标都希望提高 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">IFEval 前 → 后</th><th scope="col">ArenaHard 前 → 后</th></tr></thead>
    <tbody>
      <tr><th scope="row">8B 纯思考</th><td>45.5 → 83.3</td><td>89.9 → 86.3</td></tr>
      <tr><th scope="row">8B 统一</th><td>50.1 → 90.4</td><td>90.1 → 88.0</td></tr>
      <tr><th scope="row">14B 纯思考</th><td>56.2 → 81.3</td><td>93.1 → 90.2</td></tr>
    </tbody>
  </table>
</div>

三行都出现约束得分恢复、偏好得分下降的现象。纯思考的 14B 模型起点最高，IFEval 增加 25.1 分，仍比统一 8B 少 15.2 分。两条路线连回答模式和奖励设计都不同，不能只靠这个分差判断哪种模型更会执行指令。

统一 8B 在思考模式也取得 85.3 的 IFEval 分数。它可以用来讨论跨模式迁移，但不能拿来替换表中的非思考模式 90.4。作者还提到倒序尝试效果更差，正文未给所有排序在相同算力下的完整比较。

### 如果训练时不跑测试，奖励应该怎么给

软件修复阶段还要解决一个成本问题。对每个候选补丁都运行测试很慢，作者尝试用候选与人工补丁的相似度作为训练奖励。词面相似度比较改动文本，语义相似度由 Kimi-Dev-72B 判断。表 12 另取一个尚未经过数学或代码强化学习的 14B 检查点，所以这里的分数应与同表初始行比较。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 12 · SWE-bench 解决率（%）↑，两种奖励均未对低分清零">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2512.13607v2#page=35">表 12 · SWE-bench 解决率（%）↑，两种奖励均未对低分清零 ↗</a></caption>
    <thead><tr><th scope="col">训练奖励</th><th scope="col">给定文件 avg@4</th><th scope="col">检索前四 avg@4</th><th scope="col">检索前四 pass@4</th></tr></thead>
    <tbody>
      <tr><th scope="row">初始模型</th><td>41.7</td><td>38.8</td><td>54.4</td></tr>
      <tr><th scope="row">词面相似度</th><td>42.6</td><td>41.2</td><td>54.0</td></tr>
      <tr><th scope="row">语义相似度</th><td>43.0</td><td>42.3</td><td>56.4</td></tr>
    </tbody>
  </table>
</div>

给定正确文件时，语义奖励比词面奖励多 0.4 个百分点。让系统自行找出四个候选文件后，差距扩大到 1.1 个点。这里都取四次生成的平均解决率。改看四次里至少修好一次的 pass@4，词面奖励相对初始模型反而少了 0.4 个点。平均命中更多次，可能只是反复修好了同一批题。要检验系统能否覆盖新的故障，得看每道题从零次成功变成至少一次成功的数量。

### 怎样区分遗忘、格式变了和预算不够

<div id="open-question" class="reading-point"></div>

建议保存每个检查点对同一组问题的输出，把失败分成三类。答案仍对但格式错，输出被截断，以及格式正确但推理错。随后固定总生成 token 和验证器运行时间，对比联合训练、原顺序和交换偏好与指令两步的训练。每题在各检查点之间配对，报告退步和恢复的样本数。这项设计尚未执行。

可把兼有内容偏好和明确格式要求的提示单列出来，报告两项同时达标的比例。分别算两张榜单的均值，无法回答用户能不能一次拿到合用的输出。

这篇论文给出了顺序训练能工作的一条具体路径，也展示了哪两种能力曾发生明显冲突。另一条路径是让多个领域先各自训练，再把它们的判断教给同一学生，见 [MiniMax M4 的多教师蒸馏](/blogs/alignment/multi-teacher-on-policy-distillation/)。
