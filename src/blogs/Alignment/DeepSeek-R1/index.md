---
layout: post
title: "DeepSeek-R1｜冷启动解决了哪些纯强化学习没有解决的问题？"
description: "用阶段检查点比较解题准确率、语言一致性和指令遵循。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/deepseek-r1/
---

<div id="study" class="reading-point"></div>

## 答案可验证，表达却未必合用

数学验证器可以判断末尾数字是否正确，却不一定关心中途换了几次语言，也未必检查用户要求的长度。R1-Zero 从基础模型直接做强化学习，让人观察在缺少推理示范时哪些行为能由奖励推动。其结果同时暴露了可读性和语言混杂问题。

<div id="mechanism" class="reading-point"></div>

## 哪些阶段改变了奖励，哪些阶段改变了示范

{% include paper-figure.html id="deepseek-r1-fig-2" %}

正式 R1 的路线加入少量冷启动样本，再做推理强化学习，用筛选出的推理与通用数据开展监督训练，最后继续针对多种任务优化。示范可以提高某种回答形式一开始被采样到的概率，验证器则帮助模型区分哪些尝试真的成功。

R1-Zero 从基座直接做强化学习，适合观察只有可验证信号时模型能自己摸索出什么。正式路线中的拒绝采样把前一轮高质量回答变成下一阶段示范，最后一轮又把通用偏好纳入训练。这些步骤会改变模型最常采到的回答形式。

**谁负责生成下一轮训练材料。** 推理强化学习先改变候选答案出现的概率，拒绝采样再从候选中挑示范，监督训练把这些示范写入新的策略。若某类正确解法在采样时一次都没出现，筛选器再准也选不到。要追踪这一步的损失，应同时看候选中至少一次答对的覆盖率和筛选后保留正确解法的比例。

<div id="comparison" class="reading-point"></div>

## 为什么表 3 要同时看两行

论文 v2 表 3 把阶段检查点放到同一批评测上。IF-Eval 严格分要求一条提示的全部约束都满足，AIME 的 pass@1 衡量一次作答成功率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="v2 表 3 · 严格指令通过率与数学单次成功率，单位为 %">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.12948v2#page=9">v2 表 3 · 严格指令通过率与数学单次成功率，单位为 % ↗</a></caption>
    <thead><tr><th scope="col">检查点</th><th scope="col">IF-Eval 严格</th><th scope="col">AIME 2024</th></tr></thead>
    <tbody>
      <tr><th scope="row">R1-Zero</th><td>46.6</td><td>77.9</td></tr>
      <tr><th scope="row">Dev1</th><td>71.7</td><td>59.0</td></tr>
      <tr><th scope="row">Dev2</th><td>72.0</td><td>74.0</td></tr>
      <tr><th scope="row">Dev3</th><td>78.1</td><td>78.1</td></tr>
      <tr><th scope="row">R1</th><td>83.3</td><td>79.8</td></tr>
    </tbody>
  </table>
</div>

相对 R1-Zero，Dev1 的指令通过率高 25.1 个百分点，数学低 18.9 个百分点。Dev1 到 Dev2，数学恢复 15 个百分点，指令只动了 0.3。只看起点和终点，就会漏掉两类能力恢复的先后次序。

### 阶段对比以外，完整系统强在哪里

表 8 里 DeepSeek-V3 和 R1 都标出 671B 总参数、37B 激活参数，适合在相似规模下对照。o1-1217 提供外部参照，训练和推理资源没有按同一条件匹配。数学与 GPQA 采用 pass@1，多次抽样只是为了估计一次成功的概率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="v2 表 8 · 任务得分（%）↑，缺失项沿用原表">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.12948v2#page=41">v2 表 8 · 任务得分（%）↑，缺失项沿用原表 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">DeepSeek-V3</th><th scope="col">o1-1217</th><th scope="col">DeepSeek-R1</th></tr></thead>
    <tbody>
      <tr><th scope="row">AIME 2024</th><td>39.2</td><td>79.2</td><td>79.8</td></tr>
      <tr><th scope="row">MATH-500</th><td>90.2</td><td>96.4</td><td>97.3</td></tr>
      <tr><th scope="row">GPQA Diamond</th><td>59.1</td><td>75.7</td><td>71.5</td></tr>
      <tr><th scope="row">IF-Eval 严格</th><td>86.1</td><td>未列</td><td>83.3</td></tr>
    </tbody>
  </table>
</div>

R1 比 V3 在 AIME 上高 40.6 个百分点，在严格指令遵循上却低 2.8 个百分点。与 o1-1217 比，AIME 高 0.6，研究生级科学问答 GPQA 低 4.2。靠近一项竞赛数学基线，仍不能说明科学知识覆盖或同时满足多条格式要求的能力相同。

这些检查点对应不同训练过程，不能用两行之差估计仅添加一条示范的效果。原论文在 Qwen3 报告之后更新过版本，这里用修订版作回顾性比较。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把同一批数学题各自配上几种输出约束，分别记答案正确、格式正确和两项同时正确的比例。在答案正确的样本里，格式错误是否集中在切换任务后的第一轮？</p>

## 与 Qwen3 的联系

Qwen3 先筛选可验证又足够困难的题做长推理冷启动，再用另一批题做推理强化学习。随后还要把直接回答和推理模式合回同一个模型。两项工作都把解题与交互分开检查。若研究短答案图表问答，建议同时保留数值正确率、单位正确率和格式通过率，防止任意一项掩盖其他问题。

---

论文原文 · [arXiv 2501.12948v2](https://arxiv.org/pdf/2501.12948v2)

相关报告 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
