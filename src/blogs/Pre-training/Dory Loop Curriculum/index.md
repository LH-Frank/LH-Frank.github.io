---
layout: post
title: "技术报告 Pre-training|Dory2.0 4B: A Looped Language Model That Teaches Itself"
description: "分别重算 7T 预训练的平均深度和强化学习阶段的难度配额，核对前代模型真正消融过的变量。"
archive_title: "Dory｜哪些训练样本值得多算三遍？"
topic: Pre-training
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/pre-training/dory-loop-curriculum/
---

Faisal Ladhak、Shantanu Acharya 等，NVIDIA · [Dory2.0 v1](https://arxiv.org/pdf/2612.47240v1) · [模型总览](/technical-reports/dory-2-4b/)

## Summary

预训练后半程随机抽一至四轮，Dory 的平均深度却是 2.35 轮。到强化学习时又换成 4∶1∶1∶1 的题目配额。前一个数字告诉我们一个并行进程平均要算多少层，后一个决定同一道题的 16 份回答在哪种深度生成。

## 领域问题

用户可以只请求一轮。若训练过度偏向深层，便宜的单轮路径可能受损。反过来，若把所有难题都交给浅层，生成的多条答案可能全错，组内就缺少用来区分策略好坏的奖励差。

<div id="study" class="reading-point"></div>

## 研究动机

需要拆开两个控制变量。一是总共给各档多少计算，二是哪些题拿到这些计算。第一项由并行进程和预算决定，第二项可以在配额不变时单独做随机对照。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dory2-fig-4" %}

**预训练。** 7T 词元前半只执行一轮，状态门已经开始学习。到约 3.1T 时换数据配比，到 3.5T 才加入零初始化的循环条件头。每个微批统一抽 k，名义上 10% 的数据并行进程固定跑一轮，其他按抽到的 k 运行。梯度在更新前合并，多轮微批中仍有来自单轮的梯度。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.2 节 · 按名义分配比例复算，每个词元执行 28 + 24k 层">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=7">第 3.2 节 · 按名义分配比例复算，每个词元执行 28 + 24k 层 ↗</a></caption>
    <thead><tr><th scope="col">轮数</th><th scope="col">混合期概率</th><th scope="col">执行层数</th><th scope="col">对混合期均值的贡献</th></tr></thead>
    <tbody>
      <tr><th scope="row">一</th><td>0.325</td><td>52</td><td>16.90</td></tr>
      <tr><th scope="row">二</th><td>0.225</td><td>76</td><td>17.10</td></tr>
      <tr><th scope="row">三</th><td>0.225</td><td>100</td><td>22.50</td></tr>
      <tr><th scope="row">四</th><td>0.225</td><td>124</td><td>27.90</td></tr>
      <tr><th scope="row">合计</th><td>1.000</td><td>均值</td><td>84.40</td></tr>
    </tbody>
  </table>
</div>

一轮概率为 0.1 + 0.9 ÷ 4。混合期每词元的层数约为一轮的 1.62 倍，前后各半，整个 7T 约为 1.31 倍。层的运算量不同，进程还要相互等待，这些倍率只能估层调用数。后续 50B 长文扩展单独算。序列从 8,192 增到 262,144，批内条数从 768 降到 24，每步仍是 6,291,456 个词元。

**监督微调和筛题。** 在长文检查点上做四遍监督微调，只计算助手词元损失。再用一轮模型为每题采八条回答，按环境的验证器或评分模型得到平均奖励，去掉均值为 0 和 1 的题。一个从未在这八次抽样中成功的难题，此时已经出局。

**分配强化学习配额。** 对剩余题的奖励取批内中位秩分位数 q，同分题共用一个值。抽均匀随机数 u，按 0.3q + 0.7u 从小到大排，依次填四轮、三轮、两轮，剩余给一轮。若难题 q=0.1、u=0.9，分数为 0.66，较易题 q=0.8、u=0.1 得 0.31，反而先拿深层名额。随机项让路由有偏好而不固定。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 6 和第 4.2 节 · 每次优化更新的样本单位">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=24">附录表 6 和第 4.2 节 · 每次优化更新的样本单位 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">批量</th><th scope="col">上下文上限</th><th scope="col">训练信号</th></tr></thead>
    <tbody>
      <tr><th scope="row">SFT</th><td>48 条打包序列</td><td>262,144</td><td>助手输出交叉熵</td></tr>
      <tr><th scope="row">RLVR</th><td>384 题 × 16 条</td><td>65,536</td><td>同题组内相对奖励</td></tr>
      <tr><th scope="row">深度蒸馏</th><td>32 题 × 4 条</td><td>131,072</td><td>逐词元概率差</td></tr>
    </tbody>
  </table>
</div>

强化学习共 200 步，每步 6,144 条轨迹。每组的 16 条都走同一个深度，题目配额的 4∶1∶1∶1 不等于把每题的回答分给四类模型。384 无法整除 7，原文按权重描述，这里不假定每一步如何取整。

{% include paper-figure.html id="dory1-fig-5" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Dory1.0 图 5 · 相同深度配额，随机路由和难度路由对照。首行 Elo，其余为 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.03998v1#page=10">Dory1.0 图 5 · 相同深度配额，随机路由和难度路由对照。首行 Elo，其余为 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">随机一轮</th><th scope="col">难度一轮</th><th scope="col">随机四轮</th><th scope="col">难度四轮</th></tr></thead>
    <tbody>
      <tr><th scope="row">GDPval-AA v2</th><td>707</td><td>719</td><td>782</td><td>880</td></tr>
      <tr><th scope="row">银行任务成功率</th><td>9.79</td><td>10.82</td><td>14.18</td><td>19.07</td></tr>
      <tr><th scope="row">Terminal-Bench v2.1</th><td>11.0</td><td>13.5</td><td>14.0</td><td>21.4</td></tr>
      <tr><th scope="row">SciCode</th><td>23.18</td><td>27.52</td><td>30.99</td><td>33.42</td></tr>
      <tr><th scope="row">HLE</th><td>6.35</td><td>7.51</td><td>7.28</td><td>9.78</td></tr>
      <tr><th scope="row">AA-LCR</th><td>60.0</td><td>62.5</td><td>71.5</td><td>73.5</td></tr>
    </tbody>
  </table>
</div>

[前代论文第 9 页](https://arxiv.org/pdf/2611.03998v1#page=9)用同一个早期监督检查点比较两种训练策略。GDPval 评工作产物的相对质量，银行和终端任务看操作是否完成，SciCode 看科研编程，HLE 看跨学科难题，AA-LCR 看长文推理。终端四轮多 7.4 个百分点，一轮也多 2.5 个百分点。这个对照支持固定配额后再按难度分题。Dory2.0 沿用该策略，报告没有提供对应的第二代随机分题结果。

<div id="open-question" class="reading-point"></div>

**待验证。** 在第二代固定相同初始权重、入选题集合和各轮配额，比较随机、0.3 和纯难度排序。除最终分数，还应记录每档奖励全相同的组占比、生成词元和墙钟时间。若深层只增加生成时长而没有增加有效奖励差，再调整难度权重。
