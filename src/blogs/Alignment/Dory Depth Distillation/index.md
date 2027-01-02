---
layout: post
title: "技术报告 Alignment|Dory2.0 4B: A Looped Language Model That Teaches Itself"
description: "比较三种教师安排、外部大教师和 13 项最终评测，追踪答案长度与严格指令遵循的变化。"
archive_title: "Dory｜让多算一轮的自己批改答案"
topic: Alignment
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/alignment/dory-depth-distillation/
---

Faisal Ladhak、Shantanu Acharya 等，NVIDIA · [Dory2.0 v1](https://arxiv.org/pdf/2612.47240v1) · [模型总览](/technical-reports/dory-2-4b/)

## Summary

只拿数学和代码做深度蒸馏，Dory 一轮推理的 13 项均分从 38.5 涨到 43.3，四轮只涨 0.5。严格指令遵循却在四个深度都下降。浅层到底从深层学到了什么，可以先看教师给哪一段文字打分。

## 领域问题

让教师写一份标准答案再让学生模仿，训练时读到的前缀来自教师。部署时学生一旦走了另一条路，就要在自己的前缀上接着写。深度蒸馏让学生自己走，教师在它已经走过的位置重新估计下一词元概率。

<div id="study" class="reading-point"></div>

## 研究动机

作者从强化学习后的模型中筛出 1,178 道数学和代码题，要求四轮能解、一轮还不稳定。两端共享分词器、对话格式和网络结构。筛选过程已经偏向深层有用的题，后面还需要单独看非训练领域是否获益。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dory2-fig-5" %}

**逐词元打分。** 先以 k 轮采样，再沿同一前缀用更深的教师计算学生实际选择的词元概率。按[式 5 至 8](https://arxiv.org/pdf/2612.47240v1#page=11)，优势为 ln(教师概率 / 学生概率)。学生给 0.2，教师给 0.4，优势约 +0.693。教师只给 0.1 时优势约 −0.693。把优势当作常数，梯度只通过学生的对数概率回传。

**谁在更新。** 单级方案让冻结的初始四轮模型教一轮。静态阶梯让初始二、三、四轮模型分别教一、二、三轮。动态阶梯把中间两个教师换成当前权重，取分数时停止梯度，顶端仍用冻结的初始四轮模型。用作教师的四轮副本固定，训练中的共享权重仍会改变最终四轮表现。

**如何记账。** 每步 16 道数学、16 道代码，各采四个回答。阶梯中按一轮两份、二轮三轮各一份分配。损失按全批回答词元平均，长回答占比更高。异步采样时训练引擎与生成引擎的同一词元概率可能不同，作者用前者除以后者作校正，超出 [0.2, 5] 的项直接屏蔽。这一步校正采样偏差，教师与学生的优势另算。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 10 · 五项选型均分 ↑，最后一列是一轮平均答案长度，k 表示千词元">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=27">表 10 · 五项选型均分 ↑，最后一列是一轮平均答案长度，k 表示千词元 ↗</a></caption>
    <thead><tr><th scope="col">教师方案</th><th scope="col">一轮</th><th scope="col">二轮</th><th scope="col">三轮</th><th scope="col">四轮</th><th scope="col">一轮长度</th></tr></thead>
    <tbody>
      <tr><th scope="row">强化学习结束</th><td>50.9</td><td>69.4</td><td>72.5</td><td>74.0</td><td>19.7k</td></tr>
      <tr><th scope="row">单级</th><td>57.4</td><td>71.3</td><td>74.8</td><td>75.0</td><td>22.5k</td></tr>
      <tr><th scope="row">静态阶梯</th><td>55.6</td><td>71.1</td><td>73.4</td><td>74.9</td><td>21.1k</td></tr>
      <tr><th scope="row">动态阶梯</th><td>59.3</td><td>72.0</td><td>73.7</td><td>74.4</td><td>22.6k</td></tr>
    </tbody>
  </table>
</div>

这五项包括 AIME 2025 和 2026 的数学答案、GPQA Diamond 科学选择题、LiveCodeBench v6 程序通过率与 SciCode 子任务正确率。按所有深度的平均表现挑选检查点。前两种蒸馏各训练 64 步，动态阶梯训练 64 + 32 + 32 步，每段重置优化器，选中第 94 步。作者给出的五项均分运行波动约 ±0.8 分。动态阶梯在浅层占优，三、四轮的最高分都来自单级，训练预算和挑选机会也不同。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 11 · 同一批数学题上的教师替换，一轮学生。AIME 2026 得分 % ↑，平均每题输出千词元">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=27">表 11 · 同一批数学题上的教师替换，一轮学生。AIME 2026 得分 % ↑，平均每题输出千词元 ↗</a></caption>
    <thead><tr><th scope="col">步数</th><th scope="col">外部教师得分</th><th scope="col">外部教师长度</th><th scope="col">冻结四轮得分</th><th scope="col">冻结四轮长度</th></tr></thead>
    <tbody>
      <tr><th scope="row">0</th><td>61.3</td><td>23.4</td><td>61.3</td><td>23.4</td></tr>
      <tr><th scope="row">10</th><td>11.3</td><td>228.3</td><td>64.6</td><td>28.2</td></tr>
      <tr><th scope="row">20</th><td>25.0</td><td>210.5</td><td>67.5</td><td>26.6</td></tr>
      <tr><th scope="row">30</th><td>25.4</td><td>180.6</td><td>72.1</td><td>27.1</td></tr>
      <tr><th scope="row">38</th><td>30.8</td><td>165.7</td><td>68.3</td><td>28.1</td></tr>
    </tbody>
  </table>
</div>

外部教师 Nemotron 3.5 Super 也共用分词器和聊天格式。第十步，学生在评测时输出长度接近起点的十倍，得分下滑 50 个百分点。[正文第 14 页](https://arxiv.org/pdf/2612.47240v1#page=14)报告的约 115k 是训练回答，训练上限 131,072，表 11 的评测上限为 245,760。两者不能混读。只换了这一位外部教师，尚不能推断所有外部蒸馏都会这样。

{% include paper-figure.html id="dory2-fig-8" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 8 · 动态阶梯前后，同深度对照，任务单位 % ↑，末行为 13 项综合分">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=15">图 8 · 动态阶梯前后，同深度对照，任务单位 % ↑，末行为 13 项综合分 ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">一轮</th><th scope="col">二轮</th><th scope="col">三轮</th><th scope="col">四轮</th></tr></thead>
    <tbody>
      <tr><th scope="row">AIME 2026</th><td>59.9 → 72.8</td><td>88.4 → 89.6</td><td>91.2 → 91.4</td><td>92.5 → 93.4</td></tr>
      <tr><th scope="row">SWE-bench Verified</th><td>41.1 → 47.1</td><td>58.4 → 61.5</td><td>63.9 → 64.1</td><td>63.8 → 65.5</td></tr>
      <tr><th scope="row">IFBench</th><td>68.2 → 67.0</td><td>75.4 → 72.7</td><td>76.8 → 75.3</td><td>76.7 → 76.0</td></tr>
      <tr><th scope="row">综合</th><td>38.5 → 43.3</td><td>53.1 → 55.0</td><td>56.4 → 57.8</td><td>58.1 → 58.6</td></tr>
    </tbody>
  </table>
</div>

完整评测检验竞赛数学之外的软件修复与指令遵循。软件修复按问题解决率计，IFBench 要逐条严格满足要求。二轮修复率上升 3.1 个百分点，同时严格遵循下降 2.7 个百分点。五项选型表和全量评测图中，同一任务的起始分数也有差异，这里只在同表、同列内相减。

<div id="open-question" class="reading-point"></div>

**待验证。** 固定生成词元总量、优化器重置时点和选型频率，再比较静态和动态教师。另一组将一部分题替换成含明确格式约束的代码题，单列可执行测试和格式通过率。这样才能判断原先的代价来自题型覆盖还是教师更新方式。
