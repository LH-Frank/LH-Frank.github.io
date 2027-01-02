---
layout: post
title: "技术报告 Pre-training|Piccolo-1.5: Multimodal Decision Models through Data-Driven Recursive Self-Improvement"
description: "从训练样本重配到逐层合并，检查平均损失下降、局部改进和整体正确率是否同步。"
archive_title: "Piccolo｜两次 75.33%，到底换了哪些答案？"
topic: Pre-training
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/pre-training/piccolo-rsi/
---

Piccolo Team · [v2 原文](https://arxiv.org/pdf/2611.24651v2) · [完整报告](/technical-reports/piccolo-1-5/)

## Summary

一轮合并改对了 20 道题，又改错 20 道。总正确率仍是 75.33%。把参照物换成搜索开始时的模型，同一个结果就成了提升 0.52 个百分点。两种说法分别衡量最后一次合并和整段搜索。

## 领域问题

研究团队把每次试验的结果用于设计下一次试验。失败分支可能提供很好的诊断，却不适合作为新权重的起点。怎样在不丢掉这个发现的情况下重做对照？

<div id="study" class="reading-point"></div>

## 研究动机

假设正确答案是 A。模型把它的概率从 0.01 提到 0.40，B 仍占 0.60。交叉熵从约 4.61 降到 0.92，答案依旧错误。另一题从 0.51 掉到 0.49 就会由对变错。两题平均损失下降，正确数反而少一。这个二选一演算说明了下面两套反馈为什么都要保存。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="piccolo15-fig-5" %}

**先固定开发集。** 按来源把相关题放进同一组，排查和训练、评测材料的重叠。每个阶段固定开发题，保存每道题的候选概率、预测标签和能力类别。比较同一题上两个模型的错误，找出都错的技能和只有一方答对的技能。

**再选干预。** 都错时回查训练池的覆盖率、标签和损失。若甲擅长演绎、乙擅长蕴含，尝试固定两套父权重，在每一层寻找非负且和为一的系数。若这一层甲占 0.7，乙占 0.3，先将相应矩阵按比例相加，再执行一次该层。推理时无需让两套模型各生成一份答案。

{% include paper-figure.html id="piccolo15-fig-7" %}

**保留两条记录。** 提案按历史开发收益和探索奖励排序，尝试较少的分支有机会再做一次。把提出新假设的实验与实际提供参数的父模型分开登记。比如 P1 暴露艺术题回退，P2 从 P1 获取诊断，权重却回到 P1 之前的 M0。这样就能固定起点和随机种子，只换新增的训练组。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 固定 341 道工作流程题。KL 越低越接近目标分布，净正确数越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=7">表 1 · 固定 341 道工作流程题。KL 越低越接近目标分布，净正确数越高越好 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">平均 KL</th><th scope="col">净答对题数</th><th scope="col">随后训练占比</th></tr></thead>
    <tbody>
      <tr><th scope="row">前期</th><td>2.19 → 0.66</td><td>+78</td><td>4.69% → 5.36%</td></tr>
      <tr><th scope="row">后期</th><td>0.66 → 0.64</td><td>−13</td><td>5.36% → 5.14%</td></tr>
    </tbody>
  </table>
</div>

后期净少 13 道相当于正确率下滑约 3.81 个百分点。训练占比在评测后才调整，不能用这一行反推减少采样导致了这次回退。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6 和第 3.3 节 · 同起点 M0 的开发集得分 ↑，M2 由原文列出的差值反推">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=9">图 6 和第 3.3 节 · 同起点 M0 的开发集得分 ↑，M2 由原文列出的差值反推 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">新增训练组</th><th scope="col">总体</th><th scope="col">艺术</th></tr></thead>
    <tbody>
      <tr><th scope="row">M0</th><td>原始参照</td><td>65.83</td><td>55.19</td></tr>
      <tr><th scope="row">M2</th><td>512 组知识</td><td>65.59</td><td>54.05</td></tr>
      <tr><th scope="row">M3</th><td>知识和艺术各 256 组</td><td>65.89</td><td>54.75</td></tr>
    </tbody>
  </table>
</div>

M2 和 M3 还共享 4,608 个回放组，学习率、种子相同。艺术题占比从 3.4% 调至 20.6%。M3 相对 M2 在艺术上追回 0.70 分，相对起点还差 0.44 分。一个对照说明重新分配有用，另一个对照说明尚未完全恢复。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 · 按错误选样减去分层随机选样，六项等权分差 ↑，按来源内原组重采样">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=29">表 15 · 按错误选样减去分层随机选样，六项等权分差 ↑，按来源内原组重采样 ↗</a></caption>
    <thead><tr><th scope="col">规模</th><th scope="col">配对差值</th><th scope="col">95% 区间</th></tr></thead>
    <tbody>
      <tr><th scope="row">4B</th><td>−0.32</td><td>[−1.22, 0.55]</td></tr>
      <tr><th scope="row">9B</th><td>−0.25</td><td>[−1.00, 0.44]</td></tr>
      <tr><th scope="row">27B</th><td>−0.67</td><td>[−1.48, 0.09]</td></tr>
    </tbody>
  </table>
</div>

固定训练预算和电脑操作数据比例，三项定位任务 ScreenSpot v2、ScreenSpot-Pro、OSWorld-G 与三项下一步动作任务 Mind2Web、WebLINX、AndroidControl 等权。三档点估计为负，区间都含零。在这组对照下，直接采集出错例子的优势没有得到支持。它和上面的调整类别覆盖回答不同问题。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 18 · 另一对 27B 开发模型，同样推理设置，四项得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=30">表 18 · 另一对 27B 开发模型，同样推理设置，四项得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">权重</th><th scope="col">Public Vision</th><th scope="col">Harness</th><th scope="col">Data</th><th scope="col">JevBench</th></tr></thead>
    <tbody>
      <tr><th scope="row">分支一</th><td>80.87</td><td>86.27</td><td>82.20</td><td>91.34</td></tr>
      <tr><th scope="row">分支二</th><td>80.23</td><td>82.54</td><td>84.80</td><td>92.64</td></tr>
      <tr><th scope="row">等权平均</th><td>81.19</td><td>84.07</td><td>83.00</td><td>93.94</td></tr>
    </tbody>
  </table>
</div>

Public Vision 测视觉决策，后面三项考查工作流中的候选选择。等权平均在首尾两列超过两个起点，中间两列落在起点之间。这个简单基线提示读者，部分收益可以通过直接平均获得。表 18 和图 7 的父模型不同，不能把两者之差当成逐层搜索的收益。

[图 15](https://arxiv.org/pdf/2611.24651v2#page=16)再把逐层合并放回自己的参照系。从 C1 到最终模型，74.81% 升到 75.33%。仅看最后一次合并，演绎推理改对七题、改错五题，其余能力改对十三题、改错十五题。因此最后一步改变了 40 道题的对错，总数没有动。在目标技能严格改善的合并里，21.7% 同时提升总体准确率，75.4% 降低，2.9% 持平。这一分母已经筛过，不能外推到全部合并尝试。

<div id="open-question" class="reading-point"></div>

**待验证。** 在同一对父模型和一份独立留出集上，比较全局等权、开发集挑单个比例、逐层搜索三种方案。限制相同试验预算，按任务分别提交由错变对和由对变错的计数。这样才能区分搜索自由度的价值与反复挑选开发集最优点的影响。
