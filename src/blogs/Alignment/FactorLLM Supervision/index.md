---
layout: post
title: "技术报告 Alignment|FactorLLM1.0 Technical Report"
description: "追踪研报证据、语法树和教师筛选各自留下的记录，用固定 200 条对照判断自改写能解释多少收益。"
archive_title: "FactorLLM 训练数据｜一条公式改写两次，怎样查出题目泄露了答案？"
topic: Alignment
lang: zh-CN
date: 2026-12-29 00:00:00 +0800
permalink: /blogs/alignment/factorllm-supervision/
---

Yuehan Jin 等，AlphaEnd Labs · [arXiv:2612.41077v1](https://arxiv.org/abs/2612.41077v1) · [报告 PDF](https://arxiv.org/pdf/2612.41077v1) · [评测仓库，e0a525b](https://github.com/alphaend-labs/factorllm-benchmark/tree/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3) · [Library 模型卡](https://huggingface.co/alphaend-labs/factorllm-1.0-qwen3.8-27b-library)

## Summary

把一道“改写已有因子”的训练题交给另一个模型润色，最值得保留的中间结果是什么？我会保留出题前的目标式、学生看到的题面和改写后的答案。第一份能查后两份有没有泄题、改题。只保留对话文本，事后很难确认生成器把哪些条件交给了学生。

## 领域问题

[FactorLLM 1.0](/technical-reports/factorllm-1-0/)用三种来源训练三套权重。即使每条样本最后都是一个问题加一个答案，收录它们的理由也各不相同。研报给出关系依据，因子库提供可解析的目标，教师生成的候选还要接受历史数据筛选。如果模型得分上升，究竟是哪一步提供了监督？

<div id="study" class="reading-point"></div>

## 研究动机

以一个人为构造的例子说明。原式取过去五个观测值的平均，任务要求改为更能抵抗单个极端值的统计量。出题者可以看到目标函数名，学生应当只看到约束。如果引用的章节标题直接写出目标函数，正文即使把公式删干净，题目依旧可能暴露答案。另一个问题刚好相反，改写器可能保留了函数，却把五期换成二十期。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="factorllm-fig-2" caption="先分清图中两个生成者。右上角的强模型提出候选，底部的基座负责重写已有回答。中间的统一格式保留两者不同的来源。" %}

### 从报告找回证据

第 2.1 节先做结构化抽取，为每条表达式登记字段、窗口和章节。再给 N 条因子建 N × N 关系矩阵，记录修改、分解等关系的方向，用反向关系映射校核。没有关系的组合不出题。系统从引用片段、章节位置以及两条因子共同出现的段落找回证据，去重并恢复章节次序。

原始证据留给复核人，清洗版删去 IC、年化收益等数字。生成问题后，再查目标的标识符和公式指纹。这两次清洗分别防止照抄成绩和照抄目标。若两个不同名称指向同一棵表达式树，还可以进一步检查别名，原文没有报告这类残余泄漏率。

### 从语法树确定修改范围

第 2.3 节把表达式解析成树，递归抽取子表达式。生成题约束可用字段和算子，组合题直接给两棵子树。归一化后合并重复目标，保留来源标识和重复次数。规则检查之后，再由模型检查文字中的方向和公式是否一致。一个只负责筛选样本的掩码也需要单独标记，否则解释可能把筛选条件描述成独立的预测信号。

### 教师给候选，基座改表达

式 7 先提取教师答案中的公式，要求可解析、可计算并通过项目筛选。式 9 再把原问题 q 和已有回答 y 一起交给基座，得到风格接近基座的回答。式 10 才用这些目标做交叉熵训练。这里没有拟合教师的全词表概率，也没有在训练过程中逐步回传回测奖励。

把上面五期例子写成单元测试。令窗口是 1、2、3、4、100，原均值为 22，中位数为 3。若改写只变更函数、保留窗口，这组输入可以检验算子是否替换。要检验窗口，还要补足二十期，让两种长度给出不同结果。前面加十五个零时，最后五期的中位数仍为 3，二十期中位数变为 0。这是本文的算例。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 与第 3.2 节 · 从来源集合到监督样本">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=5">表 1 与第 3.2 节 · 从来源集合到监督样本 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">来源条数</th><th scope="col">进入对应实验的条数</th><th scope="col">按表复算占比</th></tr></thead>
    <tbody>
      <tr><th scope="row">研报挖掘</th><td>694</td><td>200</td><td>28.82%</td></tr>
      <tr><th scope="row">库内生成</th><td>1,932</td><td>61</td><td>3.16%</td></tr>
      <tr><th scope="row">部件组合</th><td>779</td><td>139</td><td>17.84%</td></tr>
      <tr><th scope="row">筛过的教师回答</th><td>680</td><td>200</td><td>29.41%</td></tr>
    </tbody>
  </table>
</div>

Library 里组合题占 139/200 = 69.5%，Easy 的组合题占 73%。相近的构成提醒我们检查任务匹配。3.16% 用全体生成记录作分母，如果改为 718 条优选记录，比例是 8.50%。两种写法都不能用来反推每个样本的独立入选概率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 各行减 Qwen3.8-27B。前两列为正确率百分点，后两列为裁判分差，均以增加为正">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=9">表 2 · 各行减 Qwen3.8-27B。前两列为正确率百分点，后两列为裁判分差，均以增加为正 ↗</a></caption>
    <thead><tr><th scope="col">单源微调</th><th scope="col">Easy</th><th scope="col">Medium</th><th scope="col">完整性</th><th scope="col">可解释性</th></tr></thead>
    <tbody>
      <tr><th scope="row">Report</th><td>0</td><td>−2</td><td>−1.6</td><td>+5.7</td></tr>
      <tr><th scope="row">Library</th><td>+11</td><td>−1</td><td>−1.8</td><td>+0.3</td></tr>
      <tr><th scope="row">Distill</th><td>−1</td><td>+1</td><td>+0.3</td><td>−3.2</td></tr>
    </tbody>
  </table>
</div>

Easy 用归一化表达式匹配检查生成与组合，Medium 以已有公式改写为主。Hard 的可解释性由 DeepSeek-v4-pro 对照参考要点评分。Report 更接近参考要点，却没有让公式题多答对。Library 的 11 题优势也没有延续到以字段替换为主的 Medium。要知道是哪种任务带来的优势，还缺生成题和组合题分别的正确率。

三组都使用全线性层秩 8 的 [LoRA](/blogs/alignment/lora/)，且都先改写。固定预算对照支持比较这三批数据的结果。任何一行都不能单独估计改写的效果。模型卡说明训练集未发布，下述方案需要原始配对样本。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定同一批 200 个问题，分别用原回答、仅改文风的回答、改写后通过公式与窗口一致性检查的回答。最后一组检查失败时回退到原回答，保持问题集合不变。逐组记录被截断的目标比例、语法树改动率及生成题和组合题各自的准确率。训练种子配对，另做目标词元数匹配的对照。</p>

公开数据能先验证题型和参考目标的分布，见[50 道题里有多少种目标式](/blogs/evaluation/factorllm-benchmark/)。本文复算的是表中比例和分差，未执行训练。
