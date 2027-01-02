---
layout: post
title: "技术报告 Multimodal|Piccolo-1.5: Multimodal Decision Models through Data-Driven Recursive Self-Improvement"
description: "把 3.20 倍前向加速、64 次换序翻转和 128 词元内的解释质量放回各自的实验。"
archive_title: "Piccolo｜四道题共用一份材料，省了多少时间？"
topic: Multimodal
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /blogs/multimodal/piccolo-shared-state/
---

Piccolo Team · [v2 原文](https://arxiv.org/pdf/2611.24651v2) · [完整报告](/technical-reports/piccolo-1-5/)

## Summary

读一段对话再答四道题，4B 模型只编码一次材料，前向时间从 213.39 毫秒降到 66.66 毫秒。将问题倒排再按原题号对齐，1,837 个答案中有 64 个变了。若业务要求同一道题不随邻题改变，另一个可选方案要花 193.04 毫秒。

## 领域问题

一次调用能包含四道独立单选题，也能只包含一道多选题。前者要输出四个分布，后者要判断哪个选项子集成立。Piccolo 所说的 Multi-Choice 处理第一种。因为不同问题共享材料，能省下多少重复计算，取决于允许它们互相看到什么。

<div id="study" class="reading-point"></div>

## 研究动机

想象同一张日历截图后面有两道题。第一题问周五下午是否空闲，第二题问能否安排两小时会议。两题的 B 可以分别表示“忙”和“另约时间”。如果直接给每个序号一个分类头，头要学到问题位置和局部候选的对应关系。若改为从题目末尾取表示，就能沿用原来的标签词表。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="piccolo15-fig-2" caption="图 c 中两个回答位置都从当前题的标签集合取分数。图 d 是选定标签后再生成的文字。" %}

**拼接与读出。** 把共享观察放在最前面，之后依次放问题、候选与回答位置。对第 i 题取该位置的隐向量，抽出输出矩阵中对应标签的行，相乘后只在本题归一化。四题分别算交叉熵，再对有监督的位置平均。这样一题有两个选项、另一题有三个选项也能放在一起。

**控制互读。** 联合布局让问题之间交换信息。隔离布局中，每个问题只看自己的部分和公共材料。这里还要给每个分支保留独立的递归状态，否则即使注意力遮罩正确，线性注意力仍可能沿序列把先前问题带过来。

**另一种读法。** 先放入待填的答案位置，一遍预测后可以保留高置信答案，继续更新其他位置。这给出了固定参数、增加前向次数的对照。选择后的理由则有另一条路径，先固定标签，再让语言模型在全词表上逐步解释。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="piccolo15-fig-18" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 17 · 准确率 % ↑，翻转率 % ↓，前向中位数 ms ↓。同一 4B 起点，最后两行共用权重">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=30">表 17 · 准确率 % ↑，翻转率 % ↓，前向中位数 ms ↓。同一 4B 起点，最后两行共用权重 ↗</a></caption>
    <thead><tr><th scope="col">读出</th><th scope="col">DREAM</th><th scope="col">CSP*</th><th scope="col">MultiRC</th><th scope="col">换序翻转</th><th scope="col">四题耗时</th></tr></thead>
    <tbody>
      <tr><th scope="row">分开编码后批处理</th><td>94.22</td><td>91.62</td><td>85.99</td><td>0.00</td><td>213.39</td></tr>
      <tr><th scope="row">固定槽位分类头</th><td>50.39</td><td>24.16</td><td>52.36</td><td>7.84</td><td>66.55</td></tr>
      <tr><th scope="row">联合位置</th><td>94.86</td><td>89.80</td><td>85.73</td><td>3.48</td><td>66.66</td></tr>
      <tr><th scope="row">隔离位置</th><td>94.34</td><td>91.06</td><td>85.61</td><td>0.00</td><td>193.04</td></tr>
      <tr><th scope="row">遮盖答案，一遍</th><td>95.50</td><td>88.27</td><td>87.26</td><td>3.16</td><td>66.97</td></tr>
      <tr><th scope="row">遮盖答案，最多八遍</th><td>95.76</td><td>90.78</td><td>87.90</td><td>2.29</td><td>268.72</td></tr>
    </tbody>
  </table>
</div>

**怎么计时。** 作者在单张 PPU-ZW810E 上用 BF16，构造 1,024 词元的公共材料，预热后同步测量五次，报告中位数。加载、分词、网络都在计时之外。联合和固定头只差 0.11 毫秒，准确率却差几十个百分点。隔离读取相对批处理仅快约 1.11 倍。前四种结构分别适配，直接拿联合与隔离相减，包含训练差异。最后两行才是同一组权重，计时样例实际走了四遍。

**为什么要留一组开发时没用过的题。** DREAM 对 778 道对话题计分，CSP* 留出没见过的约束结构，二者所属任务参与了开发。MultiRC 以未用于选择检查点的段落检验迁移，按 785 个独立选项判断正误。联合读出在 DREAM 上多 0.64 个百分点，在 CSP* 上少 1.82 个百分点。图 18 的配对区间按对话、约束组或段落重采样，三项联合布局的区间都跨过零。翻转只表示答案变化，可能改对也可能改错。

**一个舍入问题。** [表 4a](https://arxiv.org/pdf/2611.24651v2#page=12) 的 MultiRC 两列相减得到 −0.26 个百分点，正文写 −0.25。若按 785 个选项直接计数，675 和 673 个答对分别会显示为 85.99% 和 85.73%，按整数差计算是 −0.2548 个百分点。舍入可以解释这个差异。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 19 · 每组 256 题，三项均为计数 ↑。每组有独立起点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.24651v2#page=31">表 19 · 每组 256 题，三项均为计数 ↑。每组有独立起点 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">选对</th><th scope="col">生成完整</th><th scope="col">选对、有依据且完整</th><th scope="col">选择不变</th></tr></thead>
    <tbody>
      <tr><th scope="row">4B 联合监督，2048 词元</th><td>213 → 213</td><td>0 → 251</td><td>0 → 185</td><td>250</td></tr>
      <tr><th scope="row">9B 联合监督，2048 词元</th><td>220 → 221</td><td>200 → 254</td><td>154 → 194</td><td>255</td></tr>
      <tr><th scope="row">4B 选择后适配器，128 词元</th><td>181 → 181</td><td>2 → 256</td><td>2 → 160</td><td>256</td></tr>
      <tr><th scope="row">9B 选择后适配器，128 词元</th><td>178 → 178</td><td>122 → 256</td><td>114 → 155</td><td>256</td></tr>
      <tr><th scope="row">27B 选择后适配器，128 词元</th><td>210 → 210</td><td>208 → 256</td><td>185 → 193</td><td>256</td></tr>
    </tbody>
  </table>
</div>

9B 的短解释多通过了 41 道，原来的选择一个也没改。另取 64 道选错的题，适配器在 60 道上仍给出了有缺陷的理由。反过来看第一行，选对总数没变，有六题换了答案，起初所有解释都被截断。需要分别审查选择、理由和停止条件。

<div id="open-question" class="reading-point"></div>

**待验证。** 对相同材料固定题号，把四题的 24 种排列逐一跑完，记录每题最差正确率和标签概率的最大差，同时保留独立打分对照。原报告的倒序测试只覆盖一种重排，尚不足以证明隔离实现对任意排列都稳定。
