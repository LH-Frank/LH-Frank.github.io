---
layout: post
title: "技术报告 Evaluation|dots.scribe Technical Report"
description: "从附录表 9 的发言区间出发，重算覆盖率、帧级 F1 和持续重叠召回。"
archive_title: "重叠发言｜多报了 0.08 秒，为什么仍然漏掉那次插话？"
topic: Evaluation
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/evaluation/overlap-recall/
---

[dots.scribe](/technical-reports/dots-scribe/) · [arXiv:2612.37240v1](https://arxiv.org/abs/2612.37240v1)，式 7–8、表 3、附录 C 表 9 · 样本 `MTG_32020_sc_plaza_0`

## Summary

参考标注中有 1.52 秒多人同时发言，模型给出 1.60 秒。如果只比较总量，差了 0.08 秒。将两个时间集合相交，共同覆盖却只有 0.95 秒。按论文的持续事件标准，这段摘录中唯一够长的那次插话没有达到召回门槛。

## 领域问题

把同时说话的两人排成前后两句，词序和说话人可以都对。若问题是“谁在别人没说完的时候插了话”，这样的记录已经无法作答。即便模型保留了两条交叠记录，重叠时间也可能整体偏移。

<div id="study" class="reading-point"></div>

## 研究动机

论文用两个尺度看同一条时间轴。帧级 ovF1 关心预测为多人同时说话的时刻与参考有多少交集。SOR 则按次计数，问一次持续的交叠有没有被找回。前者让长事件占更大权重，后者让刚过时长门槛的一次打断与持续数秒的一次争论各算一次。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="dots-scribe-fig-2" caption="先看下方的输出。说话人和起止时刻各有字段，重叠召回读取发言区间，文字是否匹配则由另一组指标处理。" %}

用表 9 印出的百分之一秒刻度计算，把同一时刻活跃的不同说话人数达到两人的部分取并集。参考中第一对发言从 105.82 和 105.95 秒开始，先结束的一方停在 106.98 秒，所以第一次重叠是 105.95 至 106.98 秒。按相同规则，模型得到两个重叠段，分别是 106.51–107.11 和 108.61–109.61 秒。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9 · 按原文时间戳复算重叠区间">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v1#page=26">表 9 · 按原文时间戳复算重叠区间 ↗</a></caption>
    <thead><tr><th scope="col">参考区间（秒）</th><th scope="col">秒数</th><th scope="col">命中秒数</th><th scope="col">覆盖率</th></tr></thead>
    <tbody>
      <tr><th scope="row">105.95–106.98</th><td>1.03</td><td>0.47</td><td>45.6%</td></tr>
      <tr><th scope="row">108.60–108.75</th><td>0.15</td><td>0.14</td><td>93.3%</td></tr>
      <tr><th scope="row">109.13–109.47</th><td>0.34</td><td>0.34</td><td>100%</td></tr>
    </tbody>
  </table>
</div>

第二段预测跨过了两段参考之间的空隙。算召回时，空隙不贡献交集，算精确率时仍要计入预测时长。精确率为 0.95 / 1.60，约 59.4%，召回率为 0.95 / 1.52，约 62.5%。代入两倍交集除以两边时长之和，得到 **ovF1 约 60.9%**。

式 8 先筛出长度至少 0.6 秒的连续参考重叠段，再检查每段有多少时间落入预测重叠集合。唯一入选的第一段需要覆盖至少 0.515 秒，实际还差 0.045 秒。

<div id="comparison" class="reading-point"></div>

## 实验分析

以作者对域外材料使用的无时长下限版本为对照，保留同一预测和一半覆盖门槛，只改哪些事件有资格计分。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="按附录表 9 圆整区间和式 8 复算同一摘录，分母为合格事件数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v1#page=26">按附录表 9 圆整区间和式 8 复算同一摘录，分母为合格事件数 ↗</a></caption>
    <thead><tr><th scope="col">最短时长</th><th scope="col">合格数</th><th scope="col">命中数</th><th scope="col">事件召回 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">不限制</th><td>3</td><td>2</td><td>66.7%</td></tr>
      <tr><th scope="row">0.6 秒</th><td>1</td><td>0</td><td>0%</td></tr>
    </tbody>
  </table>
</div>

附录样例的帧级 F1 约为 60.9%。去掉最短时长限制有两个事件命中，设为 0.6 秒后只剩最长的一次，它恰好还差 45 毫秒才够半段。事件召回变为零反映了筛选和门槛的共同作用，不能据此评价整场会议。

附录 C 说模型捕捉到了两处交叠。从定性展示看，模型确实给出了两个相交的发言片段，而另外两套系统在这段样例里都把对话排成先后顺序。按事件阈值评分时，第一处交叠落点稍晚就会改变判定。定性描述和阈值结果可以同时成立。

{% include paper-figure.html id="dots-scribe-fig-6" %}

这次仅按表 9 的圆整时间重算摘录，未运行原始音频评分器。表 3 在完整盲测的 9,482 个合格事件上报告 91.90% 的召回率，不能从单段摘录推翻或还原该数值。另一个容易混淆的 600 毫秒出现在第 3.3 节，那里处理单人语句内部的停顿。NOTSOFAR-1 采用原始参考，没有应用这项停顿修订。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　对完整测试集扫描最短时长和覆盖门槛，单列距离判定边界 50 毫秒以内的事件比例，检验不同系统的排名是否稳定。</p>

若产品需要显示“被谁打断”，还要单独比对参与者身份。把甲乙的重叠误报成甲丙，时间可以完全匹配，上面两个重叠指标都看不出身份错了。
