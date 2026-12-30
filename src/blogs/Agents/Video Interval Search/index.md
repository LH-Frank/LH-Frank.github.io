---
layout: post
title: "技术报告 Agents|HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services"
description: "沿原图跟完四次区间选择，对照一次读入与工具搜索，再用讲座摘要检验同一种拆分能否迁移。"
archive_title: "视频搜索｜怎样从一小时里找回四秒？"
topic: Agents
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /blogs/agents/video-interval-search/
---

NAVER CLOUD HyperCLOVA X Team · 2026 年 12 月 24 日提交，12 月 29 日列入 arXiv 公告 · [arXiv:2612.43893v1](https://arxiv.org/abs/2612.43893v1) · [原文 PDF](https://arxiv.org/pdf/2612.43893v1) · [报告解读](/technical-reports/hyperclova-x-omni/)

## Summary

在 ExtremeWhenBench 上，HyperCLOVA X Omni 一次最多读入 768 帧，平均时间交并比只有 9.0。允许模型反复选择视频区间，得分变成 34.1。Qwen3.6 在同样两种设置下从 12.6 变成 8.2。工具能把画面放大到秒级，前提是模型愿意继续找。

## 领域问题

把一小时视频均匀切成 768 个采样间隔，平均每段约 4.69 秒。一次四秒的小动作可能刚好落在两个采样点之间。预测整段所在的半分钟也不够。如果真值完全包含在这半分钟里，时间交并比最多是 4/30，约 0.133，连 0.3 的宽松门槛也过不了。

<div id="study" class="reading-point"></div>

## 研究动机

找动作发生的时刻，需要在少数候选区间里保留细节。写讲座摘要则要保留相隔很远的论点。前者适合逐步缩小搜索范围，后者需要覆盖分散证据。读报告时要留意两项实验各自多花了什么。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="hyperclova-omni-fig-7" %}

**显示候选区间。** [附录 C.5](https://arxiv.org/pdf/2612.43893v1#page=65) 把当前区间分为四个略有重叠的部分。每部分用一张带时间戳的 8 × 8 帧网格呈现，短区间可用的帧更少。相邻区间留出重叠，横跨边界的动作更有机会完整出现在其中一边。

**选择与回退。** 每轮最多一次工具调用。选中一段，就把它继续分成四块。若发现方向错了，退回上一层，刚刚排除的区间会被标记。上下文只留最近四张图，至多 40 轮。每格达到一秒精度时可以交出答案，直接写在文本中的区间也会被解析。

**跟一遍原图。** 目标是小龙在木梁上看鸟群飞过的片段。示例取自 Blender Foundation 的《Sintel》，影片长 888 秒，独立于基准。下面保留每次选择前的区间，最后一行同时列出模型查看的局部范围和返回的答案。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7 逐轮抄录 · 单例轨迹，单位秒，非测试集平均值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=22">图 7 逐轮抄录 · 单例轨迹，单位秒，非测试集平均值 ↗</a></caption>
    <thead><tr><th scope="col">轮次</th><th scope="col">当前范围</th><th scope="col">动作</th><th scope="col">下一段或答案</th></tr></thead>
    <tbody>
      <tr><th scope="row">1</th><td>0–888</td><td>选 B</td><td>205–478</td></tr>
      <tr><th scope="row">2</th><td>205–478</td><td>选 A</td><td>205–289</td></tr>
      <tr><th scope="row">3</th><td>205–289</td><td>选 D</td><td>263–289</td></tr>
      <tr><th scope="row">4</th><td>263–289</td><td>读 C 内的目标</td><td>279–283</td></tr>
    </tbody>
  </table>
</div>

若模型第四轮直接交出整个 C 段 275–283，交集 4 秒、并集 8 秒，IoU 是 0.5。缩到 279–283 才得到 1.0。用前者对照后者，可以看清为什么“找对一块”和“准确报时”要分开验收。

**训练怎样接上工具。** 负责工具和搜索的专家在长视频上练习多步定位，结果可按规则检查时用任务结果给分。它之后既指导学生的在线采样，也参与最终权重平均。因此同一组工具给所有模型使用，并不意味着所有模型都接受过等量的工具训练。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 同一模型换搜索方式

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.4 节和表 25 · ExtremeWhenBench，2,273 条查询，平均时间 IoU × 100 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=21">第 4.4 节和表 25 · ExtremeWhenBench，2,273 条查询，平均时间 IoU × 100 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">一次读取</th><th scope="col">允许搜索</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">Omni</th><td>9.0</td><td>34.1</td><td>+25.1</td></tr>
      <tr><th scope="row">Qwen4-35B-A3B</th><td>13.8</td><td>27.1</td><td>+13.3</td></tr>
      <tr><th scope="row">Qwen3.6-35B-A3B</th><td>12.6</td><td>8.2</td><td>−4.4</td></tr>
      <tr><th scope="row">Qwen3.5-35B-A3B</th><td>12.4</td><td>9.7</td><td>−2.7</td></tr>
    </tbody>
  </table>
</div>

预测区间与真值重合的时长除以二者并集，再逐题平均。Omni 和 Qwen4 的相对顺序翻转。Qwen3.6 只有不到 5% 的查询实际用了工具，往往在第一屏就作答。这里比较的是允许两种求解策略之后的结果，没有锁定总帧数、模型调用次数或时间。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 25 节选 · 搜索条件，达到各 IoU 门槛的查询比例 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=66">表 25 节选 · 搜索条件，达到各 IoU 门槛的查询比例 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">平均 IoU × 100</th><th scope="col">R@0.3</th><th scope="col">R@0.5</th><th scope="col">R@0.7</th></tr></thead>
    <tbody>
      <tr><th scope="row">Omni</th><td>34.1</td><td>44.9</td><td>36.3</td><td>25.1</td></tr>
      <tr><th scope="row">Haiku 5.5</th><td>30.3</td><td>41.8</td><td>32.0</td><td>20.5</td></tr>
      <tr><th scope="row">GPT-6 Luna</th><td>29.4</td><td>39.9</td><td>31.5</td><td>20.0</td></tr>
      <tr><th scope="row">Qwen4-35B-A3B</th><td>27.1</td><td>37.5</td><td>28.9</td><td>17.7</td></tr>
      <tr><th scope="row">Qwen3.6-35B-A3B</th><td>8.2</td><td>11.7</td><td>4.9</td><td>1.8</td></tr>
    </tbody>
  </table>
</div>

Haiku 和 GPT 使用高推理强度。Omni 在 0.5 门槛领先 Haiku 4.3 个百分点，但只有约四分之一的查询达到 0.7。若交付物是可直接裁切的短片，后一个比例比只报均值更有用。

### 换成必须读完全片的任务

{% include paper-figure.html id="hyperclova-omni-fig-15" %}

报告第 5.3 节演示了按主题分段、分别读取声画、再合并带时间戳笔记的流程。下表来自第 4.4 节，比较同一模型一次成文与先做分段笔记。它没有单独检验并行工作模型的贡献。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录 C.5 · AVLecSumm，395 场讲座、1,038 个问题，读者模型据摘要与配图答对的比例 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=65">附录 C.5 · AVLecSumm，395 场讲座、1,038 个问题，读者模型据摘要与配图答对的比例 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">一次成文</th><th scope="col">先做笔记</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">Omni</th><td>43.6</td><td>50.2</td><td>+6.6</td></tr>
      <tr><th scope="row">Qwen3-Omni</th><td>37.9</td><td>47.8</td><td>+9.9</td></tr>
      <tr><th scope="row">Gemma-4-31B</th><td>41.6</td><td>42.3</td><td>+0.7</td></tr>
      <tr><th scope="row">Qwen3.6-35B-A3B</th><td>40.8</td><td>39.1</td><td>−1.7</td></tr>
      <tr><th scope="row">Nemotron 3 Nano Omni</th><td>31.4</td><td>35.1</td><td>+3.7</td></tr>
    </tbody>
  </table>
</div>

五个读者模型据摘要与配图做题，Omni 不参与读者打分。作者重跑其中部分模型，其余取原基准论文。Omni 在语音相关问题上从 24.0 提到 46.4，整场调用次数中位数也从 2 次变成 10 次。总分增量的 95% 区间为 4.1 至 9.0。和 Qwen3-Omni 都做笔记时的差为 2.4，区间为 −0.4 至 5.2，跨过了零。前一个结果支持给 Omni 做分段笔记，后一个结果还不足以决定两个模型的排名。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在同一批长视频上固定累计解码词元和所见帧数，比较均匀采样、固定四分搜索、允许回退的搜索。记录目标第一次被排除的位置、回退救回率和每题耗时。本文只复算区间和得分，未重放视频实验。</p>
