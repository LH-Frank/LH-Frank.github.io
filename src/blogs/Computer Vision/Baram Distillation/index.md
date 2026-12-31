---
layout: post
title: "技术报告 Computer Vision|Baram Technical Report: Real-Time Audio-Driven Talking-Avatar Video Generation"
description: "对照表 6、23、29，追踪教师轨迹回归、自生成历史、双向评分与最后一步缓存复用。"
archive_title: "三步视频蒸馏｜为什么更早开口，整段反而算得更慢？"
topic: Computer Vision
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/computer-vision/baram-distillation/
---

Geonsu Lee 等，Neosapience · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46015v1](https://arxiv.org/abs/2612.46015v1) · [报告 PDF](https://arxiv.org/pdf/2612.46015v1)

## Summary

[Baram](/technical-reports/baram/) 附录表 29 把输入、种子、模型和采样步数都固定下来。块因果模式只需要 0.48 秒音频就能开始输出，双向模式需要 1.44 秒。但在这组没有编译与末步复用的对照里，前者生成加解码的实时因子是 2.011，后者只有 1.384。

## 领域问题

双向教师生成一段视频时可以利用未来帧。在线生成要在后半句话还没到时交出前半句。把教师的注意力直接裁掉会改变它能看到的条件，缩短采样又改变了它要跨过的噪声区间。

<div id="study" class="reading-point"></div>

## 研究动机

三步学生要同时学会大步去噪和处理自己刚画出的历史。若训练时总给一段干净历史，第一块的小误差在下一块会变成没见过的输入。报告先教学生走完一条轨迹，再让它暴露自己的累积误差。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="baram-fig-10" %}

**改注意力。** 每块含三个潜帧，块内双向读取。块间只保留首块和前一块，另看当前块。当前块内部仍可协调口型，旧块逐出后，计算规模不随对话总时长线性增长。训练首块包括参考潜帧和最初的生成内容，部署时会替换成三份参考。

**轨迹回归。** 用带文字、语音两种引导的教师生成轨迹，记录中间点与干净终点。学生从中间点预测终点，最小化均方误差。论文说这一阶段输出偏模糊，作用是让新注意力模式下的几步预测有一个可用起点。

**分布匹配。** 学生接着自己的输出生成整段，给整段加噪。冻结教师提供目标分布的分数，另一套在线训练的网络估计学生分布的分数。两者都能双向检查整段。式 2 用两者的差和学生的导数更新生成器。部署时不再运行这两个评分器，教师引导比例已进入蒸馏目标。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 23 · 教师和学生的训练配置，步数按阶段记录">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=46">附录表 23 · 教师和学生的训练配置，步数按阶段记录 ↗</a></caption>
    <thead><tr><th scope="col">环节</th><th scope="col">输入或设置</th><th scope="col">更新与批量</th></tr></thead>
    <tbody>
      <tr><th scope="row">教师引导</th><td>文字 5，音频 3</td><td>目标网络冻结</td></tr>
      <tr><th scope="row">轨迹回归</th><td>4,000 条，动画占 50%</td><td>1,000 步，批量 384</td></tr>
      <tr><th scope="row">分布匹配</th><td>学生自生成上下文</td><td>3,500 步，批量 256</td></tr>
      <tr><th scope="row">跟踪学生分布</th><td>学习率 4 × 10⁻⁷</td><td>生成器每更 1 次更新 5 次</td></tr>
      <tr><th scope="row">学生每块推理</th><td>时间点 1000、952、636</td><td>3 步，无额外引导</td></tr>
    </tbody>
  </table>
</div>

最后一块之前，若不复用末次去噪得到的键值，还要做一次干净状态的前向来更新缓存。末步复用省掉这次计算，也改变了下一块读到的条件。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 29 · 同一 H100，12 条 9–12 秒片段各两次，FP8、INT8 解码、直接执行。RTF 越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=50">表 29 · 同一 H100，12 条 9–12 秒片段各两次，FP8、INT8 解码、直接执行。RTF 越低越好 ↗</a></caption>
    <thead><tr><th scope="col">注意力</th><th scope="col">首块所需音频，秒</th><th scope="col">生成 RTF</th><th scope="col">解码 RTF</th><th scope="col">总 RTF 均值</th><th scope="col">总 RTF P95</th></tr></thead>
    <tbody>
      <tr><th scope="row">块因果</th><td>0.48</td><td>1.912</td><td>0.099</td><td>2.011</td><td>2.137</td></tr>
      <tr><th scope="row">窗口内双向</th><td>1.44</td><td>1.290</td><td>0.094</td><td>1.384</td><td>1.503</td></tr>
    </tbody>
  </table>
</div>

两行都不编译 DiT 块，不开 CUDA 图和末步复用。总 RTF 的差为 0.627，生成部分占 0.622。第一列测的是需要多少输入，首帧还要等计算和传输。作者没有用这两行分离每个算子的成本。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 及其紧随说明 · H100，单独计稳态网络，单位为毫秒每 12 帧，越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=20">表 6 及其紧随说明 · H100，单独计稳态网络，单位为毫秒每 12 帧，越低越好 ↗</a></caption>
    <thead><tr><th scope="col">块因果实现</th><th scope="col">均值</th><th scope="col">比较时多做的事</th></tr></thead>
    <tbody>
      <tr><th scope="row">BF16 直接执行</th><td>245.219</td><td>起点</td></tr>
      <tr><th scope="row">逐块编译</th><td>122.349</td><td>编译网络块</td></tr>
      <tr><th scope="row">再开图与运动回放</th><td>123.861</td><td>捕获与回放</td></tr>
      <tr><th scope="row">再改 FP8</th><td>103.098</td><td>改变数值精度</td></tr>
      <tr><th scope="row">再复用末步键值</th><td>92.015</td><td>省更新前向</td></tr>
    </tbody>
  </table>
</div>

回放后平均耗时反而上升，但论文报 P95 改善 3.05%。FP8 的最近对照是 123.861 毫秒。末步复用将用时再减 10.75%，换成吞吐口径约增 12.05%。两者分母不同。表 6 采用稳态计时，表 29 包含开头较慢的调用，不能直接比较两表的绝对耗时。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在表 29 的同一批片段上交叉切换注意力与编译，保留统一的计时起点。逐次记录音频可用、开始计算、解码和送达的时刻，并与逐块干净重算比较嘴形和身份。这项实验还没有运行。</p>
