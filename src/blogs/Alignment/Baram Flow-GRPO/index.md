---
layout: post
title: "技术报告 Alignment|Baram Technical Report: Real-Time Audio-Driven Talking-Avatar Video Generation"
description: "分开读 282 条样例里的均值、尾部事件与配对区间。背景更稳的同时，亮度漂移也在增加。"
archive_title: "Flow-GRPO｜从双向模型移来的奖励，三步学生还能保留多少？"
topic: Alignment
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/alignment/baram-flow-grpo/
---

Geonsu Lee 等，Neosapience · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46015v1](https://arxiv.org/abs/2612.46015v1) · [报告 PDF](https://arxiv.org/pdf/2612.46015v1)

## Summary

给 [Baram](/technical-reports/baram/) 的双向模型加上强化学习适配器，不稳定片段占比从 20.2% 降到 10.6%。把同一适配器合进三步学生，这个比例从 4.6% 变成 5.3%。学生的背景平均抖动却下降了。全片的平均变化和越过阈值的片段占比可以朝两个方向走。

## 领域问题

三步学生几乎是确定性生成。为了算组内奖励强行增加采样噪声，采样时出现的好片段未必能在真实推理路径上重现。附录 A.2 记录了直接优化手部质量的尝试。固定输入和噪声后，作者没有辨认出其中一组 GRPO 带来的权重效果，在线偏好优化又引入模糊。

<div id="study" class="reading-point"></div>

## 研究动机

多步模型本来就有较长的采样轨迹，便于在前几步引入随机性。它与学生有相同的参数形状和共同初始化来源。把更新限制在低秩子空间后，可以直接合入学生。合得进去只保证维度兼容，收益要在两套采样器上分别测。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="baram-fig-7" %}

**采样与更新。** 表 25 使用双向第二阶段权重，16 步采样，前六步中选连续两步加入随机性，只有这一小段参与策略梯度。自注意力和文字交叉注意力的查询、键、值和输出投影加秩 128、α 为 64 的 LoRA，音频注意力冻结。

**组内比较。** 每轮 128 组条件，每组生成 16 段，共 2,048 段。每个奖励先减同条件均值，分母取该项奖励在这批所有组中的最大组内标准差。这样某组几乎全相同的微小差异不会被单独放大。各项加权后进入带裁剪和 KL 约束的更新。每次用 1,024 段，每轮两次，50 轮得到 100 次更新。

**奖励和看不到的缺陷。** 身份余弦权重 5，全局抖动奖励权重 2。同步、两项 HPSv3、动作质量与文本对应各为 1。亮度漂移没有直接进入奖励。选点还看了训练目录中的 48 个固定窗口，不能当成独立的验证集。

{% include paper-figure.html id="baram-fig-11" %}

图 11 右侧测的是 294 个开发样例。较长训练同时降低身份权重、增加 KL 系数，因此两条线的差不能单独归因于训练长度。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 19 · 同一批动作指令 282 例，身份只用 258 个人物样例。抖动为像素每帧，亮度为 CIELAB 明度漂移的第 95 百分位">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=37">表 19 · 同一批动作指令 282 例，身份只用 258 个人物样例。抖动为像素每帧，亮度为 CIELAB 明度漂移的第 95 百分位 ↗</a></caption>
    <thead><tr><th scope="col">模型与适配器</th><th scope="col">身份 ↑</th><th scope="col">GMI 均值 ↓</th><th scope="col">不稳 % ↓</th><th scope="col">背景抖动 ↓</th><th scope="col">亮度漂移 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">双向</th><td>0.774</td><td>0.608</td><td>20.2</td><td>0.277</td><td>0.702</td></tr>
      <tr><th scope="row">双向 + RL</th><td>0.831</td><td>0.491</td><td>10.6</td><td>0.166</td><td>1.421</td></tr>
      <tr><th scope="row">三步</th><td>0.754</td><td>0.451</td><td>4.6</td><td>0.176</td><td>0.412</td></tr>
      <tr><th scope="row">三步 + RL</th><td>0.822</td><td>0.428</td><td>5.3</td><td>0.126</td><td>0.685</td></tr>
    </tbody>
  </table>
</div>

GMI 对整幅画的共同平移去掉慢变化，取一秒滑窗内高频残差均方根的最大值。大于 0.8 判为不稳。背景抖动另外用边缘带光流估计，不直接参与奖励。一批片段的平均值可以下降，同时有更多片段刚好越过阈值。0.8 由作者观察评测集确定，不能直接当作所有分辨率的通用阈值。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 20 节选 · 学生加适配器减原学生，按 282 个样例配对重采样 10,000 次">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=37">表 20 节选 · 学生加适配器减原学生，按 282 个样例配对重采样 10,000 次 ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">平均差</th><th scope="col">95% 区间</th><th scope="col">数值下降的样例</th></tr></thead>
    <tbody>
      <tr><th scope="row">背景抖动</th><td>−0.050</td><td>[−0.066, −0.037]</td><td>219</td></tr>
      <tr><th scope="row">GMI</th><td>−0.023</td><td>[−0.054, 0.003]</td><td>140</td></tr>
      <tr><th scope="row">运动像素占比，百分点</th><td>+1.1</td><td>[0.4, 1.7]</td><td>97</td></tr>
      <tr><th scope="row">亮度漂移</th><td>+0.272</td><td>[0.232, 0.314]</td><td>60</td></tr>
    </tbody>
  </table>
</div>

背景抖动的区间全在零以下，GMI 跨零。亮度漂移的配对差为 +0.272，表 19 显示值相减得 +0.273，保留配对表精度。这里的学生使用 BF16 研究路径，不能把服务版不同精度和解码器的数据混进此表。作者也没有单独移除 GMI 奖励。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同训练预算下交叉开关亮度约束与 GMI 奖励。按同一输入给教师和学生分别生成，记录不稳阈值两侧的逐例迁移，并让评审判断运动是否自然。这可以区分消除抖动与压制正常动作。</p>
