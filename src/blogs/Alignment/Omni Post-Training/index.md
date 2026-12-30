---
layout: post
title: "技术报告 Alignment|HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services"
description: "核查偏好对、专家路由回放、局部惩罚与六教师蒸馏，分辨阶段检查点和最终合并模型。"
archive_title: "多模态后训练｜格式、推理和工具调用分别怎样纠错？"
topic: Alignment
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /blogs/alignment/omni-post-training/
---

NAVER CLOUD HyperCLOVA X Team · 2026 年 12 月 24 日提交，12 月 29 日列入 arXiv 公告 · [arXiv:2612.43893v1](https://arxiv.org/abs/2612.43893v1) · [原文 PDF](https://arxiv.org/pdf/2612.43893v1) · [报告解读](/technical-reports/hyperclova-x-omni/)

## Summary

要求听写时擅自翻译，6,338 道题里发生过 2,758 次。偏好优化后，这一项降到零。换到需要翻译的一个子集，647 题里仍错 631 题。前一项可以说明模型更常服从听写指令，单看它就判断双语能力变强，会错过最重要的反例。

## 领域问题

一条回答可以有正确推导、错误标签和失败的工具调用。若把整条轨迹都算错，训练信号会落到原本正确的部分。若只教会模型输出规定格式，最终任务仍可能做不完。NAVER 用不同阶段处理这两类问题。

<div id="study" class="reading-point"></div>

## 研究动机

要求转录时，翻译可以当作负例。要求翻译时，同样的译文又能当作正例。要学会这种条件关系，需要给同一类输出安排相反偏好。到了网页操作阶段，用户关心能否找到目标信息，一条固定标准答案很难覆盖全部正确路径。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="hyperclova-omni-fig-5" %}

**先校正回答偏好。** [第 3.4 节](https://arxiv.org/pdf/2612.43893v1#page=12)在长度归一化的 [DPO](/blogs/alignment/direct-preference-optimization/) 外加入权重 0.5 的正例负对数似然。约 73.9 万对样本里，图转 HTML 和语音各有约 1.1 万对。语音包含反向配对，防止一概回避翻译。用模型自己的错误答案做拒绝样本，也未必有利。作者在十项推理测试上看到的平均增益从 2.6 缩到 0.7–1.1 点。

**再把奖励落到出错的位置。** 每道可验证的题采多条答案，组内奖励减均值，不除标准差。全对或全错的组被过滤。对推理标签尚未闭合就结束、违规混入外语字符和重复开启推理标签三种情况，负优势给失败的词元，其余词元的这部分优势清零。若四条候选奖励为 1、1、0、0，中心化后是 0.5、0.5、−0.5、−0.5。这个例子只演示中心化，报告没有公开足以复算整条优化器更新的日志。

**低精度采样如何与训练对齐。** 专家前馈层的一部分使用 MXFP8，注意力用 BF16，路由器和输出头用 FP32。采样时记录每个位置选了哪些专家，训练时回放这份路由。路由器权重冻结，专家偏置仍小步调整。这样可以固定已采样轨迹经过的专家，舍入造成的词元概率偏差仍需重要性采样和分数中心化校正。这里的策略损失没有比率裁剪。

**把长任务拆给两位专家。** 通过可验证奖励训练后，工具搜索和计算机操作各复制一份权重，在各自环境里异步采样。每两次训练更新才刷新采样权重。两位专家用 [CISPO](/blogs/alignment/cispo/) 限制重要性权重，和主模型上一阶段的规则不同。网页无法访问等环境失败单列。

**六位教师怎样合并。** 学生先模仿成功轨迹，随后每一条提示只按来源选一位教师。三位多模态教师负责视觉推理、搜索和计算机操作，三位文本教师负责文本智能体、通用推理和韩语知识。学生在自己的轨迹上，用教师对当前词元的对数概率减去自己的值，截到 [−5, 5]。教师给 0.4、学生给 0.1 时，原始差为 ln 4，约 1.386。它衡量这一步的偏好差。重复调用等退化片段另受惩罚，覆盖上限为轨迹的 15%。可对照[多教师在线蒸馏](/blogs/alignment/multi-teacher-on-policy-distillation/)。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 27 · 后训练实际日程，提示按训练出现次数计">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=68">表 27 · 后训练实际日程，提示按训练出现次数计 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">记录数与单位</th><th scope="col">更新步数</th><th scope="col">每步采样</th></tr></thead>
    <tbody>
      <tr><th scope="row">DPO</th><td>738,877 对去重偏好</td><td>276</td><td>约 5.2M 词元</td></tr>
      <tr><th scope="row">主模型可验证奖励</th><td>286,720 条提示</td><td>320</td><td>896 题 × 16 条</td></tr>
      <tr><th scope="row">搜索专家</th><td>31,680 条提示</td><td>440</td><td>72 题 × 8 条</td></tr>
      <tr><th scope="row">操作专家</th><td>24,192 条提示</td><td>288</td><td>84 题 × 8 条</td></tr>
      <tr><th scope="row">蒸馏预热</th><td>34,013 条样本</td><td>60</td><td>未记录</td></tr>
      <tr><th scope="row">在线蒸馏</th><td>273,600 条提示</td><td>570</td><td>480 题 × 1 条</td></tr>
    </tbody>
  </table>
</div>

最后一行的 480 × 570 正好是 273,600。可验证奖励按排定批量得到 896 × 16 × 320 = 4,587,520 个候选位置，不能当作过滤后用于更新的有效轨迹数。蒸馏时未完成的长轨迹可跨步继续，落后太多才被舍弃。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 偏好训练究竟修复了什么

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.4 节 · 同一类错误在 DPO 前后出现的次数，越少越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=12">第 3.4 节 · 同一类错误在 DPO 前后出现的次数，越少越好 ↗</a></caption>
    <thead><tr><th scope="col">错误</th><th scope="col">题量或响应数</th><th scope="col">训练前</th><th scope="col">训练后</th></tr></thead>
    <tbody>
      <tr><th scope="row">格式错误</th><td>51,064</td><td>189</td><td>16</td></tr>
      <tr><th scope="row">要求转录却翻译</th><td>6,338</td><td>2,758</td><td>0</td></tr>
      <tr><th scope="row">要求 HTML 却给 Markdown 表格</th><td>60</td><td>2</td><td>6</td></tr>
      <tr><th scope="row">韩语指令与英语语音的翻译错误</th><td>647</td><td>631</td><td>631</td></tr>
    </tbody>
  </table>
</div>

第二行的错误率约从 43.52% 降到零。第三行样本小，却正好能揭示一种替代错误。HTML 表格排得更好和按要求选择 HTML 是两项能力。只看 27 项内部测试平均分从 77.2 到 78.3，观察不到这些方向相反的变化。

### 哪些分数属于中间模型

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.5 节 · 主模型可验证奖励训练前后，内部评测分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=13">第 3.5 节 · 主模型可验证奖励训练前后，内部评测分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">开始</th><th scope="col">结束</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">IFEval</th><td>81.9</td><td>94.8</td><td>+12.9</td></tr>
      <tr><th scope="row">MATH-Vision</th><td>71.2</td><td>82.7</td><td>+11.5</td></tr>
      <tr><th scope="row">LongVideoBench</th><td>59.3</td><td>68.9</td><td>+9.6</td></tr>
    </tbody>
  </table>
</div>

三者分别检验可核验指令、图像数学解题和长视频问答，能看出这一步的影响范围。作者说 28 项平均增加 4.5 点，表中选的是增长最大的例子。全部训练配方同时生效，无法单独算出路由回放贡献了几分。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.6 节 · 可验证奖励结束与最终合并后的内部评测，分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=14">第 3.6 节 · 可验证奖励结束与最终合并后的内部评测，分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">可验证奖励结束</th><th scope="col">合并后</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">VTC-Bench 图像工具</th><td>39.0</td><td>42.1</td><td>+3.1</td></tr>
      <tr><th scope="row">BrowseComp-Plus 检索问答</th><td>25.9</td><td>38.7</td><td>+12.8</td></tr>
      <tr><th scope="row">KCSAT 2026 韩语考试</th><td>85.7</td><td>88.0</td><td>+2.3</td></tr>
    </tbody>
  </table>
</div>

这三项覆盖不同教师的专长。对照跨过预热、蒸馏和合并，12.8 点只能归给整段变化。[第 3.7 节](https://arxiv.org/pdf/2612.43893v1#page=15) 给了更窄的一对。保留学生一半权重，两位操作专家各占四分之一。在最多 50 轮的 VTC-Bench 上，两次运行的分数从纯蒸馏检查点的 40.3 变成 43.8，平均轮数从 23.1 降为 15.5。此处终点与上一表的 42.1 口径不同，不能用 42.1 减 40.3 估计合并收益。

最后两次修改直接作用于权重。作者对照成功与失败样本的激活差，削弱漏写坐标的方向，另用长上下文前后位置的差处理检索漂移。这两步与专家权重平均的作用应分别验证。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保存可验证奖励结束、预热后、纯蒸馏、合并后和定向修改后五个检查点。在同一批题上固定工具版本、最大轮数和采样配置，分别统计格式无效、调用正确但结果错误、整题成功与有效调用数。本文只核对报告及批量算术，未重新训练。</p>
