---
layout: page
title: "技术报告 Kimi|Meet Kimi K3.2 Flash, Our First Flash Model for Everyday Work"
description: "官方技术博客解读。核查两组图表与视觉题的工具设置，区分三个训练检查点的演示和定量对照。"
model: Kimi
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /technical-reports/kimi-k3-2-flash/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Moonshot AI · [2026-12-22 官方技术博客](https://www.kimi.com/en/blog/kimi-k3-2-flash) · [原始成绩表与脚注](https://kimi-img.kimi.ai/pub/slides/kimi-fs/managed-assets/78da8baa-7297-4fb5-8e6d-21dfb575e774.webp) · [研究目录](https://www.kimi.com/blog/)

在同一份成绩表中，Kimi K3.2 Flash 在 Chartography 上领先 DeepSeek-V4.1-Flash-1214 **35.0 分**。查看标有 Python 的同名任务，两者只差 **4.8 分**。挑哪一行取决于你要评估直接读图，还是允许助手用程序辅助处理图表。

本页依据发布博客和配套原表。发布时公告把 API 和开放权重列为后续计划，未附独立架构报告。此前 [Kimi K3 的参数和训练设计](/technical-reports/kimi-k3/)不能直接套到 Flash 上。

12 月 23 日复核时，官方博客的发布日期已从首次存档的 12 月 21 日改为 22 日。[Kimi API 快速入门](https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart)给出了模型名和调用示例，页首仍标注平台暂未开放，需联系销售获取访问权限。本文没有验证账号权限，也未在官方模型目录找到 Flash 的独立权重。

## 同一项任务，先对齐工具栏

下表按官方图的 ChartoGraphy 与 ChartoGraphy w/ python 两行抄录，最后一列为后者减前者。图中对比使用 Max 推理档，K3.2 Flash 的温度为 1.0，top-p 为 0.95。

| 模型 | 常规行 | 标注 Python | 差值 |
| --- | ---: | ---: | ---: |
| Kimi K3.2 Flash | 59.6 | 88.4 | +28.8 |
| DeepSeek V4.1 Flash 1214 | 24.6 | 83.6 | +59.0 |
| MiniMax M4 | 28.6 | 77.4 | +48.8 |
| GPT 6.2 Sol | 74.6 | 89.2 | +14.6 |
| Claude Opus 5.5 | 64.4 | 89.0 | +24.6 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

Kimi 在两行都排第三。它与该表最高分的距离却从 15.0 分缩到 0.8 分。一般读图、裁剪放大、提取数值和算术都可能影响答案。原表没有逐题工具轨迹或重复试验的区间，不能据此断言 Python 具体修复了哪个环节，也不能判断最后 0.8 分是否稳定。

还有一处容易误读。Kimi 表中的 ProgramBench 给 Opus 5.5 记 65.0 分，而 [Anthropic 的 166 题筛选版](/blogs/agents/programbench/)在无余额提示时报告 91.2%。Kimi 注明 Flash 的编程测试使用 Claude Code，未列出能与 Anthropic 逐一匹配的题目、时限和测试过滤规则。两个数不能直接用来衡量模型进退。

## 五次回答，挑最好和取平均相差多少

ZeroBench_main 同时提供 avg@5 和 pass@5。K3.2 Flash 在常规行分别为 31.8 和 40.0，在 Python 行为 45.6 和 60.0。前一个指标增加 13.8 分，后一个增加 20.0 分。若产品只能交付一个答案，还需要知道它能否辨认五次里的正确答案。

一个可行的对照是固定原图和问题，分别让模型直接答、只用裁剪放大、只对已提取的数值做计算、两者都用。把坐标或图例定位错、数值抄错和计算错分别记录，再检查工具在哪类题目上挽回得最多。这组实验尚未执行。

## 强化学习展示了什么

博客给三个训练检查点相同的 Godot 4 微型花园任务，要求用程序生成视觉素材。作者描述了构图、折射和随游戏状态变化的光效等差别。相同提示让读者能对照成品，但单个展示没有提供多随机种子的分布，也没有隔离奖励设计、训练步数和采样差异。

Flash 支持百万词元上下文与原生图像、视频输入。官方同时列出解释过长、Max 档思考过多和探索范围过宽等局限，日常使用建议考虑 Low 或 High。若要评估小模型分担工作后的效果，可以先看[Pro 规划、Flash 执行的成本算例](/blogs/agents/kimi-pro-flash/)。本文核对了原始网页与成绩图，未调用模型。

</div>
