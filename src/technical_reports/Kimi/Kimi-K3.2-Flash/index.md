---
layout: page
title: "技术报告 Kimi|Meet Kimi K3.2 Flash, Our First Flash Model for Everyday Work"
description: "对照五个模型的图表成绩，拆解工具带来的分差、五次采样的覆盖率，以及定位与计算各自需要的对照。"
model: Kimi
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /technical-reports/kimi-k3-2-flash/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Moonshot AI · [2026-12-22 官方技术博客](https://www.kimi.com/en/blog/kimi-k3-2-flash) · [更新版成绩表与脚注](https://kimi-img.kimi.ai/pub/slides/kimi-fs/managed-assets/83d3cb46-f214-4f02-9a2a-1e798fa53f31.webp) · [首次存档时的成绩表](https://kimi-img.kimi.ai/pub/slides/kimi-fs/managed-assets/78da8baa-7297-4fb5-8e6d-21dfb575e774.webp) · [研究目录](https://www.kimi.com/blog/)

<div id="study" class="reading-point"></div>

同一份成绩表中，Kimi K3.2 Flash 在 Chartography 常规设置下领先 DeepSeek-V4.1-Flash-1214 **35.0 分**。换到标有 Python 的一行，领先只剩 **4.8 分**。如果你在为图表助手选模型，这两行分别适合回答什么问题？

先看分差为什么变小。Kimi 自己提高了 28.8 分，DeepSeek 提高了 59.0 分。后者多提高的 30.2 分，恰好等于两次分差之差。**工具配置变动后，两个系统之间可观察到的差距大幅缩小。** 至于哪个模型更擅长从像素中提取数据，还需要把定位、读数和运算分开。

本页依据发布博客和配套原表。发布时公告把 API 和开放权重列为后续计划，未附独立架构报告。此前 [Kimi K3 的参数和训练设计](/technical-reports/kimi-k3/)不能直接套到 Flash 上。

12 月 23 日复核时，官方博客的发布日期已从首次存档的 12 月 21 日改为 22 日。当日存档的 [Kimi API 快速入门](https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart)给出了模型名和调用示例，当时仍需联系销售获取权限。

**12 月 29 日复核。** 上述英文快速入门的访问条件已改为账户需有可用余额，示例使用 `kimi-k3.2-flash`。文档说明思考始终开启，`reasoning_effort` 默认取 `max`，还可选 `low`、`medium`、`high` 和 `xhigh`。测量图表问答的延迟时应显式记录这一项，避免把不同推理预算的差异归入视觉能力。本文未用付费账号试调，在 [Moonshot AI 的公开模型目录](https://huggingface.co/moonshotai)也未找到 Flash 的独立权重。

<div id="mechanism" class="reading-point"></div>

## 读图、运算与核对分别会出什么错

可以按任务需要把图表助手拆成三个可观察的环节。下面分析的是答题过程，发布资料没有给出 Flash 内部的网络结构。

**定位与读数。** 先按图例选系列，再找横坐标和纵轴单位。如果选成相邻月份，后面的每一步运算都可能正确，答案却仍然错。让模型返回两个读数和各自的图中位置，才能检查这一步。

**程序执行。** 题目问增长率时，Python 可以替读者计算新旧两期的比值。旧值选成分子、把百分数和百分点混用，程序也能顺利运行。需要把传入的数、单位和算式一起留下。

**答案选择。** 五次尝试可能各有不同读数。挑一次正确结果所需要的核验信息，与平均一次尝试可以达到的成绩有区别。下面先固定工具比较模型，再固定模型比较五次作答的汇总方法。

<div id="comparison" class="reading-point"></div>

## 先按工具设置比较，再看排名

下表取官方成绩图中的 Chartography 和 Chartography w/ python 两行。两版图在这两行及下文的 ZeroBench 分数上一致。表注写明使用 Max 推理档，Flash 的温度为 1.0，top-p 为 0.95。常规行没有标注 Python，图中没有逐项列出这一行的工具权限。

{% include paper-figure.html id="kimi-k3-2-flash-chartography" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="官方成绩图 · Chartography 两种设置，末列为差值">
  <table>
    <caption class="evidence-note"><a href="https://www.kimi.com/en/blog/kimi-k3-2-flash">官方成绩图 · Chartography 两种设置，末列为差值 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">常规行</th><th scope="col">标注 Python</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">Kimi K3.2 Flash</th><td>59.6</td><td>88.4</td><td>+28.8</td></tr>
      <tr><th scope="row">DeepSeek V4.1 Flash 1214</th><td>24.6</td><td>83.6</td><td>+59.0</td></tr>
      <tr><th scope="row">MiniMax M4</th><td>28.6</td><td>77.4</td><td>+48.8</td></tr>
      <tr><th scope="row">GPT 6.2 Sol</th><td>74.6</td><td>89.2</td><td>+14.6</td></tr>
      <tr><th scope="row">Claude Opus 5.5</th><td>64.4</td><td>89.0</td><td>+24.6</td></tr>
    </tbody>
  </table>
</div>

Kimi 在这五个模型中两行都排第三。它与该表最高分的距离却从 15.0 分缩到 0.8 分。一般读图、裁剪放大、提取数值和算术都可能影响答案。原表没有逐题工具轨迹或重复试验的区间，不能据此断言 Python 具体修复了哪个环节，也不能判断最后 0.8 分是否稳定。

### 低起点的模型天然有更大的提升空间

可以把每个模型的增量除以它与满分 100 的初始距离。Kimi 缩短了 28.8 ÷ 40.4 ≈ **71.3%** 的距离，DeepSeek 缩短了 59.0 ÷ 75.4 ≈ **78.2%**。换算后，DeepSeek 的相对增幅仍然较大。两个模型起点不同，按这个比例看，差距比直接比较 59.0 和 28.8 小得多。

这个比例还不能解释为「把原先错的题修好了多少」。举一个简化的配对例子，假设 100 题中常规设置答对 60 题，允许用程序后答对 88 题。可能有 28 道错题变对，原来的 60 道全部保留。也可能有 40 道错题变对，同时丢掉了原来做对的 12 道。两种系统的总分完全一样，后一种更需要在调用工具前判断风险。

### 哪些数字可以跨报告对照

[Claude 5.6 系统卡](/technical-reports/claude-opus-sonnet-5-6/)第 8.13.1 节给 Opus 5.5 的两项成绩是 64.4% 和 89.0%，恰与 Kimi 表中的数字相同。Anthropic 还说明，工具组有包含图片和标准库的容器以及裁剪工具。两份表的一行吻合，不能据此认定 Flash 的图片预处理、运行环境和裁判也完全相同。

还有一处容易误读。Kimi 表中的 ProgramBench 给 Opus 5.5 记 65.0 分，而 [Anthropic 的 166 题筛选版](/blogs/agents/programbench/)在无余额提示时报告 91.2%。Kimi 注明 Flash 的编程测试使用 Claude Code，未列出能与 Anthropic 逐一匹配的题目、时限和测试过滤规则。两个数不能直接用来衡量模型进退。

## 五次回答，挑最好和取平均相差多少

ZeroBench_main 的 avg@5 按五次作答取平均，pass@5 按题检查至少有一次成功。K3.2 Flash 从常规设置换到 Python 后，前者多 13.8 分，后者多 20.0 分。若产品只能交付一个答案，还需要知道它能否选出正确答案。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="官方成绩图 · ZeroBench_main，开放 Python。末列为 pass@5 减 avg@5，百分点">
  <table>
    <caption class="evidence-note"><a href="https://www.kimi.com/en/blog/kimi-k3-2-flash">官方成绩图 · ZeroBench_main，开放 Python。末列为 pass@5 减 avg@5，百分点 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">avg@5</th><th scope="col">pass@5</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">K3.2 Flash</th><td>45.6</td><td>60.0</td><td>14.4</td></tr>
      <tr><th scope="row">GPT 6.2 Sol</th><td>58.2</td><td>63.0</td><td>4.8</td></tr>
      <tr><th scope="row">Opus 5.5</th><td>55.8</td><td>65.0</td><td>9.2</td></tr>
    </tbody>
  </table>
</div>

ZeroBench 上，GPT 比 Opus 的平均成绩高 2.4 分，至少命中一次却低 2 分。Flash 两列相差 14.4 分，意味着选择器有较大改进空间。五次共享的系统性读图错误仍无法靠重选修复，差值也不是实际可兑现的收益。

### 从五次采样推回哪些题可能值得重试

若 avg@5 表示每题五次中答对的比例再按题平均，pass@5 表示至少答对一次的题目占比，且二者来自同一批等权题、同五次二元判分，就能推回一个条件均值。把每题答对的总次数加起来，再除以至少答对一次的题数即可。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="官方成绩图 · 按五次平均与至少一次命中率复算">
  <table>
    <caption class="evidence-note"><a href="https://www.kimi.com/en/blog/kimi-k3-2-flash">官方成绩图 · 按五次平均与至少一次命中率复算 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">五次均分</th><th scope="col">至少一次答对</th><th scope="col">有成功记录的题平均答对次数</th></tr></thead>
    <tbody>
      <tr><th scope="row">常规</th><td>31.8%</td><td>40.0%</td><td>3.98 / 5</td></tr>
      <tr><th scope="row">Python</th><td>45.6%</td><td>60.0%</td><td>3.80 / 5</td></tr>
    </tbody>
  </table>
</div>

常规设置下，5 × 31.8 ÷ 40.0 = 3.975。Python 设置下，5 × 45.6 ÷ 60.0 = 3.80。**能答对至少一次的题覆盖得更广，但这批题内部的平均成功次数略低。** 一种可能是工具让新的一批难题偶尔也能答对。两组被选中的题目不同，原表没有逐题记录，无法断言同一道题变得更不稳定。

给用户交付一条答案时，还得有办法选中正确候选。若从五条里等概率随机抽一条，期望得分就是五次均分。若有完美的正确性判别器，才有机会达到 pass@5。Python 组两者相差 14.4 分。对只允许输出一次的系统，这个距离提示我们应单独测选择器。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　只允许选择器查看候选、原图与程序输出，比较多数票和独立核验的单答准确率，同时计入五次运行费用。</p>

## 一道图表题怎样定位错误

设一张双轴图上有「销售额」和「同比增速」两条线，问题是计算两个月的增速相差多少个百分点。模型把右轴刻度当成左轴，后面的减法再准确也没有用。为了区分错误发生的位置，可以给同一张图、同一道题依次做以下对照。

| 条件 | 允许的操作 | 重点检查 |
| --- | --- | --- |
| 原图作答 | 直接输出两个读数和差值 | 系列、月份、坐标轴是否匹配 |
| 只放大 | 可裁剪，禁用程序运算 | 小刻度和图例是否读对 |
| 只计算 | 冻结第一组读数，仅用程序求差 | 排除重新读图造成的变化 |
| 放大并计算 | 同时开放两种操作 | 是否引入新的定位或单位错误 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

固定模型、题序、图像分辨率、推理预算和评分规则。每题记录两个坐标、两个读数、单位和最终结果，再按原先错转对、对转错分别计数。若只计算已经能挽回多数错误，优先改善算术。若放大有用而算术无效，再细看小字、双轴和图例。以上是建议的实验，官方表没有给出四组实测值。

## 强化学习展示了什么

博客给三个训练检查点相同的 Godot 4 微型花园任务，要求用程序生成视觉素材。作者描述了构图、折射和随游戏状态变化的光效等差别。相同提示让读者能对照成品，但单个展示没有提供多随机种子的分布，也没有隔离奖励设计、训练步数和采样差异。

以玻璃折射为例，单张截图能显示某个视角下的观感，却看不出切换场景后是否仍然正确。若要检验强化学习是否改善了交互实现，可对每个检查点固定多组操作序列，依次测试启动、状态切换和复位，用程序记录是否报错，再让看不到检查点信息的评审单独给画面打分。这样才能区分程序更可靠与画面更漂亮。

Flash 支持百万词元上下文与原生图像、视频输入。官方同时列出解释过长、Max 档思考过多和探索范围过宽等局限，日常使用建议考虑 Low 或 High。若要评估小模型分担工作后的效果，可以先看[Pro 规划、Flash 执行的成本算例](/blogs/agents/kimi-pro-flash/)。本文核对了原始网页与成绩图，未调用模型。

</div>
