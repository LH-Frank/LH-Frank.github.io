---
layout: page
title: "技术报告 GPT|GPT-6.3 Astra System Card"
description: "分析 1,000 条用户反馈对话的重答评测，区分原错复现、其他重大错误与推理预算。"
model: GPT
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /technical-reports/gpt-6-3-astra/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

OpenAI · 2026-12-11 · 系统卡 · [原文 PDF](https://deploymentsafety.openai.com/gpt-6-3-astra/gpt-6-3-astra.pdf)

<div id="study" class="reading-point"></div>

一位读者指出，模型把图中的蓝线认成了红线。修复后，它认对了颜色，却把图例中的“累计”读成了“当月”。这次算修好了吗？OpenAI 在[系统卡第 3.4 节](https://deploymentsafety.openai.com/gpt-6-3-astra)给了两种判法。这个图表示例是我的假设，恰好能说明为什么需要两名评分器。

## 先确定这 1,000 条对话代表谁

研究者从用户曾经报告事实错误的对话里选例，去标识后让新模型重新回答。错误既可能来自外部知识，也可能来自误读用户给的文字或图片。旧版保留 229 例，另加 771 例，比较模型也在这批题上重跑。题目换了近八成，直接拿旧卡的分数画时间趋势会把题库变化算成模型进步。

这是一个有意富集失败的回归测试集。一条错误要先发生、被发现，再被用户报告，才能进入抽样范围。没有收到反馈的错误和普通成功请求都缺少代表性。用这里的比例估算线上每天出错多少次，缺了最关键的抽样概率。

<div id="mechanism" class="reading-point"></div>

## 两个评分器各自能看到什么

这一节公开的是回放和评分过程。系统卡没有给出可用来解释纠错行为的内部架构图。可以直接比较的部分是同一条回答在两个评分器面前会留下什么记录。

| 评分器 | 它拿到什么信息 | 何时把一条回答记为错误 |
| --- | --- | --- |
| 原问题复现 | 用户当初指出的具体问题 | 再次犯了这一项错误 |
| 一般事实性 | 新回答中的主张 | 至少一项被判为重大错误 |

两列都按回答计数。同一段话连错三处，在第二列也只算一条。开头的例子若把“累计”错读判作重大错误，就会落在“原错消失、仍有重大错误”一格。反过来，重复一个轻微的旧错也可能只触发第一列。因此不能把两列相减来估算新引入错误的占比，还需要知道同一批回答上两个判断的交集。

<div id="comparison" class="reading-point"></div>

## 图 19 要沿着时间轴读

{% include paper-figure.html id="gpt-6-3-astra-fig-19" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="系统卡第 3.4 节 · 同一批 1,000 条对话，各自最高标准推理档">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-3-astra/gpt-6-3-astra.pdf#page=71">系统卡第 3.4 节 · 同一批 1,000 条对话，各自最高标准推理档 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">原错复现率 ↓</th><th scope="col">相较 6.3 Astra（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">GPT-6.2 Sol</th><td>4.3%</td><td>+0.9</td></tr>
      <tr><th scope="row">GPT-6.2 Astra</th><td>3.5%</td><td>+0.1</td></tr>
      <tr><th scope="row">GPT-6.3 Astra</th><td>3.4%</td><td>0</td></tr>
    </tbody>
  </table>
</div>

两代 Astra 只相差 0.1 个百分点。即使边际比例非常接近，也可能错在完全不同的题上。换到左幅的一般事实性评分，报告指出 6.3 Astra 的错误率反而略高于两款对照。针对旧问题的回归测试与整段回答的质量给出了不同排序。

图的横轴是平均模拟响应时间，采用对数刻度。允许最长 24 小时的特殊预算时，6.3 Astra 两个比例分别降到 2.1% 和 2.5%。这是放宽时间上限后的结果，不能当成即时聊天的表现。若要在固定响应时间内挑选模型，应该比较两条曲线在相近横坐标处的点。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.4 节 · 同一个 GPT-6.3 Astra，更换时间预算 ↓">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-6-3-astra/gpt-6-3-astra.pdf#page=71">第 3.4 节 · 同一个 GPT-6.3 Astra，更换时间预算 ↓ ↗</a></caption>
    <thead><tr><th scope="col">预算</th><th scope="col">原错复现率</th><th scope="col">回答含重大错误</th></tr></thead>
    <tbody>
      <tr><th scope="row">最高标准推理档</th><td>3.4%</td><td>正文未列精确值</td></tr>
      <tr><th scope="row">最长 24 小时</th><td>2.1%</td><td>2.5%</td></tr>
    </tbody>
  </table>
</div>

原错复现率少 1.3 个百分点。以 24 小时这行做一次边界计算，若两名评分器覆盖同一批回答，把表中比例当作精确值，两个事件的交集最低为 0，最高为 2.1%。因此只触发重大错误评分器的比例可以在 0.4% 到 2.5% 之间。这个范围已经足以说明，0.4 个百分点只对应其中一种极端情况，无法直接当成新错误率。

<div id="open-question" class="reading-point"></div>

## 如何让这项评测指导下一次修复

我会把同一对话在两个版本上的结果按四格配对，另记是否拒答、是否漏掉了用户要求的关键信息。只要少说一半内容就能降低犯错机会，用户可能仍然拿不到要找的数。报告没有给这份交叉表，以上是待做的验证。

可以再固定每题延迟，抽取“旧错消失、整段仍有错误”的样本交给盲审。审阅者标出新出错的句子，区分主动纠错、回避原问题和引入新事实这三种情况。

[Claude 5.2 的闭卷测验](/technical-reports/claude-fable-mythos-5-2/)把弃答单列了出来。两组实验放在一起读，最值得借用的是如何记录失败，分数本身没有公共分母。

</div>
