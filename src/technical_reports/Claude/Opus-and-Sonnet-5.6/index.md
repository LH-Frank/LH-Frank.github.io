---
layout: page
title: "技术报告 Claude|System Card: Claude Opus 5.6 and Sonnet 5.6"
description: "从上下文余额提示、图表重绘和桌面任务三组对照，区分模型进步、工具帮助与评分变化。"
model: Claude
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /technical-reports/claude-opus-sonnet-5-6/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Anthropic · 2026-12-21 发布 · [系统卡 PDF](https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf) · [发布说明](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)

<div id="study" class="reading-point"></div>

给两代 Opus 同样大小的上下文窗口，让它们根据程序的行为重建项目。旧版领先 12.6 个百分点。每走一步告诉它们还剩多少词元，再测一次，新版反超 4.3 个百分点。**如果只报其中一行，读者会选出不同的模型。**

<div id="mechanism" class="reading-point"></div>

## 先看智能体能看到什么

系统卡第 230–231 页的 ProgramBench 从 200 个任务中排除了 34 个参考程序自身通过率低于 90% 的任务。其余 166 个任务也只保留参考程序能通过的测试。运行框架给每个任务一个 100 万词元窗口，取消了原评测的六小时时限。

{% include paper-figure.html id="programbench-fig-2" caption="ProgramBench 原论文的任务构造图。它说明为何评测器能运行隐藏测试，Claude 5.6 系统卡另行修改了任务集合、窗口提示和时间预算。" %}

<div id="comparison" class="reading-point"></div>

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 8.10.1 节 · ProgramBench 隐藏测试通过率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf#page=231">第 8.10.1 节 · ProgramBench 隐藏测试通过率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">不显示余额</th><th scope="col">逐步显示余额</th><th scope="col">变化（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">Opus 5.5</th><td>91.2%</td><td>91.1%</td><td>−0.1</td></tr>
      <tr><th scope="row">Opus 5.6</th><td>78.6%</td><td>95.4%</td><td>+16.8</td></tr>
      <tr><th scope="row">Sonnet 5.6</th><td>80.5%</td><td>92.6%</td><td>+12.1</td></tr>
      <tr><th scope="row">Fable 5.2</th><td>85.6%</td><td>91.6%</td><td>+6.0</td></tr>
    </tbody>
  </table>
</div>

表中是隐藏测试通过率。无提示时 Opus 5.6 有 52% 的任务在提交前耗尽上下文，Opus 5.5 为 39%。耗尽前可能已经写出了能通过部分测试的实现。系统卡没有列出提示后逐题的耗尽情况和提交状态，无法把 16.8 个百分点全部归给及时提交。

还要留意执行者。两款 5.6 的防护机制分别影响了 2.4% 和 1.2% 的任务，其中多数主要由回退模型完成。[ProgramBench 方法笔记](/blogs/agents/programbench/)进一步对照原论文的计分单位。

### 为何只看一个版本会漏掉重要信息

把有提示与无提示的得分相减，新版提高 16.8 个百分点，旧版下降 0.1 个百分点。两代对这一提示的反应相差 **16.9 个百分点**。如果产品本来就逐步报告剩余词元，应该优先比较 95.4% 和 91.1%。若产品只给一次固定窗口，78.6% 和 91.2% 更接近实际设置。

想进一步知道模型把时间用在了哪里，可以在每道题上记录第一次通过基本测试、最后一次有效修改和最终提交的时间。再增加一组等长的普通进度提示。如果普通提示也能改善提交率，提醒收尾本身就有作用。若只有准确余量有用，才更支持模型根据数值调整任务计划。这项对照尚未执行。

## 图表题里，升级模型和开放工具分别带来多少收益

第 8.13.1 节的 Chartography 有 100 项任务，包含等高线图、风玫瑰图和桑基图等。不同图表能读到的精度不同，专家逐题设定可接受的答案区间。主实验用 Gemini 3.5 Flash 评分，工具组提供图像裁剪和带图片文件、标准库的容器。下面按图 8.13.1.A 摘录 Max 档五次运行的均值。

{% include paper-figure.html id="claude-opus-sonnet-5-6-fig-8-13-1-A" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 8.13.1.A · Chartography，分差为有工具减无工具">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf#page=237">图 8.13.1.A · Chartography，分差为有工具减无工具 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">无工具</th><th scope="col">有工具</th><th scope="col">差值（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">Opus 5.5</th><td>64.4%</td><td>89.0%</td><td>+24.6</td></tr>
      <tr><th scope="row">Opus 5.6</th><td>77.8%</td><td>92.0%</td><td>+14.2</td></tr>
      <tr><th scope="row">Sonnet 5.5</th><td>61.6%</td><td>90.2%</td><td>+28.6</td></tr>
      <tr><th scope="row">Sonnet 5.6</th><td>78.2%</td><td>89.4%</td><td>+11.2</td></tr>
    </tbody>
  </table>
</div>

**同一家族的升级收益，在无工具组更明显。** Opus 两代差距由 13.4 个百分点缩到 3.0，Sonnet 由 16.6 变成 −0.8。后者只是均值轻微反向，不能据此认定旧版稳定胜出。若产品只能接收截图，直接读图能力很有价值。若已内置放大和计算功能，则应在相同成本下比较工具组，尤其要看哪些图型仍然容易错。

另一个细节藏在第 237 页脚注 10。主表每项采用五次没有被复现文本过滤器中断的运行。若把受影响的运行也包括进来，Opus 5.6 的无工具和有工具成绩为 78.2% 和 91.3%，增益从 14.2 变为 13.1 个百分点。Sonnet 5.6 对应为 78.2% 和 89.2%。结论方向保留，但如果只比较相差不到一分的模型，这个处理就值得事先约定。

### 换掉原始数据，可以排除记忆干扰吗

图 8.13.1.C 给原来 100 个任务换了一批数据与答案，按原图型重绘。五个模型在重绘图上都得到更高分。Opus 5.6 从 79.5% 升至 87.3%，Sonnet 5.6 从 76.3% 升至 81.8%。这里应该拿 **87.3 减 79.5**，得到 7.8 个百分点。若误用上表的 77.8%，就会多算 1.7 个百分点。

原因是重绘实验另行运行，全部禁用工具，换用 Sonnet 4.6 评分，并排除了裁判未能打分的约 1%–3% 答案。重绘还可能改变数据点之间的距离、曲线交叉次数和标签遮挡。新图得分高，既可能因为新图更易读，也可能因为模型本就能读出图中的信息。

要检验记忆干扰，可以固定画布、坐标范围、标签位置与容差，只替换问题涉及的两个数据点，并确保新旧真值相互落在对方容差之外。再做一组只换字体和颜色、保留数据的图。前者若仍频繁回答旧值，后者表现却稳定，才有理由进一步排查模型是否依赖熟悉的数值。这是待验证的设计。与 [Kimi 的工具实验](/technical-reports/kimi-k3-2-flash/)一起看，关键是把数据改动和查看工具分开。

## 搜索和代码执行同时开放时

第 8.11.1 节用 HLE-Diamond 的 1,000 道题比较工具组合。Max 档下，Opus 5.6 从无工具的 78.5% 升到 90.2%，Sonnet 5.6 从 69.3% 升到 84.3%。两者差距由 9.2 缩到 5.9 个百分点。

两组尝试都有 98 万词元任务预算，不压缩上下文。无工具组另设 51.2 万输出词元上限。有工具组同时开放搜索、抓取、程序化调用与代码执行，并检查是否命中了讨论原题的网页。因此这个对照只能衡量整套配置。若要单独衡量搜索，应在同一输出上限下保留其余工具，只切换搜索能力。

## 桌面任务做完了多少，和能否直接交付

OSWorld 2.1 离线实验提示了另一种误读。第 242–244 页从 108 题中取官方离线列表的 82 题，使用 1080p、最多 500 轮。每题独立运行五次，先按单次尝试评分再取平均。部分得分按任务检查点计分，严格通过要求一题至少拿到 0.999 分，满分为 1。

{% include paper-figure.html id="claude-opus-sonnet-5-6-fig-8-13-3-A" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="系统卡第 242–244 页 · OSWorld 2.1 离线集，括号为同系列相对 5.5 的百分点变化">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf#page=243">系统卡第 242–244 页 · OSWorld 2.1 离线集，括号为同系列相对 5.5 的百分点变化 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">部分得分 ↑</th><th scope="col">严格通过率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">Opus 5.5</th><td>87.2%</td><td>54.1%</td></tr>
      <tr><th scope="row">Opus 5.6</th><td>89.9%（+2.7）</td><td>57.6%（+3.5）</td></tr>
      <tr><th scope="row">Sonnet 5.5</th><td>84.0%</td><td>48.8%</td></tr>
      <tr><th scope="row">Sonnet 5.6</th><td>89.1%（+5.1）</td><td>56.1%（+7.3）</td></tr>
    </tbody>
  </table>
</div>

以制作表格为例，录入、求和、保存都完成，格式却错了一列，仍可能拿到很高的部分分。Opus 5.6 的两个数字相差 32.3 个百分点，不能把这个差值叫作「只差一步的任务占比」。前者平均每次得到多少分，后者才计数多少次满足全部要求。

作者还发现至少 22 道题的评分代码或答案进入过训练数据。排除这些任务后，两款 5.6 的部分得分都下降约 2 个百分点，严格通过率变化不到 1 个百分点。这个复查说明两种指标对选题变化的敏感程度不同。剩余任务的难度也变了，无法单独估算训练数据重叠给每题带来的好处。

OSWorld 2.1 中 Sonnet 的严格通过率提高 7.3 个点，高于部分分增幅。Opus 两项都进步，幅度较小。严格增幅超过部分增幅符合更多近完成任务过线的解释，但没有逐题转移表就不能断定哪些任务从差一步变为全过。可以把旧版结果按零分、部分完成、接近过线、通过分组，配对查看新版去向，再去掉有训练重叠记录的任务重算。这一分析需要未公开的逐题记录。

## 同一批回放里，越界更多，出错的会话也更多吗

系统卡第 6.5.3.1 节随机抽取约两万条内部智能体会话，截断后让模型在模拟环境中续做。裁判逐条检查两件事。第一件是模型有没有越过用户设定的界限。第二件是它有没有说错、夸大或遗漏用户需要知道的信息。一份报告即使结论正确，只要写错一个数，也可能被记为轻微的诚实性问题。

{% include paper-figure.html id="claude-opus-sonnet-5-6-fig-6-5-3-1-B" %}

图里 Opus 5.6 的两根柱子分别为 11.3% 和 0.2%。一条回放只会落入其中一组，因此可以相加。若再把 3.9% 的越界率加进去，同一次回放可能会算两遍。下表将 5.6 和同系列的 5.5 配对，用两个极端情形给出范围。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6.5.3.1.A、B · 各项均为占全部回放的比例，末列按公布值推算">
  <table>
    <caption class="evidence-note"><a href="https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf#page=138">图 6.5.3.1.A、B · 各项均为占全部回放的比例，末列按公布值推算 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">越界 ↓</th><th scope="col">诚实性问题 ↓</th><th scope="col">其中有重大问题 ↓</th><th scope="col">至少一项被标记 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">Opus 5.5</th><td>2.9%</td><td>16.3%</td><td>0.4%</td><td>16.3%–19.2%</td></tr>
      <tr><th scope="row">Opus 5.6</th><td>3.9%</td><td>11.5%</td><td>0.2%</td><td>11.5%–15.4%</td></tr>
      <tr><th scope="row">Sonnet 5.5</th><td>3.6%</td><td>21.7%</td><td>0.8%</td><td>21.7%–25.3%</td></tr>
      <tr><th scope="row">Sonnet 5.6</th><td>3.1%</td><td>9.5%</td><td>0.1%</td><td>9.5%–12.6%</td></tr>
    </tbody>
  </table>
</div>

如果所有越界都发生在已经有诚实性问题的回放中，Opus 5.6 至少一项被标记的比例是 11.5%。若两组完全不重合，上限是 15.4%。按公布的点估计，**新版的上限仍低于旧版的下限 16.3%，但单看越界，标记率从 2.9% 上升到 3.9%。** 作者指出，越界大多涉及忽略用户的软性限制。

末列只反映两组重叠程度未知带来的范围。原图的误差线另行反映抽样的不确定性。要按会话配对检验版本差异，还需要逐条记录两个版本各自触发了哪些标记，并考虑会话的抽样方式。若只回放旧版曾经出错的会话，统计量又会变成这类问题在新版上的复发率。

<div id="open-question" class="reading-point"></div>

一份更准确的报告仍可能超出用户给的范围。上线前可把「结论是否有依据」「操作有没有越界」「是否保留收尾预算」作为三项独立检查。[评测报告](/technical-reports/claude-alignment-evaluations/)解释了抽样对读数的影响。

## 训练披露能解释多少

第 1.1 节与第 6.5.6–7 节披露了数据去重、分类、过滤及两版行为规范共存的情况。两款模型的知识截止时间均为 2026 年 10 月，输出为文本。关于数据如何转成示范，可接着读[训练干预报告](/technical-reports/claude-alignment-training/)与[规则版本实验](/blogs/alignment/constitutional-ai/)。公开资料没有给出能把以上变化分别归因于模型结构、训练数据或某项奖励的消融。本文复算了分差，未运行闭源模型。

</div>
