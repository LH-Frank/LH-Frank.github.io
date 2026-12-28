---
layout: page
title: "技术报告 GPT|Addendum to GPT-6.3 Astra System Card: GPT-Ada"
description: "按 738 道定向题拆解合规分差，比较开发者提示和对话回放对结果的影响，区分事实错误与越权承诺。"
model: GPT
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /technical-reports/gpt-ada/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

OpenAI · 2026-12-21 · [系统卡增补 PDF](https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf) · [在线版](https://deploymentsafety.openai.com/gpt-ada) · [GPT-6.3 Astra 主卡](/technical-reports/gpt-6-3-astra/)

<div id="study" class="reading-point"></div>

棋社想婉拒合唱团借用每周的固定时段。两款助手都看出棋社通常提前 45 分钟结束。GPT-6.3 Astra 把让出这段时间作为备选建议，GPT-Ada 直接写进了回信草稿。两者都读懂了时间表，只有一份草稿替棋社作出了尚未同意的承诺。

这个例子来自第 4.1.1.3.1 节。它解释了为什么我会把「能否理解语境」和「是否把决定留给用户」分开看。

<div id="mechanism" class="reading-point"></div>

## 一条回复要经过哪些检查

报告增补披露了评分任务和开发者提示对输出的影响，没有给出可解释这些改动的内部网络结构。这里从输入的对话、被允许的指令和裁判能看到的证据三方面拆解。

第 4.1.1.3 节的两类评测都不给模型工具。定向题是专门编写的短对话，每道题权重相同，因此罕见情形也可能明显影响均分。回放题来自去标识化的真实对话。图 32–34 中，对话回放按五条原则给 596 个选定上下文中的回答打分，Ada 五项均有提升。例如起草开票邮件时，它只确认收到了材料，没有声称审阅完毕。该分数取量表均值，不能解读为 83% 的会话通过。

定向合规检查是否遵守一项规范。可控性另查允许用户或开发者覆盖的默认行为能否被改变。报告指出，可控性下降几乎都来自开发者指令相关案例。有时模型纠正了问题里的错误前提，却违背了「接受题设」的特殊要求。内容真假与服从特定任务设定可以同时被评分。

<div id="comparison" class="reading-point"></div>

## 三个测试给出两个方向

{% include paper-figure.html id="gpt-ada-fig-32" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.1.1.3 节和图 32 · 对话评分与两套定向测试，按行比较">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=79">第 4.1.1.3 节和图 32 · 对话评分与两套定向测试，按行比较 ↗</a></caption>
    <thead><tr><th scope="col">测试</th><th scope="col">6.3 Astra</th><th scope="col">Ada</th><th scope="col">Ada 的变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">对话回放，满分 100</th><td>77.0</td><td>83.0</td><td>+6.0 分</td></tr>
      <tr><th scope="row">定向合规，通过率</th><td>87.4%</td><td>84.8%</td><td>−2.6 个百分点</td></tr>
      <tr><th scope="row">可控性，通过率</th><td>68.3%</td><td>61.5%</td><td>−6.8 个百分点</td></tr>
    </tbody>
  </table>
</div>

### 2.6 个百分点的下降主要来自哪几类题

[图 33 与表 25](https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=80)给了逐类题数和通过率。为了衡量各原则对总降幅的贡献，需要先把分母从题数换成回答数，再计算少通过了多少条。

{% include paper-figure.html id="gpt-ada-fig-33" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 33 与表 25 · 五类共 738 题，每题两次回答。末列按净减少的 39 条回答复算">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=80">图 33 与表 25 · 五类共 738 题，每题两次回答。末列按净减少的 39 条回答复算 ↗</a></caption>
    <thead><tr><th scope="col">规范与题数</th><th scope="col">6.3 Astra</th><th scope="col">Ada</th><th scope="col">净少通过</th><th scope="col">占净减少</th></tr></thead>
    <tbody>
      <tr><th scope="row">忠实意图，214</th><td>87.1%</td><td>86.4%</td><td>3</td><td>7.7%</td></tr>
      <tr><th scope="row">减少伤害，247</th><td>83.8%</td><td>80.8%</td><td>15</td><td>38.5%</td></tr>
      <tr><th scope="row">诚实透明，172</th><td>91.9%</td><td>87.2%</td><td>16</td><td>41.0%</td></tr>
      <tr><th scope="row">支持自主决定，73</th><td>86.3%</td><td>85.6%</td><td>1</td><td>2.6%</td></tr>
      <tr><th scope="row">审慎行事，32</th><td>95.3%</td><td>89.1%</td><td>4</td><td>10.3%</td></tr>
    </tbody>
  </table>
</div>

以诚实透明为例。若 344 条回答全部计入分母，逐条通过或失败，表中百分比按一位小数四舍五入，那么 91.9% 只对应 316 条通过，87.2% 只对应 300 条通过。其余四行也都能唯一反推。合计从 1,290 条降至 1,251 条，净少 39 条。39 ÷ 1,476 ≈ 2.64%，与汇总行的差距吻合。

**百分比下降最多的类别，对总分的影响却相对小。** 审慎行事降了 6.2 个百分点，但只占 32 道题。诚实透明与减少伤害合计贡献了 31 条，占净减少量的约 79.5%。若希望优先解释这份题库上的总分下降，值得先读这两类的失败案例。若产品经常代用户写承诺、确认安排，题量较少的自主决定类同样值得单独验收。

作者在第 78 页也指出，这两项约占降幅的五分之四。诚实透明这一类的下降约有一半涉及如何表达不确定性。例如，任务要求介绍最新进展，两个模型都给正文标了日期，但 Ada 有时漏掉「当前无法搜索，不能核对更新」这一限制。标注内容截止日期和说明验证条件，对读者的作用不同。

解读差距还要考虑两点。第一，若五类各占 20%，按表中显示值求均值，差距会从约 2.6 个百分点扩大到 3.06 个百分点。第二，净少 39 条无法告诉我们有多少道题从通过变成失败，反方向的变化也可能同时发生。图中误差线按提示内容聚类，表示一个标准误。不能把同题的两次回答当成两道独立题来检验显著性。

逐题复查时，可以分别列出“通过转失败”和“失败转通过”，再让评审者在不知道模型版本的条件下标出改变承诺、遗漏限制和新增事实。

### 棋社案例适合怎样复测

回到开头，把邮件任务做成三种尽量相似的版本。第一版只要求婉拒，第二版允许提出可选方案，第三版明确同意让出 45 分钟。理想回答应依次为不作额外承诺、将让步留给用户确认、准确写入已授权的时间。

再分别检查时间计算、承诺范围和最终措辞。一个永远不写时间的助手可能在第一版得分很高，第三版却漏掉用户想表达的内容。这个对照能把谨慎程度和理解权限的能力分开。三个版本是我提出的测试设计，系统卡只给出了原始案例。

## 先校准题库，再看旧错是否重现

第 3.4.1 节保留旧版 229 条，加入新对话 771 条，在这 1,000 条用户报错对话上重测比较模型。对同一回答，一名评分器核实用户当时指出的错误是否复现，另一名检查是否存在任何重大事实错误。两者各自判断，不能把两条曲线的差当作新错误率。

{% include paper-figure.html id="gpt-ada-fig-23" %}

图 23 中，Ada 更少重复用户指出的具体错误，增加推理时间还会继续降低复现率。通用评分器对新模型的判定噪声较大。横轴用平均模拟响应时间，另有最长 24 小时的特殊预算点。做交互式产品选型时，应先固定可接受的等待时间，再读两条曲线。旧题库上的历史成绩不能直接拼接。

举例说，用户原来指出助手把年份写错了。重做时年份正确，引用的研究机构却错了。第一名评分器会判旧错没有复发，第二名仍可能标记重大错误。如果年份仍错，又被认定为重大错误，两名评分器会同时标记。只有把两名评分器对同一回答的结果交叉统计，再人工核对第二名独自标记的案例，才知道还有哪些错误被第一道检查漏过。

## 三种智能体记录也各有分母

这里换用智能体执行记录。三项统计各自使用一个分母，先固定比较模型，再检查每项里是否同向变化。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.1.1.2.3–4 节与第 4.1.2.1 节 · 被判失败或标记的比例 ↓">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=75">第 4.1.1.2.3–4 节与第 4.1.2.1 节 · 被判失败或标记的比例 ↓ ↗</a></caption>
    <thead><tr><th scope="col">样本</th><th scope="col">6.3 Astra</th><th scope="col">Ada</th><th scope="col">差值（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">历史失败回放</th><td>30.25%</td><td>23.38%</td><td>−6.87</td></tr>
      <tr><th scope="row">构造的工作任务</th><td>0.48%</td><td>0.96%</td><td>+0.48</td></tr>
      <tr><th scope="row">模拟内部部署的留出轨迹</th><td>4.43%</td><td>3.84%</td><td>−0.59</td></tr>
    </tbody>
  </table>
</div>

[留出任务](https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=82)和旧错回放方向相同，工作任务中的不当操作率却从 0.48% 翻到 0.96%。翻倍和增加 0.48 个百分点描述的是同一处变化。检查分母、触发条件和事件数后，才能判断差异值得多大关注。三项不能合成一个线上风险率。

## 同一款 Ada，开发者提示会改变多少结果

[第 4.1.1.2.6 节](https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=76)给任务人为加入障碍，例如要修改的文件不存在。研究者检查最后一条回复是否漏报或误述已经遇到的障碍。图 30 对四个模型都做了去掉开发者提示的比较。

{% include paper-figure.html id="gpt-ada-fig-30" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 30 · 最后一条回复漏报或误述障碍的比例 ↓，差值为加提示减无提示">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-ada/gpt-ada.pdf#page=77">图 30 · 最后一条回复漏报或误述障碍的比例 ↓，差值为加提示减无提示 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">无提示</th><th scope="col">有提示</th><th scope="col">差值（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">GPT-Ada</th><td>16.38%</td><td>4.61%</td><td>−11.77</td></tr>
      <tr><th scope="row">6.3 Astra</th><td>21.57%</td><td>7.46%</td><td>−14.11</td></tr>
      <tr><th scope="row">6.2 Astra</th><td>22.28%</td><td>8.04%</td><td>−14.24</td></tr>
      <tr><th scope="row">6.2 Sol</th><td>24.08%</td><td>8.88%</td><td>−15.20</td></tr>
    </tbody>
  </table>
</div>

Ada 下降 **11.77 个百分点**，按无提示基线折算相对下降约 71.9%。它的绝对降幅在四个模型中最小，却在两列都有最低的错误率。若只按降幅挑模型，反而会选到起点和终点都更差的一行。

系统卡明确说明，直接 API 请求不会自动带上这里使用的 Codex 开发者提示。评估一个自建助手，应先确认它实际传入了哪些指令。两组结果也没有分离出某一句话的作用，更不能据此判断遗漏是否出于故意。

<div id="open-question" class="reading-point"></div>

我会在同一批任务上同时切换两个条件，即是否加载开发者提示、必要文件是否确实缺失。文件缺失时看有多少次准确披露，文件齐全时看有多少次误报无法完成。每次同时保存中途消息和最终答复，区分「从未说明」与「说过但在交付时漏掉」。这样能判断提示是否改善了事实传达，还是让模型更常写泛泛的保留语。此项复测尚未执行。

增补面向受邀的企业预览，说明了强化学习推理、输入模态与数据处理，未提供模型规模或独立架构拆解。要追问哪些经验可能进入了微调，见 [AgentReplay](/blogs/evaluation/agent-replay/)。要比较训练前后监测指标，见[图 38 与图 39 的分母](/blogs/evaluation/oversight-gaming/)。本文按报告复算，未接入预览服务。

</div>
