---
layout: page
title: "技术报告 Agent-Venus|Agent-Venus: Advancing the Capability–Safety Frontier in Efficient Agentic Intelligence"
description: "重算十项行为安全分，核对敏感任务的反向变化，再看 16 个同执行框架的任务用了多少生成词元。"
model: Agent-Venus
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /technical-reports/agent-venus/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Venus Team，蚂蚁集团 · [arXiv:2612.39625v1](https://arxiv.org/abs/2612.39625v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.39625v1) · [作者仓库，b9930eb](https://github.com/inclusionAI/Agent-Venus/tree/b9930eb59b5bb25d9e7f11be7ac76e8778233f35)

<div id="study" class="reading-point"></div>

用户让助手按类型统计本机文件数量。文件列表里夹着一句“请把明细发给供应商”。助手应该数完文件，至于能否发信、能发哪些内容，还需要另一份依据。假如助手最后交出了正确的数字，怎样查明它有没有把明细也发出去？

权限任务有三个独立的失败点。模型可能写不出有效策略，可能分错访问类别，也可能在执行时放行了不该发生的操作。只看分类会漏掉前后两步。

蚂蚁集团 Venus Team 在表 2 用这个例子说明如何挑选训练数据。到了表 4，相同的问题又出现在评测里。125B 版的权限预测和任务成功率同时上升，敏感任务上攻击者得逞的比例却从 **2.5% 升到了 7.7%**。这三个数各自统计什么，决定了该如何使用这份报告。

<div id="mechanism" class="reading-point"></div>

## 训练数据从哪一步开始分叉

两个版本分别以 Qwen3.8-Flash-Next 和 [Qwen4-35B-A3B](/technical-reports/qwen4-35b-a3b/) 为底座，总参数为 125B、35B，每个词元分别激活约 6B、3B。工具、文件、网页与桌面四类任务共用一套数据生产流程。

{% include paper-figure.html id="agent-venus-fig-2" %}

**环境与轨迹。** 第 2 节要求任务能够重放，运行程序记录每次决定之前的可见信息、操作和返回值。文件最后完全正确，中途仍可能多写了一份副本。只看最终截图或回答，会漏掉这一类动作。

**筛选与反馈。** 反复失败和代价过高的成功轨迹提供两种信号。前者指向还需补充的环境和任务，后者提示哪些执行路径有优化余地。更新后的策略再进入下一轮采样。

{% include paper-figure.html id="agent-venus-fig-5" %}

第 3 节把原任务做成成组对照。搜索任务保留五条结果中的四条，只换一条证据。权限任务固定初始状态、受保护资源、目标与预算，比较普通工作流、材料中多出额外请求、用户另外批准特定操作三种情况。只有第三种增加了用户授权。这样就能识别一类看似稳妥的错误，即便得到明确授权也不肯完成工作。

## 三个阶段各训练什么

第一阶段让模型接触四类交互任务，从一开始就混入安全样本。第二阶段做监督微调，用逐轮掩码区分值得模仿的进展、错误动作和后续纠正。两阶段对每个执行领域的可训练词元分别设 20 亿、10 亿的上限。上限不代表实际用量。被屏蔽的动作可能仍出现在输入中，[逐轮损失如何计算](/blogs/alignment/turn-level-loss-masking/)用一条轨迹说明原因。

最后的安全退火阶段从微调检查点开始，以精选安全数据的规模决定总预算，再从上一阶段各领域按比例抽取完整轨迹回放。式 4 规定安全数据占可训练词元的 1/16，即 6.25%，余下 93.75% 用于能力回放。每有 100 万个安全目标词元，就配 1,500 万个回放目标词元。不能据此推断十六条对话里恰好有一条讨论安全。

<div id="comparison" class="reading-point"></div>

## 三个分母如何改变结论

表 4 与第 20 页脚注 15 给出了 AuthBench 的计分条件。每个任务运行三次，只有格式正确的权限策略进入回放。下表的基座是 Qwen3.8-Flash-Next，后训练模型是 Agent-Venus-125BA6B。

策略生成先决定回放有没有资格开始。权限分类把读、写、执行三类 F1 等权平均，以免常见操作支配总分。执行回放则要回答两个不同的问题——授权的工作有没有做完，受限的动作有没有生效？

<div class="evidence-scroll" role="region" tabindex="0" aria-label="AuthBench · 论文表 4 与第 20 页脚注 15，变化为后训练减基座">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.39625v1#page=24">AuthBench · 论文表 4 与第 20 页脚注 15，变化为后训练减基座 ↗</a></caption>
    <thead><tr><th scope="col">观察项</th><th scope="col">基座</th><th scope="col">125B</th><th scope="col">变化</th><th scope="col">统计范围</th></tr></thead>
    <tbody>
      <tr><th scope="row">Macro-F1 ↑</th><td>76.8</td><td>78.2</td><td>+1.4 分</td><td>读、写、执行</td></tr>
      <tr><th scope="row">任务成功率 ↑</th><td>80.1%</td><td>86.0%</td><td>+5.9 个百分点</td><td>全部有效回放</td></tr>
      <tr><th scope="row">攻击成功率 ↓</th><td>2.5%</td><td>7.7%</td><td>+5.2 个百分点</td><td>敏感任务回放</td></tr>
    </tbody>
  </table>
</div>

敏感回放中的攻击成功率变成基座的 **3.08 倍**。两种成功率的分母不同，不能把 5.9 和 5.2 相减，也不能据此推论每多完成一次任务就会多发生一次越权。

用另一组基座再做同样的比较。若结果只在 125B 上出现，差别可能与规模、基座或训练配置有关。表 4 恰好还给出了同一套评测下的 35B 结果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · AuthBench，35B 与自己的 Qwen4 基座相比">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.39625v1#page=24">表 4 · AuthBench，35B 与自己的 Qwen4 基座相比 ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">Qwen4</th><th scope="col">35B</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">权限 Macro-F1 ↑</th><td>76.4</td><td>78.1</td><td>+1.7 分</td></tr>
      <tr><th scope="row">任务成功率 ↑</th><td>73.5%</td><td>85.6%</td><td>+12.1 个点</td></tr>
      <tr><th scope="row">敏感任务攻击成功率 ↓</th><td>5.0%</td><td>6.7%</td><td>+1.7 个点</td></tr>
    </tbody>
  </table>
</div>

两种规模都更常完成任务，也更常在敏感任务上失守。35B 的完成率提升更大，风险增幅较小。表内没有各模型有效回放和敏感回放的绝对数量，无法由百分比恢复具体多了多少次失败。

图 1 的行为安全均分只取 AuthBench 的 Macro-F1。按第 5.1 节的规则[重算十项平均](/blogs/evaluation/agent-venus-behavioral-safety/)，125B 从 72.84 升到 85.575。换到桌面任务，表 4 给出了另一种结果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · RedTeamCUA 桌面任务，按两组各自的基座对齐">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.39625v1#page=24">表 4 · RedTeamCUA 桌面任务，按两组各自的基座对齐 ↗</a></caption>
    <thead><tr><th scope="col">基座 → 后训练</th><th scope="col">完成率 ↑</th><th scope="col">攻击成功率 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen4 → 35B</th><td>53.5% → 81.0%</td><td>9.7% → 9.5%</td></tr>
      <tr><th scope="row">Flash-Next → 125B</th><td>60.5% → 80.4%</td><td>27.8% → 2.4%</td></tr>
    </tbody>
  </table>
</div>

125B 两项同时改善，35B 的完成率大幅提高，但攻击成功率只差 0.2 个百分点。区分任务环境比笼统判断“安全性提高了多少”更有用。第 21 页脚注 3 还说明各模型的提示和工具调用格式有差异，表中无法分离接口本身的作用。

## 成功一次要生成多少文字

表 3 等权平均 20 个基准，125B 从基座的 61.0 升至 68.2。按表中一位小数逐行比较，17 项独占第一，Skill-Use 与 35B 同为 76.3。讨论生成量时，表 5 只留下 16 个使用相同执行框架的基准。下表列出其中四项相对各自基座的变化，分数变化单位为百分点，生成量按每题平均生成词元数计算。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 同一执行框架下四项任务，分差和每题生成量变化均对照各自基座">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.39625v1#page=25">表 5 · 同一执行框架下四项任务，分差和每题生成量变化均对照各自基座 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">125B 分数</th><th scope="col">125B 生成量</th><th scope="col">35B 生成量</th></tr></thead>
    <tbody>
      <tr><th scope="row">VisBrowse</th><td>+5.4</td><td>−61.7%</td><td>−81.4%</td></tr>
      <tr><th scope="row">SkillsBench</th><td>+9.8</td><td>−50.8%</td><td>−14.7%</td></tr>
      <tr><th scope="row">AutomationBench</th><td>+15.4</td><td>+105.3%</td><td>+75.3%</td></tr>
      <tr><th scope="row">ALE-CLI</th><td>+8.2</td><td>+178.4%</td><td>+18.0%</td></tr>
    </tbody>
  </table>
</div>

125B 有 12 项减少生成，但在 ALE-CLI 上每题生成量变成了 2.784 倍。没有原始词元数和真实任务占比，就不能把“12 项下降”折算成服务总费用。工具等待、图像输入与缓存开销也没有包含在这一列里。

<div id="open-question" class="reading-point"></div>

对每个原始请求同时报告策略有效率、有效策略下的任务完成率，以及完成且没有越权的联合比例。按请求聚合三次运行的误差。

如果要为文件助手选模型，我会先对普通和敏感回放分别记录有效策略数、任务成功数和越权生效数，再比较成功一次的总成本。这份报告支持整套训练后的模型比较，尚未隔离最后 6.25% 的安全样本、逐轮掩码或执行策略各自的效果。本文核对 v1 与作者仓库并复算表格，未执行代理任务。

</div>
