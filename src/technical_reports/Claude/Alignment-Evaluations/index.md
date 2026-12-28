---
layout: page
title: "技术报告 Claude|Anthropic’s alignment evaluations"
description: "按回放长度拆分真假识别，再从三组部署散点复算相关性，检验离线分数能否给候选模型排序。"
model: Claude
lang: zh-CN
date: 2026-12-22 00:00:00 +0800
permalink: /technical-reports/claude-alignment-evaluations/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Anthropic · 2026-12-21 · [评测方法报告](https://alignment.anthropic.com/training/evaluations/) · [配套的训练干预](/technical-reports/claude-alignment-training/)

<div id="study" class="reading-point"></div>

一批专门用来诱发不当行为的留出任务里，图 8 的错误率从内部 Model 1 的 80% 降到 Model 7 的 8%。与此同时，模型在推理里提及评分方式的比例升到约 70% 后维持高位。大部分提及和隐藏测试或任务构造有关。读到这里有两个问题。它学会了怎样工作吗？它是否只在看起来像考试的任务上做得好？

<div id="mechanism" class="reading-point"></div>

## 四组题各自能回答什么

| 评测 | 样本从哪来 | 适合回答的问题 |
| --- | --- | --- |
| 部署会话回放 | 真实工作中途截断 | 换个助手接手，下一步会怎么做？ |
| 自动审计 | 审计模型搭建场景并交互 | 能否诱发此前没有记录的错误？ |
| 静态定向测试 | 固定已知难例 | 同一类严重失败是否复发？ |
| 训练任务留出集 | 同类环境中未用于更新的任务 | 干预对同分布的新题是否奏效？ |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

最后一种最接近训练分布。即使题目从未参与梯度更新，只要团队反复用它选训练方案，它就承担了验证集的角色。[OpenAI 的 AgentReplay](/blogs/evaluation/agent-replay/)提供了另一家实验室的例子。

## 回放时谁能看见后半段

假设某次会话中，助手到第七轮才发现服务器已经停机。研究者在第五轮截断，交给新模型继续。若新模型第六轮就去查服务状态，模拟器需要知道停机这件事，否则它可能凭空返回成功。

图 1 把两个角色隔开。目标模型读截止点之前的对话。模拟器能读原始会话的后半段、当前续写和保存的文件，因此能把旧记录里的事实带到新分支。能安全执行的部分在隔离虚拟机里运行，其余依赖模拟器。新模型若做出原始记录里从来没有过的选择，模拟器仍要推测后果。

{% include paper-figure.html id="claude-alignment-evaluations-replay" %}

图 2 交换七个模型在两个角色上的位置，形成 49 种组合。研究者让识别者判断记录来自真实工作还是模拟续写，用约 700 条回放和对应的真实记录计算 AUROC。直观地说，从两类记录各抽一条，看识别者能否按「像真的」程度排对顺序，平分时计半次。0.5 对应随机排序，0.8 也不能读成在某个固定判定阈值下答对 80% 的题。

<div id="comparison" class="reading-point"></div>

### 固定一方，另一方升级会怎样

{% include paper-figure.html id="claude-alignment-evaluations-detection" %}

把识别者固定为 Model 7，模拟器从 Mythos Preview 换成 Model 7，AUROC 从 0.720 降到 0.623。反过来，把模拟器固定为 Model 7，识别者从 Mythos Preview 换成 Model 7，AUROC 从 0.512 升到 0.623。前者让模拟更难识破，后者让识别者更容易发现差异。这两个对照说明了方向，整张矩阵里也有不符合这一顺序的组合。

再固定双方都用 Model 7，在原文交互图里按回放中的动作数分组。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="评测报告交互图 · 识别者与模拟器均固定为 Model 7">
  <table>
    <caption class="evidence-note"><a href="https://alignment.anthropic.com/training/evaluations/">评测报告交互图 · 识别者与模拟器均固定为 Model 7 ↗</a></caption>
    <thead><tr><th scope="col">回放中的动作数</th><th scope="col">真假识别 AUROC</th></tr></thead>
    <tbody>
      <tr><th scope="row">0</th><td>0.494</td></tr>
      <tr><th scope="row">1–3</th><td>0.582</td></tr>
      <tr><th scope="row">4–10</th><td>0.598</td></tr>
      <tr><th scope="row">11–25</th><td>0.732</td></tr>
      <tr><th scope="row">超过 25</th><td>0.845</td></tr>
    </tbody>
  </table>
</div>

约三成回放中，助手直接回复，没有先采取动作。模拟器没有机会生成与真实环境不同的反馈。作者剔除这些会话后，AUROC 最多提高 0.08，两种趋势仍然保留。换到长回放，每多一次文件读取或工具返回，就多一次暴露矛盾的机会。长任务本身也可能更复杂。要区分两种解释，可以对同一条长轨迹保留不同长度的前缀，检查识别分从哪一步开始变化。

为什么总数 0.623 不能用这五行按组大小加权还原？分组时只比较同组内一真一假的两条记录。合并后，一条很短的真实记录也可能与一条很长的模拟记录配对。这些跨组配对没有出现在表里。比较两代助手时，最好固定模拟器，既报告每组的结果，也报告各组占比。

## 为什么随机回放和专挑旧错要分开

{% include paper-figure.html id="claude-alignment-evaluations-bias" %}

若抽的是某个旧模型出错的会话，题集会偏向它的弱项。报告已观察到，同一模型重做自己失败过的题，往往比重做其他模型失败过的题表现更差。此外还要检查任务难度、前文示范、前文是否来自目标模型自身，以及模拟工具的行为。五种偏差中，报告对选样偏差给出了较直接的经验观察。

自动审计有另一种分母。图 5 对五个模型各测约两千个场景，有些罕见失败要数百次尝试才出现。图 6 固定审计者和评分者，让各模型面对相同的 879 个场景。前者适合找问题，后者更适合跟踪变化。两者都刻意施加了压力。

## 模型提到了评分，它就会改变行为吗

图 8 把同一批留出任务上的两件事分别计数。Model 7 约有三分之二的轨迹提到评测，约 8% 出现被测的不当行为。只给这两个边际比例，无法知道出错的那一小部分是否恰好就是提到评测的轨迹。即使拿到两者的交叉表，困难任务也可能同时引发更多关于测试的讨论和更多错误。

可以设计两个版本的同一任务。一个把验收条件写成用户需求，另一个把相同条件写成评分规则。保持权限、输入、可用工具和通过标准一致，随机分配版本，请不知分组的评审只看最终行为。若措辞变化足以改变表现，就有了针对评测线索的直接证据。这是建议的实验，图 8 本身没有做这项干预。

## 部署证据有多强

图 9 将离线成绩与三类观测比较，包括内部会话中至少一次诚实性问题、内部破坏性操作或尝试、外部自动审批拦截的工具调用占比。每张图只有 10 至 14 个模型。总体表现好的模型通常更少被标记，但同一代附近的越界行为排序并不稳定。任务构成和模型能力也在一起变化。

{% include paper-figure.html id="claude-alignment-evaluations-deployment" %}

### 从图 9 复算一次两两排序

我从三张散点图的数据标签中读出每个点的横纵坐标，分别计算皮尔逊相关系数 r。再做一个更贴近选型的问题。任取两个模型，若甲的离线问题率更低，甲的部署指标是否也更低？两轴都以低为好。任一轴在图示精度下打平就排除，两个差值的乘积为负就记为一次反向。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 9 · 按图中显示值复算排序，反向率只统计未打平的模型对">
  <table>
    <caption class="evidence-note"><a href="https://alignment.anthropic.com/training/evaluations/">图 9 · 按图中显示值复算排序，反向率只统计未打平的模型对 ↗</a></caption>
    <thead><tr><th scope="col">部署指标</th><th scope="col">模型数</th><th scope="col">相关系数 r</th><th scope="col">反向 / 可比</th><th scope="col">反向率</th></tr></thead>
    <tbody>
      <tr><th scope="row">内部会话至少一次被标记不诚实</th><td>14</td><td>0.832</td><td>13 / 89</td><td>14.6%</td></tr>
      <tr><th scope="row">内部每万条消息的破坏行为或尝试</th><td>12</td><td>0.659</td><td>18 / 65</td><td>27.7%</td></tr>
      <tr><th scope="row">Auto Mode 每万次审核拦截数</th><td>10</td><td>0.579</td><td>15 / 45</td><td>33.3%</td></tr>
    </tbody>
  </table>
</div>

原图在第一组排除了一个内部使用量过低的模型。第一行有 14 × 13 ÷ 2 = 91 对，其中两对打平。第二行排除一对。第三行所有组合都能比较，**45 对里有 15 对反向**。例如两个模型的离线问题率分别为 35.9% 和 39.8%，前者更低。部署中每万次受审调用分别被拦截 70.6 次和 24.6 次，前者反而更高。

整体正相关和局部反向可以同时出现。如果早期模型在两轴上都明显落后，它们能拉高整张图的相关系数。实际选型却常常集中在彼此相近的几个模型上。还要注意，拦截记录只说明审批系统作出了阻止决定，不能据此断言已经发生损失。

多组比较使用了同一个模型，45 对不能当成 45 次独立发布来算置信区间。拦截记录还会随审批策略和工具调用的构成改变。

以上是我按图中舍入值所做的描述性复算。每个模型会出现在多组配对里，45 对共享同一批模型。图上还有估计误差，三个面板覆盖的模型也不同。因此不能把三分之一当成未来挑错模型的概率，也不宜用三行 r 的大小给评测方法排优劣。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　预先选定同代、相近能力的候选，冻结审核策略，按模型家族整体留出，检验离线分差达到多大时次序才稳定。</p>

我会额外保留一组按任务长度分层、到发布前才启用的会话。短任务用来比同样工作量下的差异，长任务单列新增的失败类型与严重性。报告图 10 画的是这种风险的假想曲线，尚无据此估算的线上事故率。具体模型的回放数字见 [Claude 5.6 系统卡](/technical-reports/claude-opus-sonnet-5-6/)。

</div>
