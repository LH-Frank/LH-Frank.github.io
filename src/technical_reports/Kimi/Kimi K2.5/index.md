---
layout: page
title: "技术报告 Kimi|Kimi K2.5: Visual Agentic Intelligence"
description: "追踪 12 月修订版的视觉训练曲线，区分 OCRBench 起点、终点和最终模型，并重算并行搜索的收益。"
model: Kimi
lang: zh-CN
date: 2026-12-21 00:00:00 +0800
permalink: /technical-reports/kimi-k2-5/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Kimi Team · [2026 年 8 月 7 日 v2](https://arxiv.org/pdf/2602.02276v2) · [12 月 30 日修订记录](https://arxiv.org/abs/2602.02276v3) · [v3 报告](https://arxiv.org/pdf/2602.02276v3) · 2027 年 1 月 2 日更新

<div id="study" class="reading-point"></div>

**本次修订影响哪项判断？** 图 2 的 OCRBench 曲线换了起点和绘图密度，MathVision 也改动了末两点。图下面的表 2 和最终结果表 4 保留原分数。下文对照两个版本，具体坐标和代码见[训练曲线核查](/blogs/evaluation/kimi-k25-curves/)。

Kimi K2.5 在 BrowseComp 上的成绩，单智能体为 60.6，换成 Agent Swarm 后为 78.4。表 4 还有一行很重要。**给单智能体加上上下文管理，成绩就到了 74.9。** 拿哪一行当起点，决定了读者看到的差距是 17.8 分还是 3.5 分。

报告还讨论了两个类似的问题。把图像更早放进训练，究竟多看了多少图？视觉强化学习之后文本分数上升，应该和哪个检查点比？这三个问题分别需要固定数据量、训练阶段和推理条件。

<div id="mechanism" class="reading-point"></div>

## 谁在处理图像，谁在等图像

{% include paper-figure.html id="kimi-k2-5-table-3" %}

[Kimi-VL](/technical-reports/kimi-vl/)的视觉塔预训练同时做匹配和描述。K2.5 第 4.3 节改用描述生成的交叉熵，先借 Moonlight-16B-A3B 训练视觉塔，再短暂地只更新投影层，接上更大的 K2。表 3 把视觉阶段列为 1T，联合预训练列为 15T，长上下文阶段另列 500B 和 200B。第 4.3 节开头把总体规模概述成约 15T，分项并不精确相加到这个数。下文按阶段读。

联合阶段用 4K 序列，后面扩到 32K、256K。视频会把长上下文和训练负载两个问题放在一起。一方面，[MoonViT-3D](/blogs/vision-language/moonvit-3d/)把最多四帧放进同一组，在送往语言模型前压缩时间维。另一方面，同一批里各视频长度不同，[视觉编码器的分阶段训练](/blogs/pre-training/decoupled-encoder-process/)把视觉前向移出语言模型流水线，并为反向传播重算一次。

<div id="comparison" class="reading-point"></div>

## 把同一批视觉词元摊到更长的训练里

K2.5 从一个接近训练结束的 K2 语言模型检查点继续训练。第 2.1 节把实验中的总词元数折成 100 份，各组最终都看 10 份视觉、90 份文本。下表按表 1 换算混训进度，最后三列的分数依次列出视觉推理与 OCR、视觉知识与文本知识、文本推理与代码。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 固定图文总量，斜线内为两项独立分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=3">表 1 · 固定图文总量，斜线内为两项独立分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">先训文本</th><th scope="col">混训份数</th><th scope="col">视觉浓度</th><th scope="col">视觉推理 / OCR</th><th scope="col">视觉 / 文本知识</th><th scope="col">文本推理 / 代码</th></tr></thead>
    <tbody>
      <tr><th scope="row">0</th><td>100</td><td>10%</td><td>43.8 / 65.7</td><td>25.8 / 45.5</td><td>58.5 / 24.8</td></tr>
      <tr><th scope="row">50</th><td>50</td><td>20%</td><td>40.7 / 64.1</td><td>25.0 / 43.9</td><td>58.6 / 24.0</td></tr>
      <tr><th scope="row">80</th><td>20</td><td>50%</td><td>39.0 / 61.5</td><td>24.2 / 43.1</td><td>57.8 / 24.0</td></tr>
    </tbody>
  </table>
</div>

第三组只在最后 20 份里看图，20 × 50% 仍是 10 份。从最晚改到最早，视觉推理和 OCR 各多 4.8、4.2 分。文本推理的最高值却出现在中间组。附录图 9 里，中途突然加入视觉数据时，文本表现先回落再恢复。若只在刚切换数据时验收，就会高估长期损失。

图文混训开始得越晚，两种知识分项都越低。代码在中、晚两组同为 24.0。

引入时间和混训浓度在这个设计里一起变化。它支持在固定图文总量下选择较早、较分散的方案，无法单独确定最佳比例。表 1 的 10% 是消融设置，也不能据此写出生产训练的数据清单。

可以把实验再拆一步。固定第一次见图的时刻，比较均匀混入与周期性集中混入。保持各阶段总词元一致，记录每个周期后的遗忘幅度。

## 纯文本微调以后，为什么还要做视觉强化学习

[Zero-Vision SFT](/blogs/multimodal/zero-vision-sft/)用文本示范教模型调用程序。模型已经在预训练见过图文，也学过截图与代码的对应关系。能写裁剪程序仍然可能忽略图片。作者用必须依赖图像的定位、计数、图表、文档和理科题继续训练，再把筛选过的成功轨迹用于后续训练。

{% include paper-figure.html id="kimi-k2-5-v3-fig-2" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 2 · 视觉强化学习曲线的首末点估读，单位为 %，括号内为绘图点数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=4">图 2 · 视觉强化学习曲线的首末点估读，单位为 %，括号内为绘图点数 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">8 月 v2</th><th scope="col">12 月 v3</th><th scope="col">v3 表 4 最终分</th></tr></thead>
    <tbody>
      <tr><th scope="row">OCRBench</th><td>79.4 → 91.0（81）</td><td>83.8 → 91.0（28）</td><td>92.3</td></tr>
      <tr><th scope="row">MathVision</th><td>69.8 → 78.3（81）</td><td>69.8 → 77.7（81）</td><td>84.2</td></tr>
      <tr><th scope="row">MMMU-Pro</th><td>71.3 → 76.0（81）</td><td>71.3 → 76.0（81）</td><td>78.5</td></tr>
      <tr><th scope="row">CharXiv 推理</th><td>63.3 → 76.5（81）</td><td>63.3 → 76.5（81）</td><td>77.5</td></tr>
    </tbody>
  </table>
</div>

从[旧图 2](https://arxiv.org/pdf/2602.02276v2#page=4)读 OCRBench，首末点相差约 11.6 个百分点。修订后这段差值缩为 7.2 个百分点，原因在起点。横轴只有 RL FLOPs 的名称，无法确认两版从同一算力位置起画。两版[表 4](https://arxiv.org/pdf/2602.02276v3#page=12)给出的最终 OCRBench 都是 92.3。把它减去训练曲线的首点，会混入之后的训练和评测差异。

第 2.3 节表 2 的前后对照和表 4 的最终系统给出了不同阶段的结果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2、4 · 视觉强化学习前后与最终模型的纯文本成绩">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=4">表 2、4 · 视觉强化学习前后与最终模型的纯文本成绩 ↗</a></caption>
    <thead><tr><th scope="col">纯文本评测</th><th scope="col">视觉 RL 前</th><th scope="col">视觉 RL 后</th><th scope="col">最终系统</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMLU-Pro</th><td>84.7</td><td>86.4</td><td>87.1</td></tr>
      <tr><th scope="row">GPQA-Diamond</th><td>84.3</td><td>86.4</td><td>87.6</td></tr>
      <tr><th scope="row">LongBench v2</th><td>56.7</td><td>58.9</td><td>61.0</td></tr>
    </tbody>
  </table>
</div>

在这三个评测上，视觉 RL 前后分别多了 1.7、2.1、2.2 分。用最终系统的 61.0 减去起点的 56.7，会把后续联合训练也算进去。即便只看前后两列，作者也没有列出等算力继续做纯文本 RL 的平行组，尚难断定是哪一类视觉任务带来了迁移。

## 三种时间成本不能混在一起

### 一次回答要写多长

表 5 把解题成绩与同期平均输出长度放在一起。下面用 K2 Thinking 作同系列对照。AIME 是竞赛数学题，LiveCodeBench 检查生成程序能否通过测试，GPQA Diamond 是科学问答。不同列的成绩衡量任务完成质量，括号里的千词元表示生成量。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 每格为得分 ↑ 和平均输出词元数，K 表示千">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=13">表 5 · 每格为得分 ↑ 和平均输出词元数，K 表示千 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">K2 Thinking</th><th scope="col">K2.5</th></tr></thead>
    <tbody>
      <tr><th scope="row">AIME 2025</th><td>94.5（30K）</td><td>96.1（25K）</td></tr>
      <tr><th scope="row">LiveCodeBench</th><td>82.6（25K）</td><td>85.0（18K）</td></tr>
      <tr><th scope="row">GPQA Diamond</th><td>84.5（13K）</td><td>87.6（14K）</td></tr>
    </tbody>
  </table>
</div>

LiveCodeBench 的输出缩短约 28%，成绩还高了 2.4 分。GPQA Diamond 也提分了，输出却更长。两个检查点的训练过程不同。若关心预算训练本身，应看图 5 在 K2 Thinking 上做的 [Toggle 实验](/blogs/alignment/toggle/)。

{% include paper-figure.html id="kimi-k2-5-fig-5" %}

### 同样的时间能搜到多少

{% include paper-figure.html id="kimi-k2-5-fig-3" %}

BrowseComp 看最终能否答对难搜的问题，WideSearch 用条目级 F1 衡量应收录的条目找回了多少、提交的条目有多少正确。后者适合检验并行搜索能否减少漏项。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 和表 6 · 同一 K2.5 的单智能体和群体设置，横线表示这里没有可比值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2602.02276v3#page=14">表 4 和表 6 · 同一 K2.5 的单智能体和群体设置，横线表示这里没有可比值 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">单智能体</th><th scope="col">单智能体加上下文管理</th><th scope="col">Agent Swarm</th></tr></thead>
    <tbody>
      <tr><th scope="row">BrowseComp</th><td>60.6</td><td>74.9</td><td>78.4</td></tr>
      <tr><th scope="row">WideSearch</th><td>72.7</td><td>—</td><td>79.0</td></tr>
    </tbody>
  </table>
</div>

在 BrowseComp 上，换成带上下文管理的基线后，群体的领先幅度从 17.8 收窄到 3.5 分。单智能体多出的 14.3 分说明管理历史很重要，但没有给两种组织方式做完整的开关对照。WideSearch 的条目级 F1 多 6.3 分。引言把单智能体写成 72.8，这里按表 4、表 6 和第 5.2 节均给出的 72.7 计算。

图 8 反过来固定目标 F1，再比较执行时间。目标从 30% 提到 70% 时，单智能体耗时与群体耗时之比从约 3 倍升至 4.5 倍。

{% include paper-figure.html id="kimi-k2-5-fig-8" %}

**为了提速一共做了多少事。** [PARL](/blogs/agents/parallel-agent-rl/)只更新负责分工的模型。多个分支同时查资料，用户主要等最慢的一支，账单却要把所有分支加起来。BrowseComp 的三行分数也没有把并发、摘要方式和各分支上下文逐个拆开。要决定是否采用多智能体，我会在同一批题上先给单智能体加上下文管理，再固定总生成量和工具额度，对照耗时、漏项与重复检索。这个部署实验尚未执行。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　将同一组可并行、部分依赖和完全串行的任务分别交给单智能体和调度器，固定总生成量再固定等待时长，各测一次成功率。若优势只在可并行任务的等时比较里出现，就更适合把它归因于调度节省了等待。</p>

后续的 [Kimi K3 报告](/technical-reports/kimi-k3/)改动了视觉塔初始化和训练起点。跨代比较时，先区分「从 K2 继续联合训练」与「从头共同训练」。

</div>
