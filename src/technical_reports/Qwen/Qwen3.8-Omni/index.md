---
layout: page
title: "技术报告 Qwen|Qwen3.8-Omni: Towards Native Omni-Modal Agents"
description: "对照三项长视频任务，分析音视频取证、跨轮上下文和工具调用的代价。"
model: Qwen
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /technical-reports/qwen3-8-omni/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Qwen Team · 2026-09-22 · arXiv 2609.25611v1 · [原文 PDF](https://arxiv.org/pdf/2609.25611v1)

<div id="study" class="reading-point"></div>

假设录像里有人说“按刚才屏幕右边那条曲线来算”。只看这一帧，图已经翻页了。只听转写，连横轴是什么都不知道。模型需要先定位说话时间，再回看之前的画面。Qwen3.8-Omni 报告里最有用的一组对照，就在于**同一模型能不能主动回看原始材料**。

<div id="mechanism" class="reading-point"></div>

## 把视频理解拆成两次决策

{% include paper-figure.html id="qwen3-8-omni-fig-1" %}

直接作答时，视频怎样采样、哪些细节值得保留，在模型开始推理前就大致决定了。换用 Qwen Code，模型可以先根据问题规划，再调用工具定位并核验片段。多轮之间保留上下文，已经找到的证据可以继续用。第 5 节还讨论了并行分析音频与画面的可能性，表 7 没有单独测试并行本身的贡献。

### 声音与画面如何进入模型

{% include paper-figure.html id="qwen3-8-omni-fig-2" %}

**内容和位置。** 普通音频编码器 AuT 保留语音、环境声的内容，[Spatial AuT](/blogs/multimodal/spatial-aut/)另从多通道中提取方向等空间线索。两路音频和视觉特征经适配器接入 Thinker。先固定语言模型，各自对齐输入端，再联合训练。

**长序列筛选。** 引入[稀疏注意力](/blogs/base-model/qwen-sparse-attention/)时，先用全注意力分布监督索引器，等它学会选块，再真正限制可读位置。先对齐再稀疏，可以让筛选器在训练早期看到自己错过的位置。

后训练先合并领域教师生成的轨迹，再用强化学习约束任务结果与交互质量，长任务还看实际执行结果。这里有两种容易混在一起的选择。索引器决定当前层读哪些已有 token，工具决定下一轮把哪段原始视频带进上下文。表 7 直接改变的是后者所在的执行流程。

### 实时版还要决定何时开口

{% include paper-figure.html id="qwen3-8-omni-fig-3" %}

实时版中，Thinker 生成文本并提供高层表示，Talker 逐帧预测语音码，MTP 补齐当前帧的其余码本，Code2Wav 增量合成声音。回看能提高证据覆盖率，额外的定位步骤也会拖慢回应。下文的工具实验评估离线视频问答，无法代替首音延迟和打断测试。

<div id="comparison" class="reading-point"></div>

## 给两个模型相同的工具会发生什么

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · 直接读取 → Qwen Code，括号内为同模型增量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2609.25611v1#page=14">表 7 · 直接读取 → Qwen Code，括号内为同模型增量 ↗</a></caption>
    <thead><tr><th scope="col">视频任务</th><th scope="col">Qwen3.8-Omni-Flash</th><th scope="col">Gemini 3.8 Flash</th></tr></thead>
    <tbody>
      <tr><th scope="row">OmniVideoBench</th><td>63.4 → 67.8（+4.4）</td><td>65.2 → 70.1（+4.9）</td></tr>
      <tr><th scope="row">Video-MME-v2</th><td>65.0 → 71.3（+6.3）</td><td>71.0 → 72.7（+1.7）</td></tr>
      <tr><th scope="row">LVOmniBench</th><td>63.3 → 73.6（+10.3）</td><td>70.7 → 70.7（0）</td></tr>
    </tbody>
  </table>
</div>

先在模型内看增量，再跨模型比较，可以扣除直接读视频时的起点差异。LVOmniBench 上 Qwen 从落后 7.4 分变成领先 2.9 分。OmniVideoBench 上它的增量却比 Gemini 少 0.5 分。两个模型使用相同框架，仍可能选中不同帧、回看不同次数。

## 省下的 66,619 个 token 怎么理解

第 6.2.2 节表 8 只列了 OmniVideoBench 的消耗。把两张表按同一模型和设置对齐，就能同时检验省输入和答得准这两个目标。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7、8 · Qwen3.8-Omni-Flash，OmniVideoBench">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2609.25611v1#page=14">表 7、8 · Qwen3.8-Omni-Flash，OmniVideoBench ↗</a></caption>
    <thead><tr><th scope="col">读取方式</th><th scope="col">平均每题 token ↓</th><th scope="col">得分 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">直接读取</th><td>145,736</td><td>63.4</td></tr>
      <tr><th scope="row">工具回看</th><td>79,117</td><td>67.8</td></tr>
    </tbody>
  </table>
</div>

按差额除以原值计算，平均少用 **45.7%**。论文没有逐项分摊少读的帧、复用的上下文和额外的规划开销，也没有说另外两项都省下相同比例。

如果线索集中在两个时间点，定位后精读很划算。如果问题要求逐一统计整场视频里每次换人发言，漏检一次就可能改变答案。后者对证据覆盖率更敏感。工具排队和视频解码同样要花时间，仅凭 token 数无法预测等待时长。

## 视听空间任务上的提升有多大

视频问答可以靠文字和画面完成。要检验多通道音频分支的设计动机，还要看一组专门考查声源方向和空间关系的题。[OmniEchoBench](https://arxiv.org/html/2609.23407v1#S3) 将相机视野之外的声源也纳入测试，能减少只看画面就猜中位置的机会。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 视听空间任务，按表格原值 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2609.25611v1#page=12">表 5 · 视听空间任务，按表格原值 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">Qwen3.5-Omni-Plus</th><th scope="col">Gemini 3.8 Flash</th><th scope="col">Qwen3.8-Omni-Flash</th></tr></thead>
    <tbody>
      <tr><th scope="row">OmniEchoBench</th><td>23.3</td><td>32.0</td><td>43.9</td></tr>
    </tbody>
  </table>
</div>

[第 13 页正文](https://arxiv.org/pdf/2609.25611v1#page=13)给出的末项是 41.7。按表 5 与正文分别计算，和前代相比的提升为 20.6 与 18.4 分。两版都领先表内这两个参照，但更换系统时编码器、数据和推理主干一起变化，因果归属仍不确定。[Spatial AuT 的实验分析](/blogs/multimodal/spatial-aut/#comparison)把这组数据和 OmniEcho 论文的单路、双路消融放在一起，也解释了为什么声音出现的时间不能代替声源方向。

<div id="open-question" class="reading-point"></div>

## 怎样复核少读后有没有漏证据

一个尚未执行的实验是用同段视频设计局部查数和全片计数两组问题，标出最小证据时间段。在同一 token 预算下比较均匀采样、模型选段和人工给定片段，分别记证据覆盖率、看到完整证据后的答对率与端到端时间。如果人工给片段仍读错图，就要回头查分辨率和图例识别，继续调检索策略很难奏效。

</div>
