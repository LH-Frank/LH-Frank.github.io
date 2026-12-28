---
layout: page
title: "技术报告 KT|Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises"
description: "从韩语工具编排的排名反转追到训练数据与多轮轨迹，核查长上下文、量化均分和推理吞吐。"
model: KT
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /technical-reports/midm-k-3-pro/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Korea Telecom，AX Future Technology Institute · [arXiv:2612.37199v1](https://arxiv.org/abs/2612.37199v1) · [作者报告](https://arxiv.org/pdf/2612.37199v1)，封面日期 2026-12-23，arXiv 提交于 12 月 22 日

<div id="study" class="reading-point"></div>

给助手一份订单，让它查客户、核库存、更新交期。每次调用的函数名和参数都可以合法，但如果它把第二批货的到货日写到第一批上，工作还是没有完成。KT 的韩语工具编排评测里出现了类似的评分分歧。

<div id="mechanism" class="reading-point"></div>

## 哪些变化发生在预训练

KT 保留 Nemotron 3 Super 的 Mamba-2、分组查询注意力和 LatentMoE 混合架构，在原词表上加入 20,480 个韩语词元。新行全部可以借用参考模型表示来初始化。按更少词元优先，还有一个压缩率更高的候选，最终没有采用。原因见[扩词表实验](/blogs/pre-training/korean-vocabulary/)。

保留主干可以从接口理解。分词器先决定一句韩语要占多少个位置，Mamba-2 递推维护历史状态，分组查询注意力让一组查询头共用键和值，LatentMoE 则在专家计算处按输入选择路径。缩短序列能同时改变这几处的工作量，扩词表却也扩大了词嵌入和输出层。表 8 沿用整套模型，不能识别其中单个部件的贡献。

第一轮继续预训练侧重韩语，第二轮加入领域知识和科学数学问题。学习率衰减后，训练序列由 8K 扩到 512K。第 3.3 节先比较短长序列比 8∶2 与 6∶4，在两者 RULER 表现接近时，保留推理和代码成绩更好的 8∶2 起步，后期再提高长序列比例。产品说明中的上下文上限是 256K。

{% include paper-figure.html id="midm-k-3-pro-fig-4" %}

## 怎样把工具调用训练成完整任务

监督微调先用较小的 Nano 模型训练不同领域的专家，通过 [MergeMix](/blogs/pre-training/mergemix/) 选数据比例。工具样本先检查函数规范、参数类型和返回值，再看行动与计划是否一致、是否正确使用结果、失败后如何恢复。个别步骤不合格时，可以只去掉相应的损失。

{% include paper-figure.html id="rollout-episodes-fig-6" %}

强化学习的工程问题出现在过滤以后。工具任务往往更晚完成，先到先训练容易让短题占满一批。KT 按任务、在线通过率和长度重组批次。长任务中若助手把历史压成摘要，训练还得保存压缩前的输入。[异步组批与分段训练](/blogs/agents/rollout-episodes/)解释这两处采样偏差。

最终用七位专门教师向同一学生蒸馏。学生先生成，教师基于学生实际走到的前缀给出下一词分布。13 类任务分三个周期训练，首轮均匀采样，后续参考上一轮早期师生对数概率差的离散程度修改采样比例。这个统计量在这里决定下一轮抽什么题，与[按领域调节蒸馏信号](/blogs/alignment/multi-teacher-on-policy-distillation/)的作用位置不同。

<div id="comparison" class="reading-point"></div>

## 函数调用更准，整项任务也更好吗

表 8 把 OrchestrationBench 的函数调用和整体任务拆成两列，单位为分。下表另列一项需要整合长文信息的 AA-LCR，便于区分阅读能力与工具执行。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · OrchestrationBench 两项得分与长文档测试，分数越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37199v1#page=20">表 8 · OrchestrationBench 两项得分与长文档测试，分数越高越好 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">函数调用</th><th scope="col">整体任务</th><th scope="col">AA-LCR</th></tr></thead>
    <tbody>
      <tr><th scope="row">Nemotron 3 Super</th><td>87.4</td><td>76.8</td><td>59.0</td></tr>
      <tr><th scope="row">Mi:dm K 3.0 Pro</th><td>80.2</td><td>67.4</td><td>69.0</td></tr>
      <tr><th scope="row">Solar-Open2</th><td>72.9</td><td>75.5</td><td>64.0</td></tr>
    </tbody>
  </table>
</div>

Mi:dm 比 Solar-Open2 的调用分高 **7.3**，整体分却低 **8.1**。相对初始化所用的 Nemotron 3 Super，Mi:dm 在 AA-LCR 高 10.0 分，在两项编排指标都低。三列各自有独立判分规则，把整体分除以函数调用分，得不到“调用正确之后的成功概率”。要定位失败原因，还得追踪工具结果如何进入下一步。

## 加长上下文后，短题还答得好吗

{% include paper-figure.html id="midm-k-3-pro-fig-3" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 检查点成绩，括号内为相对上一阶段的变化，单位为百分点">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37199v1#page=6">表 2 · 检查点成绩，括号内为相对上一阶段的变化，单位为百分点 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">KMMLU-Pro</th><th scope="col">GPQA-Diamond</th><th scope="col">HumanEval</th></tr></thead>
    <tbody>
      <tr><th scope="row">原底座</th><td>57.73</td><td>62.63</td><td>76.83</td></tr>
      <tr><th scope="row">第二轮混合后</th><td>65.24</td><td>59.09</td><td>79.27</td></tr>
      <tr><th scope="row">衰减后</th><td>67.93（+2.69）</td><td>62.12（+3.03）</td><td>87.80（+8.53）</td></tr>
      <tr><th scope="row">长文适配后</th><td>69.06（+1.13）</td><td>45.96（−16.16）</td><td>76.83（−10.97）</td></tr>
    </tbody>
  </table>
</div>

KMMLU-Pro 测韩语知识，GPQA-Diamond 检查科学推理，HumanEval 用程序测试检验代码功能。衰减阶段三项同涨，适配后只有韩语继续上升。代码恰好回到底座水平，单看两个端点就会漏掉中间的改善。

两轮 8K 检查点没有 RULER 分数，因而长文收益还缺一个对应的起点。最终 90.38 是 4K 至 256K 的平均值，无法说明在 512K 上的准确率。长文适配还改变了数据配比，不能把短题回退全归给窗口。第 9 节成品模型另有后训练和抽样协议，不宜接到这张表末尾当作同一条学习曲线。

要区分拼接长度和额外训练量，可以做一次配对试验。从衰减结束点复制两组，固定数据比例、更新词元和学习率，只改样本拼接长度。每组同时跑短题和分长度检索，记录收益从哪个长度开始出现。

## 部署时有两个数字要拆开看

### 量化后哪些准确率下降了

在同一检查点上比较 BF16 与 NVFP4，可以先检查低精度部署有没有牺牲特定任务。CLIcK 分开测韩语文化和语言知识，AIME 考数学解题，LongBench v2 需要从长输入中推理。每行都是答对的百分比。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 量化前后准确率（%）↑，末列为复算的百分点差">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37199v1#page=12">表 4 · 量化前后准确率（%）↑，末列为复算的百分点差 ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">BF16</th><th scope="col">NVFP4</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">CLIcK 文化</th><td>75.99</td><td>76.36</td><td>+0.37</td></tr>
      <tr><th scope="row">CLIcK 语言</th><td>75.69</td><td>79.08</td><td>+3.39</td></tr>
      <tr><th scope="row">AIME</th><td>52.73</td><td>51.13</td><td>−1.60</td></tr>
      <tr><th scope="row">LongBench v2</th><td>48.91</td><td>46.72</td><td>−2.19</td></tr>
      <tr><th scope="row">原表综合</th><td>74.85</td><td>75.57</td><td>+0.72</td></tr>
    </tbody>
  </table>
</div>

按表中九列等权，分别得到 **75.81% 和 76.03%**，用未舍入的均值相减约为 0.21 个百分点。两项指令测试各含提示级和指令级子列，第 6 节没有给出足以重建综合分的权重。若部署目标主要是长文档问答，LongBench v2 的下降比综合分的微升更值得复查。

### 峰值吞吐来自哪一步

表 5 在 B200 上做压力测试，每个请求输入 1,024 个词元、输出 10,240 个词元，同时限制首词元和后续词元延迟。Goodput 只统计满足时延约束的输出。逐次去掉一项优化，可以看到它与余下两项搭配时的贡献。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 满足时延条件的输出词元数，单位为每秒每卡 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37199v1#page=12">表 5 · 满足时延条件的输出词元数，单位为每秒每卡 ↑ ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">Goodput</th><th scope="col">相对 BF16</th></tr></thead>
    <tbody>
      <tr><th scope="row">BF16 基线</th><td>2,947</td><td>1.00×</td></tr>
      <tr><th scope="row">去掉 NVFP4</th><td>6,770</td><td>2.30×</td></tr>
      <tr><th scope="row">去掉 DFlash2</th><td>5,461</td><td>1.85×</td></tr>
      <tr><th scope="row">去掉 ReplaySSM</th><td>7,767</td><td>2.64×</td></tr>
      <tr><th scope="row">三项全部启用</th><td>15,595</td><td>5.29×</td></tr>
    </tbody>
  </table>
</div>

移除 DFlash2 后每秒少了 10,134 个合格词元，降幅最大。表里没有单独启用 DFlash2 的行，不能把这个差值当成它独立运行的收益。批量很小时，保存和恢复状态的额外工作能否摊平也会变化，详见 [ReplaySSM 的小批量对照](/blogs/base-model/replayssm/)。

<div id="open-question" class="reading-point"></div>

若用于订单助手，我会优先保留每一步的工具参数、返回值和最终单元格，分别统计调用错误和调用成功后写错对象的次数。表 8 指出了值得追查的差距，尚不足以判定哪一步负责。本文复核了公开报告及算术，没有调用 API 或复测硬件。

</div>
