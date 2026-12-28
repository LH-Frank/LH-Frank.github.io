---
layout: post
title: "多 token 预测为什么可能学得更好，却未必生成得更快？"
date: 2026-12-13 00:00:00 +0800
topic: Base Model
lang: zh-CN
description: "分开看训练监督与推测解码，理解代码通过率、接受长度和实际延迟。"
permalink: /blogs/base-model/multi-token-prediction/
---

<div id="study" class="reading-point"></div>

## 一个决定影响后面许多步

写下循环边界时，模型已经部分决定了后续索引是否合法。下一个符号可能只是冒号或括号。单步预测也能通过后续位置获得训练信号，但当前表示没有被直接要求预测更远的结果。多 token 预测把几个未来位置的损失一起传回当前位置。

<div id="mechanism" class="reading-point"></div>

## 主干和预测头各算几次

{% include paper-figure.html id="multi-token-prediction-fig-2" %}

[Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) 在共享主干上设置多个独立预测头，每个头负责一个未来偏移。训练时未来标签都已知，能直接形成额外监督。生成时后续内容仍有不确定性，多个预测头给出的候选也可能互不一致。

训练时先保留主干的隐藏状态，逐个处理预测头，累加回传到隐藏状态的梯度，最后再穿过主干反向传播。这样不用让每个未来位置的整张词表分数同时驻留显存。监督跨度增加了，主干前向仍只做一遍。

**验证时怎样处理第一个错误。** 并行预测的四个候选如果前两个通过、第三个不符，第四个即便恰好正确也缺少已经确认的前缀。要从第一个分歧处重新继续。因此每个预测头的单独准确率也不能直接相加成平均接受长度。

<div id="comparison" class="reading-point"></div>

## 为什么同时测试代码和小型算法

代码任务用单元测试判断整段程序是否正确。固定 13B 模型，附表 S7 用 pass@1 估计一次生成可以解出的比例，比较多个未来跨度。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附表 S7 · 13B，括号内为相对单步的百分点变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.19737v1#page=16">附表 S7 · 13B，括号内为相对单步的百分点变化 ↗</a></caption>
    <thead><tr><th scope="col">预测跨度</th><th scope="col">MBPP ↑</th><th scope="col">HumanEval ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">一步</th><td>26.0%</td><td>14.1%</td></tr>
      <tr><th scope="row">两步</th><td>30.5%（+4.5）</td><td>15.2%（+1.1）</td></tr>
      <tr><th scope="row">四步</th><td>30.5%（+4.5）</td><td>15.8%（+1.7）</td></tr>
    </tbody>
  </table>
</div>

以单步为分母，HumanEval 的相对增幅约为 1.7 / 14.1 = 12.1%，MBPP 为 4.5 / 26.0 = 17.3%。这就是论文所说的约 12% 和 17%。MBPP 的收益在两步已达到，HumanEval 再延长还有 0.6 个百分点。小型算法任务则能控制规则和序列结构，帮助判断模型是否更容易学会长距离依赖。

## 接受长度怎样变成延迟

推测解码先起草候选，再由主模型验证。假设普通解码每步耗时 10 毫秒，起草与验证合计 18 毫秒，平均每轮最终产出 2 个 token，摊到每个是 9 毫秒。如果每轮只产出 1.5 个，成本就升到 12 毫秒。这个算例说明即使经常接受草稿，额外计算也可能抵消收益。

### 固定已经训练好的四步模型，再开关解码头

附表 S2 在 7B 模型上用 512 个词元作提示，再贪心生成 512 个词元。同一类材料始终以单头逐词解码为参照。每次前向得到多少词元衡量可并行确认的进度，速度比还计入验证开销。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附表 S2 · 批量 42，各列相对同任务单头测量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.19737v1#page=13">附表 S2 · 批量 42，各列相对同任务单头测量 ↗</a></caption>
    <thead><tr><th scope="col">启用头数</th><th scope="col">百科加速</th><th scope="col">图书加速</th><th scope="col">代码加速</th><th scope="col">代码词元/前向</th></tr></thead>
    <tbody>
      <tr><th scope="row">1</th><td>1.00×</td><td>1.00×</td><td>1.00×</td><td>1.00</td></tr>
      <tr><th scope="row">2</th><td>1.79×</td><td>1.77×</td><td>1.85×</td><td>1.94</td></tr>
      <tr><th scope="row">3</th><td>2.35×</td><td>2.32×</td><td>2.54×</td><td>2.78</td></tr>
      <tr><th scope="row">4</th><td>2.74×</td><td>2.67×</td><td>3.05×</td><td>3.50</td></tr>
    </tbody>
  </table>
</div>

四头代码补全平均每次前向得到 3.50 个词元，实测快 3.05 倍。按两个比值反推，一次多头前向的摊销时间约是单步的 3.50 ÷ 3.05 ≈ 1.15 倍。代码模型与百科、图书模型的训练数据和用量不同，跨列差异不能全归给代码更容易预测。

[Qwen 4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 标注一层 MTP、多步训练，并在 12 月 7 日记录了一次只更新 MTP 的发布。它与论文的多独立头方案有相同研究问题，具体结构不同。仅切换推理时的草稿模块也无法测出训练阶段额外监督的贡献。

<div id="open-question" class="reading-point"></div>

## 可追加的实验（未执行）

训练侧固定语料和主干，比较单步与多步监督，评测时都关闭草稿。推理侧固定同一主干与采样设置，在代码补全和开放写作上分别开关草稿，记录每轮最终产出、验证时间和端到端延迟。两组对照分别回答能力与速度问题。

把四步模型与多训练同等 FLOPs 的单步模型比较，再按测试失败是语法还是逻辑分类。

---

[论文原文](https://arxiv.org/pdf/2404.19737) · [Qwen 4 技术解读]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }})

延伸阅读 · [从 Hyper-Connections 到门控残差，四条流如何共享一次计算？]({{ '/blogs/base-model/hyper-connections/' | relative_url }})
