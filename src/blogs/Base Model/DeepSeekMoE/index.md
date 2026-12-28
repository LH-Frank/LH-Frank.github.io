---
layout: post
title: "DeepSeekMoE 为什么要让部分专家始终工作？"
date: 2026-12-13 00:00:00 +0800
topic: Base Model
lang: zh-CN
description: "从重复学习公共知识的问题出发，分析细粒度专家与共享专家的分工。"
permalink: /blogs/base-model/deepseek-moe/
---

<div id="study" class="reading-point"></div>

## 路由均匀，专家就有分工吗

财报、代码、医学文本都含有数字、标点和常见语法。如果每个 token 只能交给不同的路由专家处理，多个专家可能反复学习同一套基础模式。即使路由器把负载分得很均匀，各专家仍可能做着相似的事。

[DeepSeekMoE](https://arxiv.org/abs/2401.06066) 关心两种浪费。一个大专家可能捆绑多种能力，调用其中一种时要连同其他能力一起计算。多个专家也可能重复存储相同的知识。

<div id="mechanism" class="reading-point"></div>

## 拆小专家，再为公共部分留出通路

{% include paper-figure.html id="deepseek-moe-fig-2" %}

设原来从 8 个等宽专家中选 2 个。将每个拆成两个半宽专家后，从 16 个中选 4 个。忽略路由和通信，激活的中间维度总和不变，候选组合却从 28 种增至 1,820 种。这个例子说明组合自由度增加，实际路由是否会使用这些组合仍需测量。

再把部分计算预算固定给共享专家，所有 token 都能使用同一条通路。路由专家就有机会把容量留给差异更大的模式。共享比例过高也会挤占可选择的容量，因此共享数本身需要消融。

对照原文附表 7 里的 2B 模型。一个共享专家加上从 63 个候选中选出的 7 个路由专家，每个只有标准前馈层四分之一宽。一次经过 8 个子专家，合计相当于两条标准前馈路径的中间宽度。共享部分占激活宽度的八分之一，不能把总专家数 64 直接拿来估计每个词元的开销。

<div id="comparison" class="reading-point"></div>

## 为什么先做小模型，再扩大规模

论文在小规模设置下分别改变专家划分和共享方式，降低了逐项比较的成本。先给 GShard 相同的总量和激活预算，再放宽基线的计算预算，检验它要多做多少工作才能追平损失。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1、2 · 训练 100B 词元，计算按 2K 词元计">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2401.06066v1#page=10">表 1、2 · 训练 100B 词元，计算按 2K 词元计 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">FLOPs</th><th scope="col">Pile 损失 ↓</th><th scope="col">HellaSwag 零样本准确率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">GShard 2B</th><td>4.3T</td><td>1.867</td><td>50.5%</td></tr>
      <tr><th scope="row">DeepSeekMoE 2B</th><td>4.3T</td><td>1.808</td><td>54.8%</td></tr>
      <tr><th scope="row">GShard 2.9B</th><td>5.8T</td><td>1.808</td><td>54.4%</td></tr>
    </tbody>
  </table>
</div>

同为 2B、训练 100B 词元，Pile 损失少 0.059，HellaSwag 常识续写准确率高 4.3 个百分点。扩大 GShard 到 2.9B 后损失追平，每 2K 词元的计算却从 4.3T 增至 5.8T FLOPs。算术量还没有计入跨设备通信。

HellaSwag 要在多个候选中选出合理的事件后续。常识续写和语料预测损失同时改善，支持参数使用效率的判断。要判断专家是否真正分工，还需要比较移除高权重专家和低权重专家造成的损失。

### 给传统路由更宽的专家，差距还剩多少

附表 8 放宽了 GShard 的参数预算，训练量仍是 100B 词元。用两档更大专家检验纯扩容能否追平细粒度路由。表里把激活的专家参数与全部模型参数分开，RACE-high 是高中英语阅读选择题，HumanEval 按第一次提交能否通过代码测试计分。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附表 8 · 更宽的 GShard 与 DeepSeekMoE，参数只计激活的专家">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2401.06066v1#page=38">附表 8 · 更宽的 GShard 与 DeepSeekMoE，参数只计激活的专家 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">激活专家参数</th><th scope="col">Pile 损失 ↓</th><th scope="col">RACE-high 5-shot ↑</th><th scope="col">HumanEval ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">GShard ×1.2</th><td>0.28B</td><td>1.824</td><td>31.9%</td><td>3.7%</td></tr>
      <tr><th scope="row">GShard ×1.5</th><td>0.35B</td><td>1.808</td><td>32.4%</td><td>3.0%</td></tr>
      <tr><th scope="row">DeepSeekMoE</th><td>0.24B</td><td>1.808</td><td>31.7%</td><td>4.9%</td></tr>
    </tbody>
  </table>
</div>

与 ×1.5 比，DeepSeekMoE 激活的专家参数少约 31%，Pile 损失持平，阅读低 0.7 个百分点，代码高 1.9 个百分点。这组数据支持用较窄的激活路径达到接近的语言建模损失。实际推理时间还依赖路由、设备通信和并发。

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 每步从 256 个路由专家中选 8 个，另用一个共享专家。这个配置与共享分工的动机一致，不能仅从编号判断哪一个专家负责数学或视觉。

<div id="open-question" class="reading-point"></div>

## 可追加的实验（未执行）

在相同数据与激活宽度下训练有无共享路径的两组模型。对同一道题替换公司名、数字格式或语言，比较路由集合重叠率，再对同一批样本屏蔽选中专家。若路由变化很大但输出几乎不变，专家编号的差异就不足以证明功能分化。

还要把切细与共享分别开关，记录专家输出相似度和跨卡字节数。若相似度下降而每秒处理量也大幅下降，节约参数容量就未必节约时间。

---

[论文原文](https://arxiv.org/pdf/2401.06066) · [Qwen 4 技术解读]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }})

延伸阅读 · [Engram 与 N-gram 嵌入，哪些知识值得查表？]({{ '/blogs/base-model/engram/' | relative_url }})
