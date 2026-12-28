---
layout: post
title: "Gated Attention｜读完上下文后，注意力头能否选择少写一点？"
description: "从首位置注意力聚集到输出门控，区分注意力分配、写入和计算稀疏。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/gated-attention/
---

<div id="study" class="reading-point"></div>

## softmax 要把权重分完

即使当前查询没有值得读取的历史，普通注意力头的概率仍要加到 1。一种容易观察的现象是大量权重聚集在开头的位置。这个位置可能承担了吸收权重的作用，不能仅凭热图就断言它包含最重要的语义。

<div id="mechanism" class="reading-point"></div>

## 在查询上加门，还是在写回时加门

{% include paper-figure.html id="gated-attention-fig-1" %}

Qiu 等人比较多种门控位置。对缩放点积注意力的输出乘一个由当前输入决定的 sigmoid 门，允许头先完成读取，再压低写回主干的幅度。它发生在 softmax 之后，所以同一层的现有注意力分布不会被这次乘法直接重排。训练后的整个网络却可能学到不同的分配方式。

G4 先调节查询分量，再与键计算点积，候选位置的相对排序可能随之改变。G1 直接调节加权读取的输出。两者都增加参数，用多加查询头作第三个对照，可以检验仅增加表示容量是否足够。

假设某个头分给首词的注意力权重为 0.6。把这个头的输出整体乘 0.1，当前层已经算好的首词权重仍是 0.6。训练后再观察到首词权重变小，反映的是上游查询、键和跨层表示共同适应了门控。输出门的作用位置和最终观察到变化的位置因此可以不同。

<div id="comparison" class="reading-point"></div>

## 怎样判断收益来自门的位置

原论文改变门控施加的位置、粒度和非线性形式，观察困惑度、下游任务和训练稳定性。图 2 中基线跨层平均有 46.7% 的注意力落在首 token，引入门控后为 4.8%。这说明在所测设置中聚集大幅减弱。若要证明这正是性能改善的原因，还要分离非线性、额外参数与输入依赖性。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 15A2B，训练 400B 词元，后三行各增加约 201M 参数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2505.06708v1#page=4">表 1 · 15A2B，训练 400B 词元，后三行各增加约 201M 参数 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">平均困惑度 ↓</th><th scope="col">MMLU ↑</th><th scope="col">GSM8K ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">无门</th><td>6.026</td><td>58.79%</td><td>52.92%</td></tr>
      <tr><th scope="row">增加查询头</th><td>5.953</td><td>58.45%</td><td>53.30%</td></tr>
      <tr><th scope="row">查询门 G4</th><td>5.981</td><td>58.74%</td><td>53.97%</td></tr>
      <tr><th scope="row">输出门 G1</th><td>5.761</td><td>60.82%</td><td>55.27%</td></tr>
    </tbody>
  </table>
</div>

G1 比 G4 的困惑度低 0.220，GSM8K 数学准确率高 1.30 个百分点。增加查询头也未追平，削弱了纯参数量解释。还要让干扰内容的强度可控，才能区分选择了更好的位置和降低了无关内容的写回量。

### 首词吸走多少注意力，和门放在哪儿有关吗

表 4 进一步固定 sigmoid，比较门的位置与粒度。F-Attn 是首个词元获得的注意力权重，M-Act 是文中取整的隐藏状态最大激活值。前两项用于诊断内部行为，预测困惑度才直接反映下一词质量。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 门控与首词注意力，首词权重按原表小数列示">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2505.06708v1#page=7">表 4 · 门控与首词注意力，首词权重按原表小数列示 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">平均门值</th><th scope="col">首词权重</th><th scope="col">最大激活</th><th scope="col">困惑度 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">无门</th><td>—</td><td>0.467</td><td>1,053</td><td>6.026</td></tr>
      <tr><th scope="row">输出逐元素门</th><td>0.116</td><td>0.048</td><td>94</td><td>5.761</td></tr>
      <tr><th scope="row">输出逐头门</th><td>0.172</td><td>0.073</td><td>98</td><td>5.792</td></tr>
      <tr><th scope="row">输出门跨头共享</th><td>0.271</td><td>0.301</td><td>286</td><td>5.801</td></tr>
      <tr><th scope="row">值向量逐元素门</th><td>0.221</td><td>0.297</td><td>125</td><td>5.820</td></tr>
    </tbody>
  </table>
</div>

跨头共享与逐头门相比，首词权重从 0.073 增到 0.301，困惑度却只高 0.009。首词偏好减弱与预测改善同时出现，不足以说明消除首词偏好就是全部收益来源。还可以固定平均门值，单独打乱各头对应关系。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把一段完全无关的文字插到问题前面。若 G1 主要帮助忽略无用结果，干扰越强，写回幅度和答题表现的差异应越明显。</p>

## 三种看起来相似的稀疏

Qwen3-Next、3.5 和 3.6 的模型卡将 Gated DeltaNet 与 Gated Attention 交替使用。前者调节状态更新，后者控制读取后的输出。Qwen3.8-Next 的 QSA 则在精读前挑选历史块。输出接近零仍可能已经算过所有点积，只有实际跳过计算或访存，才能据此主张节省资源。

---

论文原文 · [arXiv 2505.06708v1](https://arxiv.org/pdf/2505.06708v1)

相关报告 · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})
