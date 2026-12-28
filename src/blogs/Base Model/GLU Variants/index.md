---
layout: post
title: "SwiGLU｜前馈层多一条投影，比较时要缩掉多少宽度？"
description: "用参数预算推导门控层宽度，再看原论文怎样分离激活函数与乘法的作用。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/glu-variants/
---

<div id="study" class="reading-point"></div>

## 前馈层中为什么需要两条支路

两个输入可以激活同一个内容通道，却需要把它传给不同的后续计算。一条支路表示内容，另一条根据当前输入决定通过多少，才可能在同一层里做这种选择。

<div id="mechanism" class="reading-point"></div>

### 对照式（6）里的两次投影

{% include paper-figure.html id="glu-variants-eq-6" %}

普通前馈层先把隐藏向量放大到中间维，逐元素激活，再投影回去。SwiGLU 为同一输入做两次独立投影，其中一路通过 SiLU，再与另一路逐元素相乘。某个通道即使在内容支路上很强，也能被另一支路压低。SiLU 的输出不局限在零到一，因此这种门也能改变符号和幅度。

把一个中间通道写成两个数更容易看出乘法做了什么。内容投影为 2 时，门的输入若为 −1，SiLU 约为 −0.269，乘积约为 −0.538。若门的输入改为 2，乘积约为 3.52。随后输出矩阵把各通道重新混合。因此一个门值本身不能读成该特征的重要性概率。

<div id="comparison" class="reading-point"></div>

## 用同样多的参数作比较

忽略偏置，输入宽度为 d，中间维为 h，普通前馈层约有 2dh 个参数。门控层若保持 h 就有 3dh 个参数。把中间维改为原来的三分之二，才能让两者矩阵参数量接近。否则无法排除额外参数带来的收益。

原论文在匹配参数和计算量的片段填空任务上分别改变激活函数与乘法结构。固定到 524,288 步，验证集对数困惑度越低，说明预测缺失片段时赋给真实词元的概率越高。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 相同训练步数的验证对数困惑度 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2002.05202v1#page=2">表 1 · 相同训练步数的验证对数困惑度 ↓ ↗</a></caption>
    <thead><tr><th scope="col">前馈层</th><th scope="col">逐元素相乘</th><th scope="col">激活</th><th scope="col">对数困惑度</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通 FFN</th><td>无</td><td>ReLU</td><td>1.677</td></tr>
      <tr><th scope="row">普通 FFN</th><td>无</td><td>Swish</td><td>1.683</td></tr>
      <tr><th scope="row">双线性</th><td>有</td><td>无</td><td>1.648</td></tr>
      <tr><th scope="row">SwiGLU</th><td>有</td><td>Swish</td><td>1.636</td></tr>
      <tr><th scope="row">GEGLU</th><td>有</td><td>GELU</td><td>1.633</td></tr>
    </tbody>
  </table>
</div>

单换 Swish 比 ReLU 高 0.006。用双线性乘积却低 0.029，在乘积分支再加 Swish 又低 0.012。乘法交互值得单独考察。SwiGLU 与 GEGLU 只差 0.003，无法据此把前者作为所有任务的首选。

### 填空表现能否预测监督任务的排序

作者拿完成预训练的各模型在包含 SQuAD、GLUE 和 SuperGLUE 的混合任务上微调一次，再看验证集。BoolQ 判定段落能否支持一个是非答案，RTE 判断句子间的蕴含关系，WiC 判断同一词在两个语境中是否同义。后三列都是分类准确率，首列沿用原文整组任务的平均分。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · SuperGLUE 开发集，节选 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2002.05202v1#page=4">表 3 · SuperGLUE 开发集，节选 ↑ ↗</a></caption>
    <thead><tr><th scope="col">前馈层</th><th scope="col">整组均分</th><th scope="col">BoolQ</th><th scope="col">RTE</th><th scope="col">WiC</th></tr></thead>
    <tbody>
      <tr><th scope="row">ReLU</th><td>72.76</td><td>80.15</td><td>83.39</td><td>67.71</td></tr>
      <tr><th scope="row">双线性</th><td>73.81</td><td>81.53</td><td>82.67</td><td>69.28</td></tr>
      <tr><th scope="row">GEGLU</th><td>73.96</td><td>81.19</td><td>83.39</td><td>67.08</td></tr>
      <tr><th scope="row">SwiGLU</th><td>74.56</td><td>81.19</td><td>85.20</td><td>67.24</td></tr>
    </tbody>
  </table>
</div>

预训练时 GEGLU 对数困惑度更低，微调后 SwiGLU 的整组均分高 0.60。两者在 BoolQ 上持平，RTE 相差 1.81 分。双线性在 WiC 上还高于两种带非线性门的模型。一次微调无法估计训练种子带来的波动，微小排名差值得复测。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把门值在同一批不同样本间打乱，保留分布却破坏条件对应。若性能损失很小，门的边际尺度可能比输入依赖更重要。</p>

## 在 Qwen 中如何辨认三种门

Qwen2 和 Qwen3 继续使用 SwiGLU。它调整单个位置的前馈通道。MoE 路由选择哪些前馈专家参与，门控注意力则调节读取结果。给模型增加一条门控路径时，先确定它作用于通道、专家还是注意力输出，才知道该匹配中间宽度、激活专家数还是注意力参数。

---

论文原文 · [arXiv 2002.05202v1](https://arxiv.org/pdf/2002.05202v1)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})
