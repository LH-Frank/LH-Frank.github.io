---
layout: page
title: "技术报告 Kimi|Kimi K3: Open Frontier Intelligence"
description: "结合缩放曲线、视觉塔梯度和图表推理的工具对照，判断不同证据能解释什么。"
model: Kimi
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /technical-reports/kimi-k3/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Kimi Team · 2026-08-07 · arXiv 2607.24653v2 · [原文 PDF](https://arxiv.org/pdf/2607.24653v2)

<div id="study" class="reading-point"></div>

假如只能重做一次训练，应该换注意力、扩充专家池，还是把视觉塔从头训练？Kimi K3 的图 7 给出约 **2.5 倍**的缩放效率改善，却不足以替这三个选项排序。要看清哪些设计值得单独尝试，可以从报告中的三组对照入手。

<div id="mechanism" class="reading-point"></div>

## 历史状态和专家容量怎样分配

{% include paper-figure.html id="kimi-k3-fig-2" %}

表 1 展示了从 K2 到 K3 同时发生的变化。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · K2 与 K3 的架构配置逐项比较">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2607.24653v2#page=11">表 1 · K2 与 K3 的架构配置逐项比较 ↗</a></caption>
    <thead><tr><th scope="col">维度</th><th scope="col">K2</th><th scope="col">K3</th></tr></thead>
    <tbody>
      <tr><th scope="row">层间的注意力配置</th><td>61 层 MLA</td><td>69 层 KDA 与 24 层 MLA</td></tr>
      <tr><th scope="row">路由专家总数 / 每 token 选择数</th><td>384 / 8</td><td>896 / 16</td></tr>
      <tr><th scope="row">模型宽度 / 专家潜空间宽度</th><td>7,168 / 未采用</td><td>7,168 / 3,584</td></tr>
      <tr><th scope="row">总参数 / 激活参数</th><td>1.04T / 32.6B</td><td>2.78T / 104.2B</td></tr>
    </tbody>
  </table>
</div>

**读取历史。** KDA 用递推状态压缩过去的信息，MLA 保留可按位置访问的表示。两类层交错，减少每层都回读完整历史的开销。

{% include paper-figure.html id="kimi-k3-fig-3" %}

K3 用缩放的 sigmoid 限制每步对数衰减的下界。图 3 用 −5 举例。限制动态范围后，原本逐对处理的位置也能用稠密矩阵乘法计算。改动同时影响可学习的遗忘速度和计算路径。

**专家路由。** 共享专家仍走全宽路径，路由专家在减半的潜空间内计算。聚合后先做 RMSNorm，再投回全宽，减轻入选专家组合改变带来的尺度波动。更多专家还可能让少数设备接到过多 token，这由[分位数负载均衡](/blogs/base-model/quantile-balancing/)处理。

{% include paper-figure.html id="kimi-k3-fig-4" %}

**专家内部的乘法。** SwiGLU 的两个因子如果同时很大，低精度计算更容易溢出。SiTU-GLU 在门分支和上投影分支分别用缩放的 tanh，尺度为 4 和 25。原点附近近似线性，大幅度输入则被压缩。这改变了异常值的范围，训练效率还要从整体曲线判断。

<div id="comparison" class="reading-point"></div>

## 图 7 的横轴是训练计算量

{% include paper-figure.html id="kimi-k3-fig-7" %}

作者在分布外验证集上拟合验证损失与 FLOPs 的关系。读图时固定纵轴上的目标损失，横向比较两条曲线需要的计算量。横向差距衡量的是整套方案的训练效率。不能把它换算成某张卡上的每秒生成速度，也没有证据表明单换路由就能得到这个倍数。

第 3.2 节还有个容易忽略的细节。作者为余弦衰减和 WSD 分别搜索峰值学习率与批大小，调优后才比较最终损失。把同一套超参数强加给两个日程，可能只是在奖励碰巧更合适的那一方。同理，若要估计某个模块的贡献，至少要让两个版本各自有相近的调参预算。

## 图 6 能说明视觉塔训练更稳定吗

K3 从训练开始就交错输入视觉和文本，用同一预测任务更新主干与视觉塔。图 6 比较从头训练的 MoonViT-V2 和从 SigLIP 初始化的 MoonViT-3D。前者的视觉塔梯度范数更低，局部放大后尖峰也更少。作者报告视觉评测表现相当。

{% include paper-figure.html id="kimi-k3-fig-6" %}

这支持在该训练规模下尝试从头训练。两条曲线对应的视觉塔版本也不同，若想只检验初始化的作用，应当固定同一视觉塔、视觉 token 数、样本顺序与梯度裁剪设置，比较多次运行的尖峰频率和最终识字准确率。这组额外对照尚未执行。

## 表 2 为什么对图表问答更有用

K3 在表 2 默认使用最高推理档和温度 1.0。CharXiv 推理题需要读科学图表并作推断，MMMU-Pro 涉及更广的学科与图文题型。视觉塔权重固定，切换答题工具。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 按同一任务比较两种设置，末列按公布分数复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2607.24653v2#page=27">表 2 · 按同一任务比较两种设置，末列按公布分数复算 ↗</a></caption>
    <thead><tr><th scope="col">基准</th><th scope="col">常规</th><th scope="col">Python</th><th scope="col">增量</th></tr></thead>
    <tbody>
      <tr><th scope="row">CharXiv 推理</th><td>84.8</td><td>91.3</td><td>+6.5</td></tr>
      <tr><th scope="row">MMMU-Pro</th><td>81.6</td><td>83.4</td><td>+1.8</td></tr>
    </tbody>
  </table>
</div>

CharXiv 的增益多 4.7 分。调用工具同时增加了重看图像与校验计算的机会，不能把这部分差值算成视觉塔升级的贡献。

<div id="open-question" class="reading-point"></div>

假如读图时把 1.8 认成了 18，再精确的除法也救不回原始数字。要判断 6.5 分来自哪里，下一步应该留存工具输入、读出的坐标和中间算式，区分重新裁图、读数纠错与纯计算修正。只拿最终得分来证明视觉编码器识字更准，证据还差这一层。

提供已核准的图表读数，再切换 Python。如果增益仍在，计算和验证可能比视觉分辨率更值得投入。

</div>
