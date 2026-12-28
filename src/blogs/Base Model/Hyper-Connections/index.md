---
layout: post
title: "从 Hyper-Connections 到门控残差，四条流如何共享一次计算？"
date: 2026-12-13 00:00:00 +0800
topic: Base Model
lang: zh-CN
description: "比较跨层特征的读取、写入与混合，解释为什么消融时要控制归一化。"
permalink: /blogs/base-model/hyper-connections/
---

<div id="study" class="reading-point"></div>

## 单条残差流丢掉了什么选择

标准残差更新把子层输出加回输入。早期的实体线索与后期的推理结果长期累加在一个向量中，下一层只能从合成后的表示继续计算。若不同深度的信息保存在多条流里，模型就可以分别决定当前要读取哪些特征，以及新结果应当写到哪里。

<div id="mechanism" class="reading-point"></div>

## 一次子层计算，三种跨层选择

{% include paper-figure.html id="hyper-connections-fig-2" %}

[Hyper-Connections](https://arxiv.org/abs/2409.19606) 将跨层连接也变成可学习的对象。理解它可以沿三个方向看：如何把多条流合成子层输入，旧流之间怎样传递，以及子层输出如何分配回去。原论文同时考察稠密和稀疏语言模型，并扩展到视觉任务，用来检验收益是否依赖某一种前馈层或输入模态。

**读取**决定哪些流参与形成输入。**传递**决定旧状态之间要不要混合。**写回**决定同一份子层结果分别加到哪条流。静态版本给所有输入共用一组参数，动态版本允许连接随当前表示改变。

两个残差流分别记作 a 和 b。若读取端取 0.8a + 0.2b，经过子层得到增量 u，写回时仍可让两条流分别增加 u 和 0.1u。减少第二条流的写入不会自动改变下一层从它读多少。这个简化算例省略流间混合，正好暴露了读取和写回有两组独立系数。

<div id="comparison" class="reading-point"></div>

### 固定为四条流，再检验动态选择

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · OLMo-1B，训练 500B 词元">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2409.19606v3#page=7">表 2 · OLMo-1B，训练 500B 词元 ↗</a></caption>
    <thead><tr><th scope="col">连接方式</th><th scope="col">V3 困惑度 ↓</th><th scope="col">下游平均准确率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通残差</th><td>14.229</td><td>62.5%</td></tr>
      <tr><th scope="row">静态四流</th><td>14.025</td><td>63.6%</td></tr>
      <tr><th scope="row">动态四流</th><td>13.826</td><td>63.8%</td></tr>
      <tr><th scope="row">动态四流去掉 tanh</th><td>13.844</td><td>64.4%</td></tr>
    </tbody>
  </table>
</div>

普通残差换成静态四流，下游均值增加 1.1 个百分点。再动态化，只增加 0.2 个百分点。取消 tanh 后，V3 困惑度反而高 0.018，下游继续上升 0.6 个百分点。下一词预测和任务迁移给出的排序有分歧。

### 四条流在训练时要多存多少激活

附表 9 使用 8 张 GPU，每卡微批量固定为 16,384 个词元，比较 OLMo-1B 及其静态、动态扩展。表中报告的是训练占用。观察峰值能判断是否要调整批量，参数增量无法替代这项测量。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附表 9 · 相同微批量的显存占用，增幅按论文报告">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2409.19606v3#page=16">附表 9 · 相同微批量的显存占用，增幅按论文报告 ↗</a></caption>
    <thead><tr><th scope="col">连接</th><th scope="col">显存（GB）↓</th><th scope="col">相对原模型</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通残差</th><td>41.11</td><td>—</td></tr>
      <tr><th scope="row">静态双流</th><td>47.55</td><td>+15.7%</td></tr>
      <tr><th scope="row">动态双流</th><td>47.56</td><td>+15.7%</td></tr>
      <tr><th scope="row">静态四流</th><td>51.85</td><td>+26.0%</td></tr>
      <tr><th scope="row">动态四流</th><td>51.86</td><td>+26.1%</td></tr>
    </tbody>
  </table>
</div>

四流从静态换到动态，显示值只多 0.01 GB。动态双流改成动态四流则多 4.30 GB。显存受限时，先减少流数更可能腾出空间。推理时旧层激活可以及时释放，不能把 26.1% 直接套在 KV 缓存上。

## Qwen 为什么保留多流，却简化流之间的混合

[Qwen3.8-Next 架构报告](https://arxiv.org/html/2608.30320v1) 的 Gated Residual 让各分支保留自己的累积量，把选择能力放在读取端。减少旧流之间的显式混合，可以少做一次对宽残差状态的读取。保留四份状态仍要占用激活内存。

{% include paper-figure.html id="qwen3-8-next-fig-7" %}

[Qwen 4 的实现说明](https://huggingface.co/blog/qwen4) 给出了具体路径。四条流通过门控形成一份子层输入，注意力或 MoE 只处理这一份输入。得到一个输出后，各流按自己的权重加回。四条流提供四种积累历史的方式，核心子层仍然只计算一次。

## 为什么比较时必须看同一列

前代报告另在 28 层模型上同时列出是否使用 GatedNorm。这里用最终训练损失比较跨层读取，不能和上一张 OLMo 表里的验证困惑度直接对齐。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Qwen3.8-Flash-Next 表 6 · 28 层最终损失 ↓，缺项按原表保留">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2608.30320v1#page=12">Qwen3.8-Flash-Next 表 6 · 28 层最终损失 ↓，缺项按原表保留 ↗</a></caption>
    <thead><tr><th scope="col">残差设计</th><th scope="col">无 GatedNorm</th><th scope="col">有 GatedNorm</th></tr></thead>
    <tbody>
      <tr><th scope="row">Pre-Norm 残差</th><td>1.789</td><td>1.787</td></tr>
      <tr><th scope="row">Block AttnRes，S = 4</th><td>1.773</td><td>1.768</td></tr>
      <tr><th scope="row">Block AttnRes，S = 2</th><td>1.770</td><td>1.766</td></tr>
      <tr><th scope="row">Full AttnRes</th><td>1.762</td><td>1.758</td></tr>
      <tr><th scope="row">四分支 GR</th><td>—</td><td>1.762</td></tr>
    </tbody>
  </table>
</div>

若拿没有 GatedNorm 的 Full AttnRes 与带它的 GR 比，两者恰好都是 1.762。固定在右列再比，还差 0.004。GR 缺少左列，无法在它自身上估计移除归一化的代价。

同列结果说明 GR 在这个设置下缩小了与完整跨层注意力的差距。单凭训练损失仍无法判断多流状态占用的带宽是否值得，尤其需要结合长序列和不同批量下的实测。

<div id="open-question" class="reading-point"></div>

## 可追加的实验（未执行）

固定主干宽度、归一化和训练 token 数，把分支数设为 1、2、4、8，报告训练损失、峰值激活内存和每秒 token 数。再把动态读门替换为静态权重，判断提升中有多少来自按输入调整读取方式。

在推理时用训练集平均混合矩阵替换动态矩阵，若分数仍接近，主要价值可能来自训练期优化路径。

---

[论文原文](https://arxiv.org/pdf/2409.19606) · [Qwen 4 技术解读]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }})

延伸阅读 · [Gated DeltaNet 如何改写一条记忆，又保留其他线索？]({{ '/blogs/base-model/gated-deltanet/' | relative_url }})
