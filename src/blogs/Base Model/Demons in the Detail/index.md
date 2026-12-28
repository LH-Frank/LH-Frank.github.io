---
layout: post
title: "MoE 负载均衡｜为什么每篇文档都均匀分配，反而妨碍专家分工？"
description: "比较微批量与全局批量的统计范围，区分路由专门化和设备负载。"
topic: Base Model
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/base-model/demons-in-the-detail/
---

<div id="study" class="reading-point"></div>

## 一个总量完全平衡的反例

设一批只有数学和翻译两类等长文档，只有两个专家。数学文档把 90% 的 token 发给甲，翻译文档把 90% 发给乙。汇总起来两位专家各处理一半。若每个微批量只有一种文档，本地看到的却始终是 90∶10。

<div id="mechanism" class="reading-point"></div>

## 在哪一批词元上计算路由约束

{% include paper-figure.html id="demons-in-the-detail-algorithm-1" %}

路由均衡损失通常同时参考实际分配比例和平均路由概率。先在每个微批量计算惩罚再求平均，会不断拉平这种领域偏好。先按全局批量汇总负载，再计算约束，允许不同领域互补。决定结果的还有统计窗口里究竟包含多少种内容。

另一条路线不往训练目标里加负载损失，直接根据历史计数调专家偏置。它也要决定从多少样本中估计偏差。若两种做法都对窗口大小敏感，就有理由检查统计噪声和批内主题组成。

设两次微批各分派 100 次，某专家先接到 40 次，再接到 0 次。第二次只看眼前这个微批，它的份额为 0，累积计数给出的份额是 20%。最早一次更新用到的统计仍然偏向第一批，这说明算法名里的“近似”从何而来。

在开头的两个微批里，假设路由概率也分别是 90∶10 和 10∶90。按“专家数 × 分配份额与平均概率的内积”计算，两个微批各为 2 × (0.9² + 0.1²) = 1.64，先汇总再算则为 2 × (0.5² + 0.5²) = 1。这里忽略损失权重，只改变统计顺序。主题集中的每个微批都在接受比总体更强的纠偏。

<div id="comparison" class="reading-point"></div>

## 实验怎样区分均匀与专门化

{% include paper-figure.html id="demons-in-the-detail-fig-1" %}

图 1 的柱顶标签和表 1 最后一位略有出入。例如微批 LBL 的困惑度，图中为 8.168，表中为 8.167。下表和分差均采用表 1 的数字。

《Demons in the Detail》图 1 同时观察模型表现与不同领域的专家使用分布。前者检验放宽局部约束是否有训练收益，后者检查模型是否开始按内容分工。论文还改变负载损失系数，因为把惩罚减弱也可能让路由更集中。仅比较两个默认配置，无法分清究竟是统计范围还是正则强度起作用。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · MoE-3.4B，训练 120B 词元，优化批量固定 512">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.11873v2#page=5">表 1 · MoE-3.4B，训练 120B 词元，优化批量固定 512 ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">统计批量</th><th scope="col">困惑度 ↓</th><th scope="col">MMLU ↑</th><th scope="col">GSM8K ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">LBL</th><td>4</td><td>8.167</td><td>41.63%</td><td>13.57%</td></tr>
      <tr><th scope="row">LBL 同步</th><td>32</td><td>8.062</td><td>42.08%</td><td>15.01%</td></tr>
      <tr><th scope="row">LBL 同步</th><td>512</td><td>8.038</td><td>43.48%</td><td>15.31%</td></tr>
      <tr><th scope="row">Aux Free</th><td>4</td><td>8.521</td><td>41.30%</td><td>12.43%</td></tr>
      <tr><th scope="row">Aux Free</th><td>512</td><td>8.080</td><td>42.74%</td><td>14.18%</td></tr>
    </tbody>
  </table>
</div>

统计窗口从 4 扩大至 512，LBL 的平均困惑度降 0.129，Aux Free 降 0.441。数学题准确率分别提高 1.74 和 1.75 个百分点。没有辅助损失梯度的方案也改善，提示影响因素可能在两者共用的负载估计上。

### 只把微批均衡损失的权重调小够不够

一个替代解释是微批的限制太强，降低系数也许就能恢复专家分工。表 4 固定统计批量为 4，逐步下调均衡损失系数，最后再看统计批量为 512 的对照。HellaSwag 衡量能否选出符合常识的后续情节，MMLU 覆盖多个学科。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 均衡损失权重扫描，准确率（%）与平均困惑度">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2501.11873v2#page=7">表 4 · 均衡损失权重扫描，准确率（%）与平均困惑度 ↗</a></caption>
    <thead><tr><th scope="col">统计批量</th><th scope="col">权重</th><th scope="col">HellaSwag ↑</th><th scope="col">MMLU ↑</th><th scope="col">困惑度 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">4</th><td>0.008</td><td>62.81</td><td>41.63</td><td>8.167</td></tr>
      <tr><th scope="row">4</th><td>0.004</td><td>62.95</td><td>42.13</td><td>8.154</td></tr>
      <tr><th scope="row">4</th><td>0.001</td><td>62.97</td><td>41.71</td><td>8.159</td></tr>
      <tr><th scope="row">512</th><td>0.008</td><td>63.75</td><td>43.48</td><td>8.038</td></tr>
    </tbody>
  </table>
</div>

在 4 条样本内，权重减半让 MMLU 提高 0.50 个百分点，再减小反而回落。改用 512 条统计，MMLU 比三个微批设置中的最高值仍高 1.35 个百分点。调低系数只会缩小原有信号，扩大统计范围还会改变哪些专家该被纠正。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保持全局语料完全相同，只换同一批内文档的主题混合方式。若均匀打散后小窗口追上大窗口，主题聚集是可疑因素。</p>

## Qwen3 为什么关心统计范围

原版 Qwen3-MoE 没有固定共享专家，128 个专家每次选 8 个，并采用全局批量负载均衡。全局总量健康仍可能伴随某张设备在单步等待。实际复现实验可同时记录按领域的路由直方图、每步最忙设备的 token 数与验证损失。若分工更清楚但通信尾延迟上升，质量和系统成本都应如实报告。

---

论文原文 · [arXiv 2501.11873v2](https://arxiv.org/pdf/2501.11873v2)

相关报告 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})
