---
layout: post
title: "YaRN｜为什么扩展上下文时不能把所有距离等比压缩？"
description: "将频段缩放、注意力温度和训练长度拆开，读懂长文本困惑度的边界。"
topic: Long Context
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/long-context/yarn/
---

<div id="study" class="reading-point"></div>

## 远处别越界，近处别挤在一起

假设模型只在 4K 内受训，部署时需要 64K。把所有位置除以 16 可以让末端重新落回熟悉的范围，但距离为 1 的两个词现在只隔 1/16。若局部语法依赖这点变化，直接插值就有代价。

<div id="mechanism" class="reading-point"></div>

## 按频率决定哪些维度需要插值

{% include paper-figure.html id="yarn-fig-1" %}

RoPE 的不同维度在训练窗口内经历的旋转圈数不同。YaRN 对转过很多圈的高频成分尽量保留局部分辨率，对慢变化的低频成分采用更强插值，中间频段平滑过渡。同时调整注意力的尺度，以适应候选位置增多带来的权重分布变化。

**把一组频率代进去。** 论文对 Llama 举的两个分界是 1 圈和 32 圈。假设原窗口 4,096，目标扩大 16 倍。波长 8,192 的维度只走了半圈，角频率缩至原来的 1/16。波长 64 的维度已走了 64 圈，保持原频率。中间维度按原窗口内的圈数连续混合两种频率。这样扩大到 64K 时，近邻仍可由高频维度区分。

**再校正注意力的集中程度。** 候选位置变多，即使正确位置的点积不变，其他位置的指数和也可能增大。温度作用于整个打分分布，与上一段改变各维旋转速度的作用不同。

<div id="comparison" class="reading-point"></div>

## 观察长度曲线比只看末端更有用

原文选取 Proof-pile 中十篇至少 128K 的长文，以 256 为滑动步长计算困惑度。先在同一个 7B 家族内切换目标倍率，逐列观察在哪一档失效。另列 Code Llama 作为采用不同训练配方的外部参照。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1、7 · 7B，滑窗困惑度 ↓，超过 10 按原表阈值保留">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2309.00071v3#page=8">表 1、7 · 7B，滑窗困惑度 ↓，超过 10 按原表阈值保留 ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">32K</th><th scope="col">64K</th><th scope="col">128K</th></tr></thead>
    <tbody>
      <tr><th scope="row">Code Llama</th><td>2.74</td><td>2.55</td><td>2.71</td></tr>
      <tr><th scope="row">YaRN ×16，400 步</th><td>2.65</td><td>2.42</td><td>超过 10</td></tr>
      <tr><th scope="row">YaRN ×32，再训 200 步</th><td>2.70</td><td>2.45</td><td>2.37</td></tr>
    </tbody>
  </table>
</div>

64K 时 ×16 仍略好，128K 时却明显变差。若大多数请求都远短于上限，只看最后一列便会错过常用长度的小幅损失。

### 找回一个口令和预测整篇文章是两项测试

表 9 把指定口令藏进不同长度的输入，再要求模型复述。先找准确率达到 80% 的最长受测长度，再把不超过该长度的各档准确率取平均。因此末列的 99.4% 不能单独当成 128K 那一档的命中率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9 · 口令检索，训练长度与评测长度分别列出">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2309.00071v3#page=19">表 9 · 口令检索，训练长度与评测长度分别列出 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">训练长度</th><th scope="col">最长达标长度</th><th scope="col">跨长度平均准确率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">7B Code Llama</th><td>16K</td><td>112K</td><td>94.3%</td></tr>
      <tr><th scope="row">7B YaRN ×16</th><td>64K</td><td>64K</td><td>96.3%</td></tr>
      <tr><th scope="row">7B YaRN ×32</th><td>64K</td><td>128K</td><td>99.4%</td></tr>
      <tr><th scope="row">13B Code Llama</th><td>16K</td><td>128K</td><td>99.4%</td></tr>
      <tr><th scope="row">13B YaRN ×32</th><td>64K</td><td>128K</td><td>99.4%</td></tr>
    </tbody>
  </table>
</div>

两款 13B 模型的后两列完全相同，检索任务已经很难把它们拉开。反过来，7B 的两行 YaRN 平均值覆盖的长度集合不同，直接相减得不到在同样长度上的提升。若部署时最关心 64K 附近的少量长文，需要取同一档、同一批口令位置重新比较。

这组对照既改变倍率也增加训练步数，能说明训练范围与外推风险，不能把全部变化归给单一频段策略。困惑度对高频局部词很敏感，一份合同只要漏读一次例外条款就可能答错，整篇困惑度却几乎不变。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定微调数据和词元数，单独关闭温度校正，再同时报告远距检索率与相邻词预测损失。</p>

## Qwen 的使用边界

Qwen2 与 Qwen2.5 把调整基频的长文本训练和推理期 YaRN、DCA 组合用于不同阶段。Qwen2.5 表 17 的开关实验测量两项外推技术的联合收益。若要给 YaRN 单独归因，应在同一检查点对两项技术分别开关，交叉比较短句困惑度、远距离检索和多证据推理。

---

论文原文 · [arXiv 2309.00071v3](https://arxiv.org/pdf/2309.00071v3)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }})
