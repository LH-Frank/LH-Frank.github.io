---
layout: page
title: "Qwen2.5｜18T 语料怎么选，DPO 和 GRPO 怎么分工"
permalink: /technical-reports/qwen2-5/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2412.15115v2](https://arxiv.org/pdf/2412.15115v2)

<div id="study" class="reading-point"></div>

Qwen2 放宽过滤阈值曾经收效有限。Qwen2.5 用了更多数据，但理解这次扩展需要追踪三个决定：哪些材料能进训练集，哪些回答适合提前判分，哪些问题值得让当前模型反复尝试。

<div id="mechanism" class="reading-point"></div>

## 用上一代模型重排语料

第 3.1 节描述了 Qwen2-Instruct 的两种职责。先评估单条内容质量，再按领域分类，对重复度高的网页类别降采样，补足科技与研究资料。与此同时，训练集吸收 Math 和 Coder 分支的数据，由通用和数学模型合成部分样本，再用不同奖励模型过滤。

这解释了为什么 7T 与 18T 不能直接拿来拟合规模规律。若要分开数量和选择效应，需要同一批原始材料、相同训练 token 数，分别只启用质量筛选、领域重采样和合成数据。尤其要检查低资源语言是否被强势语言的评分偏好误删。

## 规模实验想预测什么

第 3.2 节在 44M 到 14B 的稠密模型，以及激活参数 44M 到 1B 的 MoE 上试验，数据量覆盖 0.8B 到 600B token。先估计不同模型规模与训练量对应的学习率、批量，再预测最终损失。这样做避免把某种架构没调好的超参数误认成架构缺陷。将小规模拟合推到最终模型时仍存在外推误差。

## 同一个问题可以贡献两类训练信号

假设有道编程题，八个答案中三个通过全部测试。离线流程可以先用测试构造正负对。在线流程还可以观察这一轮不同答案的相对表现，优先训练当前模型已有部分成功、仍有改进空间的问题。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.1–4.3 节 · 三个阶段可获得的数据和反馈">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2412.15115v2#page=5">第 4.1–4.3 节 · 三个阶段可获得的数据和反馈 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">报告披露的设计</th><th scope="col">主要作用</th></tr></thead>
    <tbody>
      <tr><th scope="row">SFT</th><td>超过百万样本</td><td>给出任务和回答示范</td></tr>
      <tr><th scope="row">离线 DPO</th><td>约 15 万对，训练一轮</td><td>利用可预先复核的对错</td></tr>
      <tr><th scope="row">在线 GRPO</th><td>每题采样 8 个回答，评分方差较高的问题优先</td><td>从当前策略的组内差异学习</td></tr>
    </tbody>
  </table>
</div>

高方差也可能来自奖励模型不稳定。若同一答案再次评分就大幅变化，优先采样这道题会放大噪声。复评分歧和组内回答差异应分开观察。

### 远处的词元怎样进入注意力

报告第 3.3 节说明长上下文推理使用了两种位置处理。先沿 [DCA 论文笔记]({{ '/blogs/long-context/dual-chunk-attention/' | relative_url }}) 的位置矩阵看计算范围。块内保持原来的相对位置，相邻块要保持跨边界的连续性，较早的历史映射到模型熟悉的范围内。YaRN 再按频段调整旋转位置编码。

{% include paper-figure.html id="dual-chunk-attention-fig-2" caption="这是 DCA 方法论文的原图。三块颜色表示三种位置分配规则，无法从图中读出 Qwen2.5 实际使用的块大小。" %}

<div id="comparison" class="reading-point"></div>

## Turbo 的长度配置不能套到全部型号

普通型号末期训到 32K，Turbo 逐步训到 256K，后者每档混入 60% 较短序列。先看报告中的单条口令取回，再看多段干扰下的问答。

{% include paper-figure.html id="qwen2-5-fig-2" %}

单条口令有明确的匹配目标，热图可以检查模型有没有漏掉特定深度。LV-Eval 还需要从长材料里辨别相关信息并回答。表 17 对同一 Instruct 模型开关 YaRN 和 DCA，32K 以内两种设置行为相同。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 17 · LV-Eval，单元格为关闭 → 开启联合外推，分数越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2412.15115v2#page=17">表 17 · LV-Eval，单元格为关闭 → 开启联合外推，分数越高越好 ↗</a></caption>
    <thead><tr><th scope="col">规模</th><th scope="col">32K</th><th scope="col">64K</th><th scope="col">128K</th><th scope="col">128K 增量</th></tr></thead>
    <tbody>
      <tr><th scope="row">7B</th><td>49.7 → 49.7</td><td>33.1 → 48.0</td><td>13.6 → 41.1</td><td>+27.5</td></tr>
      <tr><th scope="row">14B</th><td>50.8 → 50.8</td><td>37.0 → 46.8</td><td>18.4 → 43.6</td><td>+25.2</td></tr>
      <tr><th scope="row">32B</th><td>53.6 → 53.6</td><td>40.1 → 48.8</td><td>20.5 → 45.3</td><td>+24.8</td></tr>
      <tr><th scope="row">72B</th><td>57.5 → 57.5</td><td>47.4 → 53.9</td><td>27.0 → 50.9</td><td>+23.9</td></tr>
    </tbody>
  </table>
</div>

关闭外推的 72B 在 128K 仍低于开启外推的 7B。即使开启，7B 从 32K 到 128K 也低了 8.6 分。位置处理解决了一部分距离问题，剩余差距还可能来自干扰数量或长短题的构成。

### 首个词元要等多久

模型有能力表示远处的词元，仍可能因预填充太慢而难用。报告另用基于 MInference 的稀疏路径减少要算的注意力位置。它和上面的联合外推解决不同问题，图 3 比的是这条路径与全注意力的耗时。

{% include paper-figure.html id="qwen2-5-fig-3" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 3 · 全注意力首词时间除以报告方案首词时间，倍数越高越快">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2412.15115v2#page=18">图 3 · 全注意力首词时间除以报告方案首词时间，倍数越高越快 ↗</a></caption>
    <thead><tr><th scope="col">模型与设备</th><th scope="col">200K</th><th scope="col">600K</th><th scope="col">1M</th></tr></thead>
    <tbody>
      <tr><th scope="row">Turbo · H20</th><td>1.7×</td><td>3.1×</td><td>4.3×</td></tr>
      <tr><th scope="row">Turbo · A100</th><td>1.4×</td><td>2.4×</td><td>3.2×</td></tr>
      <tr><th scope="row">7B · H20</th><td>2.3×</td><td>4.1×</td><td>5.6×</td></tr>
      <tr><th scope="row">7B · A100</th><td>1.7×</td><td>2.9×</td><td>4.0×</td></tr>
    </tbody>
  </table>
</div>

TTFT 计入处理输入和产生第一个词元的时间。固定模型和设备后，四条曲线的加速比都随上下文变长而提高。7B 在 H20 上的倍数更大，并不表示其绝对等待一定更短，两张图的全注意力基线耗时不同。图 3 在 1M 测了运行速度，表 17 并未为 7B 提供同长度的正确率。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　将同一证据放在开头、中间与结尾，保持问题和干扰项一致。匹配位置分布后，128K 还落后多少？</p>

## 相关论文笔记

[Chinchilla]({{ '/blogs/pre-training/chinchilla/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }}) · [DeepSeekMath]({{ '/blogs/alignment/deepseekmath/' | relative_url }}) · [Online Merging Optimizers]({{ '/blogs/alignment/online-merging-optimizers/' | relative_url }}) · [YaRN]({{ '/blogs/long-context/yarn/' | relative_url }}) · [Dual Chunk Attention]({{ '/blogs/long-context/dual-chunk-attention/' | relative_url }}) · [DoReMi]({{ '/blogs/pre-training/doremi/' | relative_url }})

同系列阅读 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }})

</div>
