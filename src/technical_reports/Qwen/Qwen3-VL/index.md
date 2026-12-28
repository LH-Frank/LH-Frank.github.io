---
layout: page
title: "Qwen3-VL｜DeepStack 传递了哪些图表细节？"
permalink: /technical-reports/qwen3-vl/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2511.21631v2](https://arxiv.org/pdf/2511.21631v2)

<div id="study" class="reading-point"></div>

给模型一张双轴折线图，答错增长率可能有三条路径。看漏小数点，读错左右坐标轴，或取数正确却套错公式。Qwen3-VL 的视觉编码器、跨层注入和推理训练分别可能影响不同环节。最干净的证据来自固定主干与训练量的 DeepStack 消融。

<div id="mechanism" class="reading-point"></div>

## 视觉信息在哪里进入语言模型

{% include paper-figure.html id="qwen3-vl-fig-1" %}

视觉侧以 SigLIP 2 为起点，适配动态分辨率。除了送入常规视觉序列，还从视觉 Transformer 的三个深度提取特征，经各自的合并模块投影后，加到语言模型前三层里对应的视觉位置。原始 DeepStack 论文堆叠多尺度输入，这里改用同一编码器的中间层。额外路径没有按三倍拉长语言序列，但需要保存中间激活和计算投影。

以一张有多条同色折线的图为例。合并模块需要把视觉层的输出压到语言侧的宽度和位置数量，注入时还要与原图的空间索引对齐。如果读取的中间特征正确、加回的位置错误，数字本身可能读对，系列名却会配错。因此只统计最终问答分数，无法判断误差出在下采样、投影还是后续配对。

<div id="comparison" class="reading-point"></div>

## 读表 12 要先确认实验模型

作者使用内部 15B-A2B 主干，各预训练 200B token，直接评估验证集，尚未做后训练。这个设置减少了指令数据、RL 和解码习惯对比较的影响。

图表问答 [ChartQA](https://aclanthology.org/2022.findings-acl.177.pdf#page=7) 对数值允许小幅相对误差。[InfoVQA 与 DocVQA](https://arxiv.org/pdf/2104.12756#page=10) 关注回答字符串与参考答案的接近程度，TVQA 需要结合视频回答选择题。全表均分只能描述这批任务的平均变化。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 12 · 开启 DeepStack 前后的任务得分及复算差值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2511.21631v2#page=24">表 12 · 开启 DeepStack 前后的任务得分及复算差值 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">基线</th><th scope="col">加入 DeepStack</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">全表均分</th><td>74.7</td><td>76.0</td><td>+1.3</td></tr>
      <tr><th scope="row">ChartQA</th><td>81.5</td><td>83.3</td><td>+1.8</td></tr>
      <tr><th scope="row">InfoVQA</th><td>71.9</td><td>74.2</td><td>+2.3</td></tr>
      <tr><th scope="row">DocVQA</th><td>89.5</td><td>91.1</td><td>+1.6</td></tr>
      <tr><th scope="row">TVQA</th><td>80.6</td><td>80.5</td><td>−0.1</td></tr>
    </tbody>
  </table>
</div>

只取 ChartQA、InfoVQA、DocVQA 等权平均，增量为 (1.8 + 2.3 + 1.6) / 3 = 1.90 分。原表 11 项的均分差为 1.3，TVQA 还低 0.1 分。前一个数刻画本文关心的静态问答子集，不能代表视频中小字的识别率，也不能预测所有发布尺寸的收益。

要区分视觉读取与后续推理，可以把同一问题配成原图和人工转录表两版，分别比较开关 DeepStack 的差距。

## 视频位置和训练课程一起变了

交错式 M-RoPE 让时间、高度、宽度都覆盖不同频段。视频片段前再加可读的时间戳，避免长时间跨度直接变成稀疏的大位置编号。前者决定相对位置怎样影响注意力，后者提供可直接引用的时刻，代价是占用额外上下文。

### 发布模型多想一会儿，还能继续提高读图成绩吗

表 3 给出了同规模的 Thinking 与 Instruct 版本。把规模固定在 30B-A3B 或 32B，可以查出模式间的差距是否在两种架构上同向。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 每格依次为 Instruct → Thinking，OCRBench 为累计分，其余列为原报告任务分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2511.21631v2#page=16">表 3 · 每格依次为 Instruct → Thinking，OCRBench 为累计分，其余列为原报告任务分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">30B-A3B</th><th scope="col">32B</th></tr></thead>
    <tbody>
      <tr><th scope="row">MathVista mini</th><td>80.1 → 81.9</td><td>83.8 → 85.9</td></tr>
      <tr><th scope="row">ChartQA</th><td>86.8 → 89.4</td><td>88.5 → 89.0</td></tr>
      <tr><th scope="row">DocVQA</th><td>95.0 → 95.5</td><td>96.9 → 96.1</td></tr>
      <tr><th scope="row">OCRBench</th><td>903 → 839</td><td>895 → 855</td></tr>
      <tr><th scope="row">Video-MME 无字幕</th><td>74.5 → 73.3</td><td>76.6 → 77.3</td></tr>
    </tbody>
  </table>
</div>

MathVista 的数学推理和 ChartQA 都提高，OCRBench 却分别下降 64 和 40 分。检查原样输出与提取后的短答案能区分格式损失和内容损失。两种发布版本还涉及后训练差异，这组对照无法替代前面只开关视觉注入路径的消融。

### 回到训练课程

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · Qwen3-VL 的训练课程">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2511.21631v2#page=4">表 1 · Qwen3-VL 的训练课程 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">可训练参数</th><th scope="col">训练 token</th><th scope="col">序列长度</th></tr></thead>
    <tbody>
      <tr><th scope="row">S0 图文对齐</th><td>仅合并模块</td><td>67B</td><td>8,192</td></tr>
      <tr><th scope="row">S1 混合预训练</th><td>全部</td><td>约 1T</td><td>8,192</td></tr>
      <tr><th scope="row">S2 长上下文</th><td>全部</td><td>约 1T</td><td>32,768</td></tr>
      <tr><th scope="row">S3 超长适配</th><td>全部</td><td>100B</td><td>262,144</td></tr>
    </tbody>
  </table>
</div>

后训练包含指令学习、强到弱蒸馏与强化学习。若想判断时间戳有多少帮助，应固定视频采样和训练长度，再比较准确时间、移除时间与打乱时间三种输入，尤其关注需要计算间隔的题。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　以同一段视频做静帧文字题和跨帧关系题，保持采样帧完全一致，区分视觉细节改善与时间建模收益。</p>

## 强化学习为什么剔除两端的题

第 4.4.1 节先用早期 235B-A22B 检查点为每道多模态题采样 16 次，排除全部答错的题。经数据源筛选后约有三万道文本和多模态题。训练各尺寸时再分别采样，去掉通过率超过 90% 的简单题。前一次筛查可学性，后一次按具体模型调整难度。报告采用 SAPO 更新策略。

如果图表里存在模糊刻度，强模型也可能反复读错。过滤能让奖励更容易区分候选，却可能系统性排除最难辨认的图。因此测试集应保留低清晰度、双轴和遮挡样本，单独观察这种筛选对困难输入的影响。

## 相关论文笔记

[DeepStack]({{ '/blogs/vision-language/deepstack/' | relative_url }}) · [SigLIP 2]({{ '/blogs/vision-language/siglip-2/' | relative_url }}) · [RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }}) · [Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [Soft Adaptive Policy Optimization]({{ '/blogs/alignment/soft-adaptive-policy-optimization/' | relative_url }})

同系列阅读 · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
