---
layout: post
title: "DeepStack｜视觉细节能否沿网络深度传递？"
description: "比较多尺度输入和多层 ViT 特征，解释保留序列长度时付出的额外成本。"
topic: Vision-Language
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/vision-language/deepstack/
---

<div id="study" class="reading-point"></div>

## 一张图有多少位置可以交给语言模型

假设高分辨率页面被编码成四组空间对齐的视觉特征。如果把四组全部连接到文本前面，语言模型每层都要处理更长的序列。若先平均到一组，一条很细的虚线可能在第一次融合时就被抹掉。DeepStack 选择让不同深度的层陆续接收这些信息。

<div id="mechanism" class="reading-point"></div>

## 特征怎样在相同位置上汇合

{% include paper-figure.html id="deepstack-fig-2" %}

原论文研究两处注入位置。DeepStack-L 把新特征加到语言模型视觉位置的隐藏状态，DeepStack-V 则在视觉编码器内部继续注入。前者便于直接影响语言层，后者更早改变视觉表示。两种方式都依赖位置对应，错位相加会把不同区域的特征混到一起。

将细网格按行列余数拆成四组，每一组都覆盖整张图。给每组单独做投影后，语言层在原来的一段视觉位置上接收新特征。拿连续四个大区块替代这种分组，会改变同一序号指向的空间区域。原文图 2 右侧几种变体就在改变这种对应关系。

以扫描件的一行小字为例，粗网格只能指出所在行，细网格保留字形。把局部特征叠入更深的层之前，需要让两组位置仍指向同一区域。如果在一维序列上随意切成等长段，栏末和下一栏开头可能被当成同一个位置。注入几层和怎样分配补丁是两个独立变量。

<div id="comparison" class="reading-point"></div>

## 为什么实验表里要分开数两种 token

原论文的部分 672 分辨率配置处理 2,880 个视觉 token，传入语言序列的长度保持 576。若只列后者，看不见视觉侧额外工作。比较时应同时列出视觉输入、语言序列、投影计算和峰值内存。相同语言长度下比较质量，才能回答沿深度引入信息是否有价值。

表 6 的 Dummy 组重复注入已有特征，检验收益会不会只来自多次相加。表 7 的拼接组则保留完整长序列，检验缩短语言输入的代价。下面把两表共有的设置放在一起。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6、7 · 位置数为语言侧图像序列长度，问答得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2406.04334v1#page=10">表 6、7 · 位置数为语言侧图像序列长度，问答得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">输入方案</th><th scope="col">位置数</th><th scope="col">DocVQA</th><th scope="col">ChartQA</th><th scope="col">七项均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通输入</th><td>576</td><td>31.7</td><td>15.8</td><td>49.1</td></tr>
      <tr><th scope="row">重复注入</th><td>576</td><td>31.2</td><td>15.4</td><td>49.1</td></tr>
      <tr><th scope="row">通道拼接</th><td>576</td><td>35.9</td><td>16.4</td><td>49.4</td></tr>
      <tr><th scope="row">全图与细节序列拼接</th><td>2,880</td><td>43.3</td><td>16.7</td><td>51.0</td></tr>
      <tr><th scope="row">DeepStack</th><td>576</td><td>38.7</td><td>17.2</td><td>51.1</td></tr>
    </tbody>
  </table>
</div>

DocVQA 测文档读数，ChartQA 还要求理解图表关系。与重复注入相比，DeepStack 多得 7.5 和 1.8 分，支持新信息有用。与 2,880 位置的拼接相比，文档问答落后 4.6 分，图表却领先 0.5 分。

### 哪一种接口更受益于视觉编码器微调

表 8 给出两次开关。先在同一种连接方式下比较冻结与更新视觉编码器，再比较两种连接方式下的变化。DocVQA 要从文档中找到答案，按标准化编辑相似度计分。ChartQA 答图表问题，数值题允许一定相对误差。两项并不共享完全相同的评分规则。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · 微调视觉编码器，七项均分照录 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2406.04334v1#page=11">表 8 · 微调视觉编码器，七项均分照录 ↑ ↗</a></caption>
    <thead><tr><th scope="col">连接方式</th><th scope="col">视觉编码器</th><th scope="col">DocVQA</th><th scope="col">ChartQA</th><th scope="col">七项均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">普通</th><td>冻结</td><td>31.7</td><td>15.8</td><td>49.1</td></tr>
      <tr><th scope="row">普通</th><td>更新</td><td>27.5</td><td>15.3</td><td>48.5</td></tr>
      <tr><th scope="row">DeepStack</th><td>冻结</td><td>38.7</td><td>17.2</td><td>51.1</td></tr>
      <tr><th scope="row">DeepStack</th><td>更新</td><td>41.2</td><td>18.9</td><td>52.4</td></tr>
    </tbody>
  </table>
</div>

DocVQA 上，普通连接更新后低 4.2，DeepStack 更新后高 2.5。两次变化相差 6.7 分。这样比较排除了“只要更新视觉塔就会涨分”的简单解释。是否因为深层注入提供了更直接的监督路径，还需要看各层梯度，或只切断一条注入路径做对照。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　语言位置只剩五分之一，端到端耗时也会如此吗？固定图片与输出长度，将视觉编码、预填充和解码分别计时。</p>

## Qwen3-VL 采用了不同的特征来源

原论文侧重多尺度输入。Qwen3-VL 选取同一个 ViT 的三个深度，将投影特征加到语言模型前三层。其报告表 12 固定内部主干和预训练量后，ChartQA 增加 1.8 分。若要判断收益来自不同深度还是重复注入，可用同一层特征经过三套投影作为对照，并保持总参数量一致。

---

论文原文 · [arXiv 2406.04334v1](https://arxiv.org/pdf/2406.04334v1)

相关报告 · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }})
