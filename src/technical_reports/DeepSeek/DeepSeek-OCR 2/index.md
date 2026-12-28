---
layout: page
title: "技术报告 DeepSeek|DeepSeek-OCR 2: Visual Causal Flow"
description: "补录 2026 年 1 月报告。对照九类文档的顺序与文字误差，核查新编码器、采样变化和线上重复率。"
model: DeepSeek
lang: zh-CN
date: 2026-12-20 00:00:00 +0800
permalink: /technical-reports/deepseek-ocr-2/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Haoran Wei、Yaofeng Sun、Yukun Li · DeepSeek-AI · [arXiv 2601.20552v1](https://arxiv.org/abs/2601.20552) · [报告原文](https://arxiv.org/pdf/2601.20552) · 2026-01-28 提交，2026-12-20 补录

<div id="study" class="reading-point"></div>

读一张报纸，先从左栏跳到右栏，漏掉左下角两段，这是顺序错了。沿着正确的栏往下读，把「1.8」抄成「7.8」，这是字错了。给模型更多阅读顺序的训练信号，两种错误会一起减少吗？

DeepSeek-OCR 2 的表 3 给出了一个反例。**在报纸上，阅读顺序编辑距离从 0.217 降到 0.176，文本编辑距离却从 0.131 升到 0.139。** 同样的分歧也出现在书籍上。只看总分，会错过这两类页面。

<div id="mechanism" class="reading-point"></div>

## 图像已经压缩过了，为什么还加一串查询

初代按空间位置排列视觉特征。假定一页只有左右两栏，各有上下两段。把每行的特征依次摊平，会先碰到两栏的上半段。人读一篇跨栏文章，通常先读完左栏。初代的全局注意力可以使用跨行信息，但传给解码器的输出位置仍然沿用图像网格。

{% include paper-figure.html id="deepseek-ocr-2-fig-3" %}

二代保留 SAM 和卷积，把后面的 CLIP 换成以 Qwen2-0.5B 为起点的网络。它把一组可学习的查询放在每幅图的特征之后。第一个查询能看整幅图，后面的查询还能看到前面的查询。只有查询的输出进入语言解码器。这使模型有机会把空间上不相邻的内容写进相邻位置。

{% include paper-figure.html id="deepseek-ocr-2-fig-5" %}

这里没有显式预测「左上、左下、右上、右下」的排列。每个查询都可能混合多个区域的信息。论文用最终转写顺序评价效果，无法据此给某个查询指定固定的栏位。[DeepEncoder V2 的掩码与训练](/blogs/vision-language/deepencoder-v2/)按官方实现追踪了一个含两张局部图的例子。

<div id="comparison" class="reading-point"></div>

## 先在同一版基准里比较

作者在 OmniDocBench v1.5 上比较两代模型，覆盖中英文共 1,355 页。[初代报告](/technical-reports/deepseek-ocr/)的表 3 给出按语言划分的编辑距离。这里采用二代报告表 1 和表 2 里的两行重测结果，避免跨版本拼表。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1、2 · OmniDocBench v1.5，两代系统的视觉预算与解析质量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.20552v1#page=9">表 1、2 · OmniDocBench v1.5，两代系统的视觉预算与解析质量 ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">初代，至多 9 张局部图</th><th scope="col">二代，至多 6 张局部图</th></tr></thead>
    <tbody>
      <tr><th scope="row">每页最多视觉词元</th><td>1,156</td><td>1,120</td></tr>
      <tr><th scope="row">综合得分 ↑</th><td>87.36</td><td>91.09</td></tr>
      <tr><th scope="row">公式 CDM ↑</th><td>84.14</td><td>90.31</td></tr>
      <tr><th scope="row">表格 TEDS ↑</th><td>85.25</td><td>87.75</td></tr>
      <tr><th scope="row">文本编辑距离 ↓</th><td>0.073</td><td>0.048</td></tr>
      <tr><th scope="row">阅读顺序编辑距离 ↓</th><td>0.085</td><td>0.057</td></tr>
      <tr><th scope="row">总体编辑距离 ↓</th><td>0.129</td><td>0.100</td></tr>
    </tbody>
  </table>
</div>

综合得分提高 **3.73 分**。顺序编辑距离少了 0.028，相对下降约 32.9%。表 1 最后一列表头印成了向上箭头，但该表差值行、正文第 5.1 节以及表 2、表 3 一致把下降视为改善。这里按编辑距离越小越好解读。表 2 另算的总体编辑距离也不能简单拿 100 减综合得分来替代。

### 顺序读得更准，能让综合分多多少

[OmniDocBench v1.5 的端到端计分说明](https://github.com/opendatalab/OmniDocBench/tree/v1_5#end-to-end-evaluation)把三项分数做等权平均。第一项用 100 乘以一减文本编辑距离，另两项分别是公式识别的 CDM 和表格的树编辑距离相似度 TEDS。**阅读顺序编辑距离单独报告，不直接进入综合分。**

<div class="evidence-scroll" role="region" tabindex="0" aria-label="按报告表 1 的显示值复算 · 各项贡献为本项分差除以 3">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.20552v1#page=9">按报告表 1 的显示值复算 · 各项贡献为本项分差除以 3 ↗</a></caption>
    <thead><tr><th scope="col">计分项</th><th scope="col">初代</th><th scope="col">二代</th><th scope="col">贡献（分）</th></tr></thead>
    <tbody>
      <tr><th scope="row">文本</th><td>92.70</td><td>95.20</td><td>约 +0.83</td></tr>
      <tr><th scope="row">公式</th><td>84.14</td><td>90.31</td><td>约 +2.06</td></tr>
      <tr><th scope="row">表格</th><td>85.25</td><td>87.75</td><td>约 +0.83</td></tr>
    </tbody>
  </table>
</div>

先加再除，得到两代约 87.363 和 91.087。报告把两代各自取两位小数再相减得到 3.73，直接用分项差计算约为 3.72。公式一项约占分项总增益的 55%。这个拆分解释了计分方式，不能证明查询模块主要改善了公式。若只把内容相同的段落排对顺序，三项输入分数都没变，综合分也不会变化。

另一个需要核对的数字来自[基准维护方的 v1.5 结果表](https://github.com/opendatalab/OmniDocBench/tree/v1_5#end-to-end-evaluation)。其中 DeepSeek-OCR-2 一行是文本距离 0.049、公式 86.85、表格 85.60，按同一公式得到 89.17。这比报告表 1 低 1.92 分。没有两次推理输出、切图参数和匹配日志，无法把差异归给某个实现细节。上面比较两代时统一采用同一份报告中的行。

## 哪些页面还需要人工核对

下表摘出表 3 里四种不同的变化。每格从初代读到二代，两个指标都是编辑距离。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · OmniDocBench 编辑距离 ↓，按初代 → 二代列示。括号内为二代减初代">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.20552v1#page=10">表 3 · OmniDocBench 编辑距离 ↓，按初代 → 二代列示。括号内为二代减初代 ↗</a></caption>
    <thead><tr><th scope="col">文档</th><th scope="col">文字距离</th><th scope="col">顺序距离</th></tr></thead>
    <tbody>
      <tr><th scope="row">彩色教科书</th><td>0.130 → 0.053（−0.077）</td><td>0.125 → 0.066（−0.059）</td></tr>
      <tr><th scope="row">杂志</th><td>0.049 → 0.026（−0.023）</td><td>0.101 → 0.100（−0.001）</td></tr>
      <tr><th scope="row">书籍</th><td>0.022 → 0.033（+0.011）</td><td>0.040 → 0.027（−0.013）</td></tr>
      <tr><th scope="row">报纸</th><td>0.131 → 0.139（+0.008）</td><td>0.217 → 0.176（−0.041）</td></tr>
    </tbody>
  </table>
</div>

报纸最值得单看。顺序距离改善 0.041，文字却退化 0.008。杂志的主要收益恰好在文字一列。若用一项合计分排下一轮修复优先级，两个问题就会混在一起。

逐列核对全部九类，顺序距离九类都下降，文字距离七类下降。杂志的顺序只差 0.001。报告没有给出各类的逐页配对差值或置信区间，不能把每一处小数变化都视作稳定收益。

作者提到两项潜在原因，报纸训练样本约 25 万，视觉预算上限也较低。值得注意的是，局部图从每张 640 × 640 改成了 768 × 768，所以少切三张图并不等于少看三分之一的像素。仅算局部位置的上限，两代分别是 9 × 100 = 900 和 6 × 144 = 864。切片边界、缩放比例和整页密度仍可能影响结果。

## 线上日志能补充什么

第 5.3 节面对的是没有逐页真值的输入。开发者仍能统计模型是否重复输出内容，因此作者用重复率观察上线后的异常。它与前面按标准答案计算的编辑距离有不同的分母。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 生产环境重复率 ↓，末列为初代减二代">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.20552v1#page=11">表 4 · 生产环境重复率 ↓，末列为初代减二代 ↗</a></caption>
    <thead><tr><th scope="col">来源</th><th scope="col">初代</th><th scope="col">二代</th><th scope="col">减少（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">用户上传图片</th><td>6.25%</td><td>4.17%</td><td>2.08</td></tr>
      <tr><th scope="row">预训练 PDF</th><td>3.69%</td><td>2.88%</td><td>0.81</td></tr>
    </tbody>
  </table>
</div>

重复段落减少对检索有用，漏掉一段也可能让重复率降低。部署验收还应抽查跨栏段落是否齐全、关键数字是否逐位一致。本文核对了报告和公开实现，未接触生产请求或重跑训练。

<div id="open-question" class="reading-point"></div>

## 怎样判断改进来自哪里

二代同时改了训练配方。初代的 OCR 数据占 70%，二代报告给出 80%。二代还在 OCR 1.0 中按文字、公式、表格 3∶1∶1 采样，合并部分语义相近的版面标签。新的训练分三个阶段，最后一阶段冻结整个编码器，单独优化语言解码器。解码器架构沿用初代，权重仍会更新。

因此表 1 支持的是整套系统的变化。若要验证因果掩码本身能带来多少收益，我会固定切片、初始化、训练数据顺序和更新步数，在查询数量相同的条件下，只切换查询间的双向与因果注意力。对同一页再分别比较整页和人工裁好的单栏。若差距只在整页上出现，跨区域组织信息的解释才更有说服力。这组对照尚未执行。

</div>
