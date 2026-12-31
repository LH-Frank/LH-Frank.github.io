---
layout: post
title: "技术报告 Evaluation|MagicBrush: A Manually Annotated Dataset for Instruction-Guided Image Editing"
description: "从 5,313 个会话还原 10,388 条监督，复核单轮、多轮和人评的分母，解释微调后的收益与遗留误差。"
archive_title: "MagicBrush｜第三次编辑究竟接着谁的图做？"
topic: Evaluation
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/evaluation/magicbrush/
---

Kai Zhang 等 · [NeurIPS 2023 Datasets and Benchmarks](https://papers.neurips.cc/paper_files/paper/2023/hash/64008fa30cba9b4d1ab1bd3bd3d57d61-Abstract-Datasets_and_Benchmarks.html) · [会议版 PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/64008fa30cba9b4d1ab1bd3bd3d57d61-Paper-Datasets_and_Benchmarks.pdf) · [项目](https://osu-nlp-group.github.io/MagicBrush/) · [数据集](https://huggingface.co/datasets/osunlp/MagicBrush)

## Summary

第一步让球员显得生气，第二步换上晚礼服，第三步把网球拍改成棒球棒。如果第二步就把球拍删了，第三步的模型还有机会改对吗？MagicBrush 给出两套输入。一套每次都从人工选好的上一轮继续，另一套让模型接着自己的结果画。两套分数的差距里还有一个容易忽略的变化，**每个会话在平均值中的权重也变了。**

## 领域问题

这篇 NeurIPS 2023 数据集与基准论文提供真实输入照片和人工核查的编辑序列。选择它作社区代表作，是因为它还提供了对 InstructPix2Pix 的后续对照。[公开数据集元数据](https://huggingface.co/api/datasets/osunlp/MagicBrush)在 2026 年 12 月 31 日返回的 downloads 为 28,642，属于动态平台计数。论文的测试会话最长三轮，对百轮编辑只能提供评测设计参考。

<div id="study" class="reading-point"></div>

## 研究动机

只收集“原图、指令、最终图”，无法判断是哪一步把关键物体丢掉的。保留每轮目标图既提供额外监督，也允许把历史错误清零，观察当前一轮本身的难度。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="magicbrush-fig-2" %}

**构造监督。** 从 MS COCO 照片出发，19 位通过筛选的标注员给出编辑要求、局部描述和区域，反复调整掩码及提示，选择 DALL·E 2 合成的目标图。每步成本约 1 美元，含平台费用。这里的真实指起始照片真实，目标图有人为选择和生成器偏好。独立质量抽检覆盖随机抽取的 500 轮，每位评审看 100 轮。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 3b · 按会话长度核对划分。最后一列是编辑轮次，不是图片张数">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/64008fa30cba9b4d1ab1bd3bd3d57d61-Paper-Datasets_and_Benchmarks.pdf#page=5">图 3b · 按会话长度核对划分。最后一列是编辑轮次，不是图片张数 ↗</a></caption>
    <thead><tr><th scope="col">划分</th><th scope="col">一轮会话</th><th scope="col">两轮会话</th><th scope="col">三轮会话</th><th scope="col">会话数</th><th scope="col">编辑轮次</th></tr></thead>
    <tbody>
      <tr><th scope="row">训练</th><td>1,789</td><td>1,151</td><td>1,572</td><td>4,512</td><td>8,807</td></tr>
      <tr><th scope="row">开发</th><td>100</td><td>70</td><td>96</td><td>266</td><td>528</td></tr>
      <tr><th scope="row">测试</th><td>216</td><td>120</td><td>199</td><td>535</td><td>1,053</td></tr>
      <tr><th scope="row">合计</th><td>2,105</td><td>1,341</td><td>1,867</td><td>5,313</td><td>10,388</td></tr>
    </tbody>
  </table>
</div>

**继续训练。** 附录 C.3 从已有 InstructPix2Pix 权重出发，用 2 张 40 GB A100、256 × 256 图像、总批量 64 继续训练 168 轮。保留了[原模型的图像拼接与文字条件](/blogs/computer-vision/instructpix2pix/)。直接比较前后权重可以判断这次继续训练的合并收益，无法分离数据质量与额外步数。

**两条评测路径。** 按第 3.1 节，单轮逐步给真值输入，测试集有 216 + 2 × 120 + 3 × 199 = 1,053 对。递归评测只取每个会话的最终图，按全测试集算是 535 个终点，其中 216 个会话根本没有第二步。把表 2 的 Multi-turn 解读成纯第三轮表现，会把这 40.4% 的单轮会话也算进去。

{% include paper-figure.html id="magicbrush-fig-5" caption="图 5 的第三步要改球拍。沿各列向下看，保住球员、服装和球拍是三个彼此独立的要求。GLIDE 还有区域提示，不能直接归为同输入对照。" %}

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 节选 · 无掩码测试集。L1 为像素差，CLIP-I、DINO 对目标图，CLIP-T 对局部文本">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/64008fa30cba9b4d1ab1bd3bd3d57d61-Paper-Datasets_and_Benchmarks.pdf#page=7">表 2 节选 · 无掩码测试集。L1 为像素差，CLIP-I、DINO 对目标图，CLIP-T 对局部文本 ↗</a></caption>
    <thead><tr><th scope="col">输入方式与模型</th><th scope="col">L1 ↓</th><th scope="col">CLIP-I ↑</th><th scope="col">DINO ↑</th><th scope="col">CLIP-T ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">单轮 · 原版</th><td>0.1122</td><td>0.8524</td><td>0.7428</td><td>0.2764</td></tr>
      <tr><th scope="row">单轮 · 微调</th><td>0.0625</td><td>0.9332</td><td>0.8987</td><td>0.2781</td></tr>
      <tr><th scope="row">递归 · 原版</th><td>0.1584</td><td>0.7924</td><td>0.6177</td><td>0.2726</td></tr>
      <tr><th scope="row">递归 · 微调</th><td>0.0964</td><td>0.8924</td><td>0.8273</td><td>0.2754</td></tr>
      <tr><th scope="row">递归 · HIVE</th><td>0.1521</td><td>0.8004</td><td>0.6463</td><td>0.2673</td></tr>
      <tr><th scope="row">递归 · HIVE 微调</th><td>0.0966</td><td>0.8785</td><td>0.7891</td><td>0.2796</td></tr>
      <tr><th scope="row">递归 · Text2LIVE</th><td>0.0989</td><td>0.8795</td><td>0.7926</td><td>0.2716</td></tr>
      <tr><th scope="row">递归 · VQGAN-CLIP</th><td>0.2471</td><td>0.6606</td><td>0.4592</td><td>0.3845</td></tr>
    </tbody>
  </table>
</div>

前四行是 InstructPix2Pix。递归微调让 DINO 余弦提高 0.2096，CLIP-T 只提高 0.0028。HIVE 的同向变化说明另一种起点也能获益。VQGAN-CLIP 在推理时直接优化 CLIP 相关目标，局部描述匹配最好，像素差也最大。表 3 的有掩码方法只在区域内计算部分指标，不能把它们的 L1 并入此表。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 人评一对一，每行按微调版胜、对手胜、平局列出次数。两项分别投票">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/64008fa30cba9b4d1ab1bd3bd3d57d61-Paper-Datasets_and_Benchmarks.pdf#page=9">表 5 · 人评一对一，每行按微调版胜、对手胜、平局列出次数。两项分别投票 ↗</a></caption>
    <thead><tr><th scope="col">对手</th><th scope="col">指令一致性</th><th scope="col">图像质量</th></tr></thead>
    <tbody>
      <tr><th scope="row">原版，单轮</th><td>40 / 35 / 25</td><td>48 / 33 / 19</td></tr>
      <tr><th scope="row">Text2LIVE，单轮</th><td>68 / 4 / 28</td><td>61 / 19 / 20</td></tr>
      <tr><th scope="row">人工目标，第 1 轮</th><td>13 / 72 / 15</td><td>19 / 64 / 17</td></tr>
      <tr><th scope="row">人工目标，第 2 轮</th><td>13 / 80 / 7</td><td>19 / 60 / 21</td></tr>
      <tr><th scope="row">人工目标，第 3 轮</th><td>11 / 80 / 9</td><td>6 / 75 / 19</td></tr>
    </tbody>
  </table>
</div>

作者每项任务抽 100 个样例，分给 5 位评审。与原版比，指令一致性多赢 5 次，另有四分之一打平。与人工目标比，图像质量到第三轮只赢 6 次。这里对手变了，人评也没有报告逐会话配对误差，不能用 19 减 6 当作每条轨迹的退化量。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　仅用 199 个三轮会话，固定第三条指令和生成随机性。一组喂第二轮真值图，另一组喂模型第二轮图。逐会话记录球拍等必要对象是否仍存在，再对第三轮配对差做会话级重采样。这样两组分母相同。本次只复算划分与表中差值。</p>
