---
layout: post
title: "技术报告 Computer Vision|InstructPix2Pix: Learning to Follow Image Editing Instructions"
description: "从 700 条人工编辑到双条件引导，用图 8、图 10 区分改动强度与内容保留，再对照真实照片上的迁移结果。"
archive_title: "InstructPix2Pix｜改得像指令，还得像原图"
topic: Computer Vision
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/computer-vision/instructpix2pix/
---

Tim Brooks、Aleksander Holynski、Alexei A. Efros · [CVPR 2023 Highlight](https://www.instruct-pix2pix.timothybrooks.com/) · [作者版 v2，2023 年 1 月 18 日](https://arxiv.org/abs/2211.09800v2) · [原文 PDF](https://arxiv.org/pdf/2211.09800v2)

## Summary

把一匹马换成龙，模型可能交出一幅很好的龙图，却把原来的骑手和山坡一起换了。[CVPR 2023 Highlight](https://www.instruct-pix2pix.timothybrooks.com/) InstructPix2Pix 给出的做法是把这条约束放到训练和推理两端。合成训练图时先让场景对应起来，真正编辑时再分开调节图像与文字对结果的影响。

## 领域问题

文生图需要完整描述，编辑时人们常常只说差异。要求“换成龙”的人省略了骑手、背景、色调和视角，因为它们都在原图里。把指令直接当成目标图描述，模型就得猜这些信息。

<div id="study" class="reading-point"></div>

## 研究动机

收集同一时刻、同一构图而只差一个物体的真实照片很难。论文先用语言模型构造语义变化，再让扩散模型生成变化前后的成对画面。关键在于筛掉两种坏样本，一种几乎没改，另一种连不相关的内容都变了。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="instructpix2pix-fig-2" %}

**生成指令。** 作者选取 LAION-Aesthetics V2 6.5+ 中 700 条描述，人工写出修改指令与新描述，微调 GPT-3 一轮。给新的描述时，它一次输出指令和编辑后的描述。第 3.1.1 节留下 454,445 条文本样例。推理时用户不需要提供新描述。

**让两张图对齐。** 生成前后图时共享随机性，用 Prompt-to-Prompt 在前一部分去噪步共享交叉注意力权重。替换颜色可能适合长时间共享，改轮廓却需要更早分开。每对描述采样 100 对图，把共享比例从 0.1 至 0.9 均匀抽取，再按下表筛选。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录 A.2 · 生成训练对的三个筛选条件，余弦相似度越高越接近">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2211.09800v2#page=14">附录 A.2 · 生成训练对的三个筛选条件，余弦相似度越高越接近 ↗</a></caption>
    <thead><tr><th scope="col">条件</th><th scope="col">阈值</th><th scope="col">希望排除的失败</th></tr></thead>
    <tbody>
      <tr><th scope="row">图像与图像</th><td>0.75</td><td>整幅画换了场景</td></tr>
      <tr><th scope="row">图像与对应描述</th><td>0.2</td><td>生成内容偏离描述</td></tr>
      <tr><th scope="row">图像差向量与文本差向量</th><td>0.2</td><td>变化方向与指令无关</td></tr>
    </tbody>
  </table>
</div>

通过筛选后按第三项降序，每对描述最多保留 4 对图。这个条件允许一个描述留下多对，也可能全被过滤。文本样例数不能直接当作有效训练图对数。

**学习编辑。** 将目标图压成潜变量、加入噪声，再沿通道维拼接原图的干净潜变量。第一层卷积新增通道的权重从零开始，其余继承 Stable Diffusion 1.5 的 EMA 权重。文字指令进入文本条件路径。式 1 用预测噪声和实际噪声的平方差训练。附录 A.3 报告用 8 张 40 GB A100，以 256 × 256、全局批量 1,024 训练 10,000 步，耗时 25.5 小时。

**三次预测，两条引导方向。** 记无条件噪声预测为 U，只有原图为 I，原图加指令为 B。式 3 写作 `U + sI × (I − U) + sT × (B − I)`。后一个差是在同一张图上增加指令的作用。训练时只去图、只去文、两者都去各占 5%，其余 85% 两者齐全。

{% include paper-figure.html id="instructpix2pix-fig-4" %}

固定 sI = 1，sT = 0 时结果就是 I，两项都为 1 时就是 B。以 sI = 1.2、sT = 7.5 为例，展开成 −0.2 U − 6.3 I + 7.5 B。这是对去噪预测的外推，不能把系数解释成原图保留率。作者在第 4.2 节给出的常用范围是 sI 取 1 至 1.5，sT 取 5 至 10。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 在同样的编辑强度上比较

{% include paper-figure.html id="instructpix2pix-fig-8" %}

图 8 的横轴是图文变化方向的余弦，纵轴是输入和输出图像特征的余弦。两者都越高越好。先把横轴固定在约 0.10，蓝线的纵坐标高于两条 SDEdit 曲线。SDEdit 先给输入加噪再去噪，作者分别喂给它编辑指令和完整新描述。后者让基线获得更具体的目标，减少了文本格式不合适的干扰。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 8、10 · 作者扫参条件与图上读数，约值只用于辨别趋势">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2211.09800v2#page=7">图 8、10 · 作者扫参条件与图上读数，约值只用于辨别趋势 ↗</a></caption>
    <thead><tr><th scope="col">对照</th><th scope="col">固定或改变的量</th><th scope="col">图中可见的结果</th></tr></thead>
    <tbody>
      <tr><th scope="row">本文方法</th><td>文字 7.5，图像 1.0–2.2</td><td>横轴最右约 0.15</td></tr>
      <tr><th scope="row">SDEdit 输入指令</th><td>文字 7.5，强度 0.3–0.9</td><td>横轴最右约 0.13</td></tr>
      <tr><th scope="row">SDEdit 输入新描述</th><td>相同加噪范围</td><td>横轴最右约 0.10</td></tr>
      <tr><th scope="row">只用 1% 的训练数据</th><td>固定文字引导，扫描图像引导</td><td>横轴最右约 0.05</td></tr>
    </tbody>
  </table>
</div>

{% include paper-figure.html id="instructpix2pix-fig-10" %}

只留 1% 的训练数据时，图像相似度仍能超过 0.9，模型却很难做出大幅度的目标改变。移除筛选后，绿线能到达较大的变化幅度，纵向保真度下降。两个消融分别检验样本覆盖和配对质量。论文没有发布这些曲线逐点数表，上表只估读端点。

### 换到真实输入，改写指令还够吗

<div class="evidence-scroll" role="region" tabindex="0" aria-label="外部复核 · MagicBrush 会议版表 2，测试集单轮无掩码，L1 越低越好，余弦越高越好">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/64008fa30cba9b4d1ab1bd3bd3d57d61-Paper-Datasets_and_Benchmarks.pdf#page=7">外部复核 · MagicBrush 会议版表 2，测试集单轮无掩码，L1 越低越好，余弦越高越好 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">L1 ↓</th><th scope="col">CLIP-I ↑</th><th scope="col">DINO ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">SD-SDEdit</th><td>0.1014</td><td>0.8526</td><td>0.7726</td></tr>
      <tr><th scope="row">InstructPix2Pix</th><td>0.1122</td><td>0.8524</td><td>0.7428</td></tr>
      <tr><th scope="row">再用 MagicBrush 微调</th><td>0.0625</td><td>0.9332</td><td>0.8987</td></tr>
    </tbody>
  </table>
</div>

这里换了参照物。图 8 的纵轴对比输入图，MagicBrush 的 CLIP-I 对比人工选定的编辑目标。原版在后一个指标上与 SD-SDEdit 接近，继续训练后才明显拉开。这个例子也解释了为什么不能直接拿两篇论文的曲线和表格排序。详见 [MagicBrush 多轮评测](/blogs/evaluation/magicbrush/)，本页的原始曲线按作者 v2 归档。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按外观替换和几何修改分层。在同一测试集上固定编辑达成率，再比较目标区域外的变化率，并让盲评员检查身份。本文只核对公式和原表，未重新采样或训练。</p>
