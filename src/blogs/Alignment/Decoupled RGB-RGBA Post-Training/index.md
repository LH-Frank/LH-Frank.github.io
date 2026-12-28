---
layout: post
title: "技术报告 Alignment|Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model"
archive_title: "RGB 与 RGBA 分支的在线蒸馏"
description: "从学生采样轨迹到五路教师配比，核对透明度锚点对普通生成和透明编辑的不同影响。"
topic: Alignment
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /blogs/alignment/rgb-rgba-distillation/
---

Qwen-Image Team · arXiv:2612.18943v1 · 2026-12-11 · [论文与版本](https://arxiv.org/abs/2612.18943v1) · [原文 PDF](https://arxiv.org/pdf/2612.18943)

[Qwen-Image-2.1](/technical-reports/qwen-image-2-1/) · 第 4.2、5.2 节与表 9

## Summary

Qwen-Image-2.1 从已经会处理透明图的学生开始蒸馏。移除提供透明任务监督的教师后，普通文生图得分略高，透明编辑却从 8.78 降至 5.36。即使学生起点具备某项能力，后续训练也需要检查它是否还在。

## 领域问题

同一张贴纸，普通图像奖励模型可以评颜色、文字和构图。要是先把贴纸铺在白底上交给它，一圈不透明的白边就有可能和真正透明的边缘混在一起。让奖励更高，不能保证换底之后仍然好看。

<div id="study" class="reading-point"></div>

## 研究动机

第 4.2 节指出团队可用的奖励模型只接受 RGB，透明训练数据也稀少。作者保留现有的普通图像训练流程，再把透明数据能提供的监督单独留下。这样做的前提是专家与学生能解释同一个带噪潜变量。[报告中的交叉重建实验](/technical-reports/qwen-image-2-1/)给出了两套 VAE 兼容程度的证据。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="qwen-image-2-1-fig-7" %}

共享 RGB 基座分出两条训练路线。一路使用 DiffusionNFT，分别训练通用文生图、人像、文字渲染和图像编辑四个专家。另一路换成对齐的 RGBA VAE，将普通数据与透明相关数据按 19∶1 混合，继续训练 7,800 步。

合并时，学生从 RGBA 分支初始化。四个 RGB 专家换用对齐的 RGBA VAE，原来的 RGBA 分支也留下来做教师。学生从噪声出发求解反向常微分方程，走出自己的采样轨迹。在沿途的状态上，学生拟合对应教师预测的速度。教师给的是当前位置该如何走的监督，因此即使缺少直接给透明图片打分的模型，蒸馏仍然有训练信号。

{% include paper-figure.html id="qwen-image-2-1-fig-5" caption="图 5 先对照两种自编码器重建不透明图像的结果。下文的教师替换还会改变监督信号，需要另做消融。" %}

### 160 条提示怎样分给五位教师

按第 5.2 节的抽样比 11∶3∶3∶2∶1 折算，每步 160 条提示的期望分配如下。实际抽样可能有波动。

| 教师 | 每步期望提示数 |
| --- | ---: |
| 通用编辑 | 88 |
| 通用文生图 | 24 |
| 文字渲染 | 24 |
| 人像 | 16 |
| 透明度锚点 | 8 |

每条提示由学生采样一条 40 步轨迹，训练共 90 次更新。前面的 19∶1 描述继续训练的数据构成，这里的 8/160 描述蒸馏时选中锚点教师的概率。两个比例恰好都是 5%，也都没有直接量出梯度贡献。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 9 中四项指标均越高越好。普通任务看前两列，透明任务看后两列。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9 · 普通图像和透明图像的分支训练消融，四项越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.18943v1#page=16">表 9 · 普通图像和透明图像的分支训练消融，四项越高越好 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">文生图</th><th scope="col">GEdit</th><th scope="col">GenEval</th><th scope="col">透明编辑</th></tr></thead>
    <tbody>
      <tr><th scope="row">RGBA 分支</th><td>55.93</td><td>7.870</td><td>0.84</td><td>8.40</td></tr>
      <tr><th scope="row">用 RGB 基座代替强化学习教师</th><td>56.46</td><td>7.815</td><td>0.81</td><td>8.43</td></tr>
      <tr><th scope="row">去掉 RGBA 锚点</th><td>60.57</td><td>8.359</td><td>0.76</td><td>5.36</td></tr>
      <tr><th scope="row">完整模型</th><td>60.28</td><td>8.366</td><td>0.89</td><td>8.78</td></tr>
    </tbody>
  </table>
</div>

恢复强化学习专家后，文生图提高 3.82 分，GEdit 提高 0.551，透明编辑从 8.43 到 8.78，只提高 0.35。换成检验 RGBA 锚点，透明编辑的增量达到 3.42，GEdit 仅增加 0.007，文生图还低了 0.29 分。两个对照分别检验普通教师的质量和透明分支的保留效果。只按第一列挑检查点，就会选中透明编辑表现最差的一行。

<div id="open-question" class="reading-point"></div>

这里还有一个未解决的问题。取消锚点会同时改变监督来源和样本构成。要分辨是透明提示本身还是教师速度目标在起作用，可以固定提示、随机种子和学生采样预算，只替换这部分样本的监督教师，再对多个采样比例重复实验。本文没有执行这组训练，表 9 也无法证明 5% 是最佳比例。

把输出分别合成在黑、白和棋盘格背景上，比较边缘残色与透明度误差。若只在某种背景下改善，模型可能在适应展示方式。
