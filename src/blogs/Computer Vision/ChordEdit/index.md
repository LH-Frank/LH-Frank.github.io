---
layout: post
title: "技术报告 Computer Vision|ChordEdit: One-Step Low-Energy Transport for Image Editing"
description: "沿着两次噪声时刻的估计重算式 4.5，用背景保真和目标语义四组对照判断是否需要精修。"
archive_title: "ChordEdit｜把图改一步，为什么还会算两次？"
topic: Computer Vision
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /blogs/computer-vision/chordedit/
---

Liangsi Lu 等 · [CVPR 2026 Best Student Paper Honorable Mention](https://cvpr.thecvf.com/Conferences/2026/News/Best_Papers) · [会议版](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ChordEdit_One-Step_Low-Energy_Transport_for_Image_Editing_CVPR_2026_paper.pdf) · [补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Lu_ChordEdit_One-Step_Low-Energy_CVPR_2026_supplemental.pdf)

## Summary

把蓝色雨伞改成黄色，伞上的商标和背后的栏杆最好保持原样。ChordEdit 把“朝哪个方向改”和“目标颜色够不够明显”分开处理。前一步可以单独用，后一步再调用一次模型。论文默认设置下，表中写着一步，同时又写着两次函数求值。两个数都成立。

这项工作获 CVPR 2026 最佳学生论文荣誉提名。最有用的实验是表 2 的四格对照，读完就能判断，第二次调用花掉的时间换来了什么。

## 领域问题

同一份带噪图像，分别在“蓝伞”和“黄伞”的文字条件下送入生成模型，两次预测之差能提供改变颜色的方向。多步方法可以边走边修正。若只能更新一次，局部误差可能连带改变商标、伞骨甚至远处的直线。

<div id="study" class="reading-point"></div>

## 研究动机

一步编辑缺少逐轮修正的机会。估计编辑方向时可能连带改变背景，后续精修又可能为了更符合提示而牺牲未指定区域。

第 3 节区分理想运动轨迹和真正能查询的图像。编辑时手头有原图，无法直接取出理想轨迹上每一个中间状态。作者在原图的潜表示上构造不同噪声水平的代理输入。在每个时刻，对同一个带噪样本计算目标与源条件的预测差，再按模型输出类型映射到可比较的空间。把这样估出的改动方向记为 R(t)。

一个时刻的估计可能尖锐而不稳定。第 4.2 节让局部改动同时靠近先前估计和短时间窗里的观测，再用窗口两端近似。这样可以一起算两个端点，无需先把图改一次再测第二个方向。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="chordedit-fig-5" %}

式 4.5 的两个权重分别是 t/(t+δ) 和 δ/(t+δ)。带入默认 t = 0.90、δ = 0.15，得到

**改动方向 = [6 × R(0.75) + R(0.90)] / 7。**

假设某个背景维度的两次估计为 0.1 和 1.5，组合结果为 0.3。若两者都为 1.5，组合后依然是 1.5。这个例子说明时间加权可以削弱只出现在后一时刻的尖峰，但没有替算法提供一张“这里不能改”的掩码。

{% include paper-figure.html id="chordedit-algorithm-1" %}

算法 1 在潜空间按该方向更新一次。两个时刻各有源和目标条件，作者把可并行的计算放进同一个批次，记作一次 NFE，即一次批量函数求值。可选精修再用目标提示在 0.30 的时刻做一次干净图像预测。它依赖刚刚改完的图，因此另计一次 NFE。批次数相等并不保证浮点运算量相等。

<div id="comparison" class="reading-point"></div>

## 实验分析

会议版表 1、表 2 和补充材料第 17 页表 1 使用 PIE-bench 的 700 个样本，涵盖十类编辑，图像为 512 × 512。下表只取 SD-Turbo，单张 NVIDIA Titan 24GB。背景 PSNR 在未编辑区域计算，单位为 dB。CLIP-Edited 衡量编辑区域和目标文字的匹配，两列均越高越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1、2 与补充材料 · PIE-bench 的保真度、编辑匹配度与用时">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ChordEdit_One-Step_Low-Energy_Transport_for_Image_Editing_CVPR_2026_paper.pdf#page=8">表 1、2 与补充材料 · PIE-bench 的保真度、编辑匹配度与用时 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">PSNR</th><th scope="col">CLIP-Edited</th><th scope="col">秒</th></tr></thead>
    <tbody>
      <tr><th scope="row">单时刻</th><td>21.89</td><td>20.83</td><td>0.20</td></tr>
      <tr><th scope="row">时间加权</th><td>23.89</td><td>21.87</td><td>0.20</td></tr>
      <tr><th scope="row">单时刻加精修</th><td>21.38</td><td>21.96</td><td>0.38</td></tr>
      <tr><th scope="row">时间加权加精修</th><td>22.20</td><td>22.96</td><td>0.38</td></tr>
    </tbody>
  </table>
</div>

先固定一次 NFE。相对 δ = 0 的基线，时间加权使 PSNR 提高 2.00 dB，CLIP-Edited 提高 1.04 分。再固定两次 NFE，时间加权仍分别高 0.82 dB 和 1.00 分。四组在补表中的显存均为 6,988 MiB。

精修的代价可以在每种方向估计内部做一次相减。每组都多做一次网络计算，两次付出的时间一样，换来的背景质量呢？

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2，精修开启减关闭，PSNR 和 CLIP 均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ChordEdit_One-Step_Low-Energy_Transport_for_Image_Editing_CVPR_2026_paper.pdf#page=8">表 2，精修开启减关闭，PSNR 和 CLIP 均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">方向估计</th><th scope="col">背景 PSNR 变化，dB</th><th scope="col">CLIP-Edited 变化</th><th scope="col">耗时变化，秒</th></tr></thead>
    <tbody>
      <tr><th scope="row">单时刻</th><td>−0.51</td><td>+1.13</td><td>+0.18</td></tr>
      <tr><th scope="row">时间加权</th><td>−1.69</td><td>+1.09</td><td>+0.18</td></tr>
    </tbody>
  </table>
</div>

PIE-Bench 上同样增加 0.18 秒，精修使两组 CLIP-Edited 都增加约 1.1 分，但时间加权组的背景 PSNR 损失多 1.18 dB。目标语义收益相似，背景代价却不同。不能把各模块单独的最佳值拼成一组可同时得到的指标。

时间加权组的背景感知距离 LPIPS 乘以一千后从 88.36 升到 128.25，距离越小越好。给商品图换色时，我会先检查不精修版本，尤其关注细小商标和重复纹理。

{% include paper-figure.html id="chordedit-fig-6" %}

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按改色、替换实体和修改文字分组，固定编辑区域，画出每张图语义变化对背景损失的散点，查找精修使两项都变差的样本。</p>

还剩一个未解的问题。默认公式把 6/7 的权重给了 0.75，收益有多少只来自选了这个时刻？可以固定源图、提示、噪声和两端的全部预测，分别只取 0.75、只取 0.90、等权以及按论文加权，按编辑类型配对比较。这里复核了论文和公式，未执行该实验。关于用条件差分控制图像的另一条思路，可读[本站的非对称引导分析](/blogs/base-model/asymmetric-cfg/)。
