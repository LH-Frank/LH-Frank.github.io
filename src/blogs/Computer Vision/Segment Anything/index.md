---
layout: post
title: "技术报告 Computer Vision|Segment Anything"
archive_title: "Segment Anything｜点在衬衫上，该选衣服还是整个人？"
description: "ICCV 2023 最佳论文荣誉提名。对照 23 组单点分割结果和七组人工评分，区分生成候选与选中候选。"
topic: Computer Vision
lang: zh-CN
date: 2026-12-20 00:00:00 +0800
permalink: /blogs/computer-vision/segment-anything/
---

Alexander Kirillov、Eric Mintun、Nikhila Ravi 等 · [ICCV 2023 Best Paper Honorable Mention，颁奖材料第 42 页](https://iccv2023.thecvf.com/telechargements/fichiers/1696406666.iccv2023.opening.slides.pdf#page=42) · [CVF 会议版](https://openaccess.thecvf.com/content/ICCV2023/papers/Kirillov_Segment_Anything_ICCV_2023_paper.pdf) · [补充材料](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Kirillov_Segment_Anything_ICCV_2023_supplemental.pdf)

## Summary

只给一个前景点，让 SAM 自己选一张掩码，它在 23 个数据集里赢了 RITM 16 次。如果允许看完标准答案再从三个候选里挑，胜出的数据集变成 23 个。两次评测可以共用同一批预测。变化发生在最后一步，谁来决定用户想要哪一个物体。

## 领域问题

在衬衫口袋上点一下，口袋、衬衫和穿衣服的人都包含这个点。如果标注文件只画了整个人，模型精确地圈出口袋也会得到很低的交并比。交并比 IoU 计算预测与标注的交集面积除以并集面积。一个小口袋完全落在人形里，两者的交集仍然很小。

所以单点评测里同时存在两个问题。模型能否画好一条边界？它画出的对象和标注者想的是不是同一个？

<div id="study" class="reading-point"></div>

## 研究动机

如果只让模型输出一张掩码，遇到歧义时，它可能对几种边界折中。SAM 为单提示保留三个输出，想让多个合理解释同时有机会留下来。三张掩码并没有固定的「整体、局部、细节」标签。论文第 3 节把这种常见的嵌套关系作为选择三个候选的经验依据。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 同一张图只编码一次

{% include paper-figure.html id="segment-anything-fig-4" %}

图 4 把计算分成图像编码、提示编码和掩码解码。图像编码器先生成可复用的特征图。用户的前景点或背景点带有位置与类型信息，框由角点表示。轻量解码器让提示和图像特征双向交换信息，再由输出词元产生不同掩码。下一次补点可以沿用图像特征。

论文所说的 CPU 浏览器运行约 50 毫秒，以图像已编码为前提。给一张新图做第一次分割还要付出编码成本。后来 [DeepEncoder](/blogs/vision-language/deepencoder/) 借用了这一体系的图像编码部分，接上卷积与文字识别网络。两篇论文中 SAM 的职责止于不同位置。

### 训练时选哪张，交互时又选哪张

按补充材料 B，单提示时对每个候选计算分割损失，只从最低的一项反向传播这部分梯度。该损失按 20∶1 组合 focal loss 与 Dice loss。模型另有一个质量预测头，为候选估计 IoU。推理时看不到真值，默认按它排序。

模拟交互时，先给一个点或框。随后从漏分区采前景点，从多分区采背景点，同时把上次预测的未二值化掩码传回去。如果上轮有多个结果，传回的是预测 IoU 最高的一个。训练共安排一次初始提示、八次补点和两次不加新点的细化。多提示场景另用第四个输出词元生成单张掩码。

### 谁来给下一轮训练画标注

第 4 节先让人借助模型画掩码，再让模型预填有把握的物体，人去补不显眼的对象，最后在规则点阵上自动提议、筛选和去重。补充材料图 15 显示，最终训练只用自动阶段的数据，结果与混合三个阶段相近。自动标注模型本身已经受益于前两阶段，因此这项对照不能证明可以从一开始省去人工标注。

<div id="comparison" class="reading-point"></div>

## 实验分析

图 7 默认选真值掩码内部距离边界最远的点。下面把三种常被混在一起的读法分开。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7 · 选取提示点与候选掩码的条件">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/ICCV2023/papers/Kirillov_Segment_Anything_ICCV_2023_paper.pdf#page=8">图 7 · 选取提示点与候选掩码的条件 ↗</a></caption>
    <thead><tr><th scope="col">评测</th><th scope="col">选择依据</th><th scope="col">观察结果</th></tr></thead>
    <tbody>
      <tr><th scope="row">默认单点，23 个数据集</th><td>预测 IoU 最高</td><td>16 个数据集的平均 IoU 高于 RITM</td></tr>
      <tr><th scope="row">事后选择，23 个数据集</th><td>与真值 IoU 最高</td><td>23 个数据集都高于 RITM</td></tr>
      <tr><th scope="row">人工评分，7 个数据集</th><td>按提示和边界质量打分</td><td>SAM 均分在七组都更高</td></tr>
    </tbody>
  </table>
</div>

DRAM 把选择依据的差异表现得很清楚。固定单点提示和 RITM 对手，自动重合度与人工十分制打分各自支持什么判断？

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7b 与补充表 8，DRAM 上 SAM 相对 RITM 的结果，量纲不同">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/ICCV2023/papers/Kirillov_Segment_Anything_ICCV_2023_paper.pdf#page=8">图 7b 与补充表 8，DRAM 上 SAM 相对 RITM 的结果，量纲不同 ↗</a></caption>
    <thead><tr><th scope="col">评价</th><th scope="col">观测差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">平均 IoU，百分点</th><td>−6.5</td></tr>
      <tr><th scope="row">人工十分制均分差，99% 置信区间</th><td>1.54 至 2.00</td></tr>
    </tbody>
  </table>
</div>

99% 区间来自配对自助法。人工更重视候选本身是否合理、轮廓是否完整，自动评价则要求贴合给定的那一份真值。两种结果方向相反，量纲也不同，不能用区间去抵消 IoU 的差距。

这项人工研究每个数据集抽 1,000 个目标，排除面积小于 24 × 24 像素的掩码。每个目标的真值、RITM、单输出 SAM 与完整 SAM 各形成一次评分任务，单项由一人完成。七个数据集的结论不自动覆盖极小物体，也不能回答某个特定用户到底想选口袋还是人。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　先请用户说出目标，再点同一个位置。比较默认选择、展示三个候选和追加一个负点各自需要的操作次数及达标率。</p>

对交互标注工具，我会同时记录首次接受率、用户从其余候选里找回目标的比例，以及还需补几次点。若第二项很高，优先把候选切换做得更方便。若三张都没画出目标，继续调整排序也帮不上忙。本文依据会议论文和补充材料，未重跑分割模型。
