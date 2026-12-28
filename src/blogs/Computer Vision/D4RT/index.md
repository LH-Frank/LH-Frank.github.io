---
layout: post
title: "技术报告 Computer Vision|Efficiently Reconstructing Dynamic Scenes One D4RT at a Time"
archive_title: "D4RT｜相机和球都在动，三维轨迹该怎么量？"
description: "CVPR 2026 最佳论文。用同一个球的三次坐标查询理解动态重建，再核对局部图块与辅助损失消融。"
topic: Computer Vision
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /blogs/computer-vision/d4rt/
---

CVPR 2026 Best Paper · CVF 会议版 · [原文 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Efficiently_Reconstructing_Dynamic_Scenes_One_D4RT_at_a_Time_CVPR_2026_paper.pdf)

## Summary

D4RT 把点运动的时刻与观察坐标系分开。对同一段视频，改几个查询参数就能测运动或估计相机姿态，而局部图块对两种任务都有帮助。

## 领域问题

相机向右平移，画面里一只球也向右滚。球刚好留在画面中央，二维跟踪器会返回一串几乎相同的像素坐标。球在地面上走了多远？只看这串坐标很难回答。你还需要知道每次测量用的是哪一台相机的坐标系。

<div id="study" class="reading-point"></div>

## 研究动机

[CVPR 2026 最佳论文 D4RT](https://cvpr.thecvf.com/Conferences/2026/News/Best_Papers) 把问题写成一次查询。给定源帧中的一个像素，指定想看这个点的时刻，再指定要用哪一帧相机的坐标来表示它。**后两个时刻可以不同**，这是整个设计里最值得单独拿出来试一遍的地方。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="d4rt-fig-2" %}

### 用三次查询分开两种运动

用五元组 `(u, v, s, t, c)` 记图 2 的查询。前两个量是源像素，s 是找到这个点的帧，t 是要追踪到的帧，c 决定输出坐标系。假设第一帧能看到球面的一处标记，取它为源点。以下用同一段视频演算，省略不变的 u、v。

| 查询 | 三维输出的含义 | 与第一行比较得到什么 |
| --- | --- | --- |
| s=1，t=1，c=1 | 起点在第一帧相机中的位置 | 参考位置 |
| s=1，t=8，c=1 | 标记在第八帧的位置，用第一帧相机表示 | 同一坐标系内的点位移 |
| s=1，t=1，c=8 | 把起点换到第八帧相机的坐标系里表示 | 同一物理位置换了观察坐标系 |

估计两台相机的相对姿态需要一组条件良好的点对，一个点不够。论文第 2 节在网格上反复做第三行这样的查询，让同一组位置分别落在两台相机坐标系里，再求对齐。第二行追踪的是球面标记，球滚动时它还叠加了自转。若要估计球心轨迹，需要跟踪多个点并加入形状约束。单目预测还要处理尺度，不能直接把坐标差当成米数。

### 一次编码，为什么能问很多次

视频编码器先把整段视频变成共享的场景表示。点解码器用交叉注意力读取它，各查询之间无需互相做自注意力。固定场景表示与网络大小后，追加点的解码量随查询数近似线性增长。追踪少量特征点时就不用为每一帧的每个像素输出完整轨迹。若要求稠密重建，查询总数和视频编码本身仍然会占用大量计算。

坐标还没有告诉解码器要找的像素长什么样。球面白色区域旁边可能紧挨着白墙。作者把以源点为中心的 **9 × 9 RGB 小块**也编码到查询里，保留表面纹理与边缘。图 6 的树枝边缘是直观例子，表 7 则回答了增加局部外观后相机估计是否也改善。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 在同一训练设置里做减法

第 4.4 节默认使用 ViT-L、6 层解码器，在 Sintel 上评测，训练 30 万次迭代，批大小 16。以下三项误差均越低越好。AbsRel 是深度绝对相对误差，S 只对齐尺度，SS 还允许平移，ATE 衡量相机平移误差。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · Sintel，末行按无图块减有图块计算">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Efficiently_Reconstructing_Dynamic_Scenes_One_D4RT_at_a_Time_CVPR_2026_paper.pdf#page=8">表 7 · Sintel，末行按无图块减有图块计算 ↗</a></caption>
    <thead><tr><th scope="col">局部图块</th><th scope="col">AbsRel (S) ↓</th><th scope="col">AbsRel (SS) ↓</th><th scope="col">ATE ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">不输入</th><td>0.366</td><td>0.306</td><td>0.173</td></tr>
      <tr><th scope="row">输入</th><td>0.302</td><td>0.257</td><td>0.091</td></tr>
      <tr><th scope="row">误差下降量</th><td>0.064</td><td>0.049</td><td>0.082</td></tr>
    </tbody>
  </table>
</div>

由表中读数计算，只有尺度对齐时深度误差相对下降约 17.5%，相机平移误差相对下降约 47.4%。这项训练对照同时改善了两项任务，但它无法区分更好的纹理匹配和更清楚的边界各贡献多少。

允许额外的平移对齐后，深度误差仍降 0.049。只靠消除全局偏移解释不了全部变化。

表 9 给出反向例子。去掉置信度损失，AbsRel (SS) 的变化为 −0.025，ATE 却增加 0.126。这里两列都是相对完整模型的**绝对差值**。只按深度一列选训练目标，可能会选到相机运动明显更差的模型。表 8 则是另一组骨干网络规模实验，不能把其中的 ViT-L 行接到表 7 当作无图块基线。

<div id="open-question" class="reading-point"></div>

### 一个可以检验局部外观作用的实验

可以按源点到物体边界的距离分组，再区分纹理重复和纹理唯一的区域。分别训练使用正确小块、打乱小块和仅用坐标的模型，固定视频、查询与训练预算。若收益集中在边界附近，优先支持局部几何细节的解释。若远离边界的独特纹理也明显受益，就值得进一步检查跨帧匹配。这项分组实验尚未运行。

错位组可用同尺寸的相邻图块，再加一组纯色图块。前者保留相近的纹理统计，后者只保留输入尺寸，有助于辨认模型依赖的是位置还是外观。
