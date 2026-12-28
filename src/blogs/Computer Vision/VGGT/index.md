---
layout: post
title: "技术报告 Computer Vision|VGGT: Visual Geometry Grounded Transformer"
archive_title: "VGGT｜为什么训练点图，推理时却用深度和相机？"
description: "CVPR 2025 最佳论文。对照 ETH3D 的输出选择与多任务消融，再看相机位姿精修的时间代价。"
topic: Computer Vision
lang: zh-CN
date: 2026-12-18 00:00:00 +0800
permalink: /blogs/computer-vision/vggt/
---

Jianyuan Wang 等 · [CVPR 2025 Best Paper](https://cvpr.thecvf.com/Conferences/2025/BestPapersDemos) · [CVF 会议版，第 5294–5306 页](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf)

## Summary

把同一组照片交给 VGGT，有两种取点云的办法。可以读出每个像素的三维坐标，也可以先取深度和相机参数，再把像素投回三维。ETH3D 上，第二条路的误差更低。那训练时还要不要保留直接预测三维坐标的分支？

论文表 3 能帮我们选推理输出。翻到表 6 会发现，作者移除过相机、深度和跟踪监督，唯独没有移除点图监督。删掉点图分支后重新训练还能否得到同样好的点云，仍是个开放问题。

## 领域问题

给同一把椅子拍十张照片。左前腿的顶端在第一张里靠近画面左侧，绕到背面以后可能被椅背遮住。要把照片拼成一个场景，系统需要判断相机移动了多少、相同的点出现在哪里，以及每个像素离相机有多远。

逐对处理照片时，第一、二张重建出的空间和第二、三张重建出的空间还需要对齐。两组结果都能解释自己的照片，公共部分却可能有尺度或朝向差异。VGGT 把多张图一起送进网络，让每张图的点图都直接使用第一台相机的坐标系。

<div id="study" class="reading-point"></div>

## 研究动机

只要相机和深度准确，点图就能通过几何公式算出。多预测一次看起来很浪费。可训练时，不同输出给共享特征施加的约束并不相同。

例如，相机位置整体偏右，很多像素反投影得到的点会一起右移。直接预测点图时，某条椅腿可以单独弯掉，而椅面仍然在正确位置。跟踪监督还要模型认出换了视角以后的同一个点。这些错误在不同目标上留下的痕迹不同，值得分开检查。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 第一张照片怎样成为原点

{% include paper-figure.html id="vggt-fig-2" %}

第 3.2、3.3 节先用 DINO 为每张图提取图块特征，再为每帧加入一个相机 token 和四个寄存器 token。第一帧使用独立的一套可学习标记，其他帧共用另一套初始标记。第一台相机的外参设为单位旋转和零平移。这样，第一张照片被明确指定为参照，其余照片无需按拍摄时间排序。

主干交替做两种自注意力。帧内层把一张图里的局部线索和本帧的相机标记联系起来，全局层把所有图的 token 放在一起，让不同视角交换信息。默认各 24 层。寄存器在读出时丢弃，相机标记送去预测内外参，图像特征经 DPT 恢复空间分辨率，供深度、点图和跟踪分支使用。

### 同一个像素的两种读法

直接读点图时，每个像素有三个数，已经表示第一台相机坐标系中的位置。走深度分支时，先在本相机里计算 `X = z K⁻¹ [u, v, 1]ᵀ`，再把 X 变换到第一台相机坐标系。这里 z 为光轴深度，K 为相机内参矩阵。

取一个自设的针孔相机，两个方向的焦距都是 500 像素，主点为 (320, 240)。像素 (420, 240) 比中心向右偏了 100 像素，深度设为 2 个长度单位。

| 步骤 | 结果 |
| --- | --- |
| 去掉主点并除以焦距 | 视线方向 (0.2, 0, 1) |
| 乘光轴深度 2 | 本相机坐标 (0.4, 0, 2) |
| 两台相机朝向相同，本相机中心在第一台右侧 0.1 | 统一坐标 (0.5, 0, 2) |

若手里拿到的是从参考系到相机系的外参，最后一步需要取逆。可以先用这个例子检查平移的正负号。这里的长度单位由例子给定，真实照片的尺度还要另行确定。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 先固定训练好的网络，换一种输出

第 4.3 节每个 ETH3D 场景随机取十帧，使用 Umeyama 算法将预测点云与真值对齐，并用官方掩码过滤无效点。表 3 的 Accuracy 衡量预测点离真值多远，Completeness 反过来看真值有没有被覆盖，Overall 取两者平均。三列均越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · ETH3D 点云误差，三项越低越好">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf#page=6">表 3 · ETH3D 点云误差，三项越低越好 ↗</a></caption>
    <thead><tr><th scope="col">如何取得点云</th><th scope="col">Accuracy</th><th scope="col">Completeness</th><th scope="col">Overall</th></tr></thead>
    <tbody>
      <tr><th scope="row">直接读点图</th><td>0.901</td><td>0.518</td><td>0.709</td></tr>
      <tr><th scope="row">深度与相机反投影</th><td>0.873</td><td>0.482</td><td>0.677</td></tr>
    </tbody>
  </table>
</div>

反投影的 Overall 降了 0.032，相对约 4.5%。两项子指标都下降，因此不能仅用“删掉一批难预测的点”来解释全部变化。对齐后的距离也无法告诉我们原始输出能否直接用米来量家具尺寸。

### 再固定点图读法，改变训练条件

表 5 在同等参数量、相同总层数下比较主干。跨帧交叉注意力、纯全局自注意力、交替注意力对应的 Overall 分别是 1.061、0.827、0.709。全局层本来就能访问其他视图，单纯扩大可见范围解释不了最后这一步变化。三个网络的计算量也不因参数量相同就自动相等。

表 6 保留点图监督，逐次去掉一项辅助任务。下面的差值均相对完整训练。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · 固定点图监督，逐项移除辅助任务">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf#page=7">表 6 · 固定点图监督，逐项移除辅助任务 ↗</a></caption>
    <thead><tr><th scope="col">训练时移除的监督</th><th scope="col">点图 Overall ↓</th><th scope="col">误差增加</th></tr></thead>
    <tbody>
      <tr><th scope="row">无</th><td>0.709</td><td>—</td></tr>
      <tr><th scope="row">相机</th><td>0.834</td><td>0.125</td></tr>
      <tr><th scope="row">深度</th><td>0.727</td><td>0.018</td></tr>
      <tr><th scope="row">跟踪</th><td>0.790</td><td>0.081</td></tr>
    </tbody>
  </table>
</div>

相机监督对直接点图的影响最大。反向问题还得补一行实验。保留相机、深度和跟踪监督，移除点图损失，在相同训练预算下只用深度和相机反投影，与表 3 的 0.677 比较。本文没有重训模型。

### 什么时候值得额外精修相机位姿？

ETH3D 保留训练方式，选择反投影后 Overall 低了 0.032。下面的 RealEstate10K 实验固定十帧和单张 H100，加入光束法平差（BA），用 30 度阈值内的位姿精度曲线面积衡量几何对齐。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1，十帧，单张 H100">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf#page=5">表 1，十帧，单张 H100 ↗</a></caption>
    <thead><tr><th scope="col">推理方式</th><th scope="col">AUC@30</th><th scope="col">约耗时秒</th></tr></thead>
    <tbody>
      <tr><th scope="row">前馈</th><td>85.3</td><td>0.2</td></tr>
      <tr><th scope="row">加 BA</th><td>93.5</td><td>1.8</td></tr>
    </tbody>
  </table>
</div>

AUC@30 多出 8.2 分，耗时约为原来的九倍。这里加入了迭代计算，与换一个输出头的代价不同。可以先用前馈结果预览，再为需要更准位姿的场景精修。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　只给低置信度帧组做 BA，按同一总耗时对比随机抽取与全部精修，检查增益是否集中在少数困难片段。</p>

画面里的椅子也在动时，还需要区分观察相机和物体各自的运动，见 [D4RT 的时空查询](/blogs/computer-vision/d4rt/)。
