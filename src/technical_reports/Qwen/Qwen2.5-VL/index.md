---
layout: page
title: "Qwen2.5-VL｜窗口注意力如何兼顾小字、布局和视频时间？"
permalink: /technical-reports/qwen2-5-vl/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2502.13923v1](https://arxiv.org/pdf/2502.13923v1)

高分辨率页面的难点有两个尺度。识别负号需要保留局部细节，把该数字对应到页面另一端的图例需要跨区域通信。若每层都让全部补丁两两交互，页面宽高各翻倍会带来约四倍补丁和十六倍注意力分数。

## 大多数层看局部，四层交换全局信息

视觉编码器以 14×14 像素为基本补丁，多数层使用最大 112×112 像素窗口，即 8×8 个补丁。边界不足一个窗口时不强填充。固定窗口下，每个查询最多与窗口内 64 个位置交互。仍有四层使用全注意力，让远距离图例与柱体直接交换信息。局部层的计算随补丁数近似线性增长，整座编码器仍有全局层的二次项。

定位训练使用实际图像坐标。把截图缩放后，正确框的数值也要相应更新。评测系统如果在缩放图上预测、在原图上算重叠率，中间必须保存坐标变换，尤其要检查补边和裁剪。

## 时间间隔为什么不能只用帧数

同一段十秒视频，一帧每秒时第六帧和两帧每秒时第六帧代表不同时间。动态帧率训练让模型接触不同采样密度，时间维位置则与实际经过的时间对齐。这样才能让「过了几秒」具有跨采样率的一致含义。长视频里时间坐标可能变得稀疏，后续 Qwen3-VL 改用显式时间文本来处理这个问题。

## 训练与评测要看任务边界

预训练从视觉对齐过渡到全参数混合学习，再提高序列长度和视频、智能体数据比例。后训练的 SFT 和 DPO 都冻结视觉编码器。SFT 包含视频，DPO 集中在图文和纯文本。视频任务成绩不能直接解释成视频偏好样本带来的收益。

表 5 中 7B 在 ChartQA、DocVQA 和 InfoVQA 上分别为 87.3、95.7 和 82.6。它们覆盖不同读图要求，但都没有把窗口注意力单独关闭。要定位窗口边界的影响，可以将同一行文字平移，让数字与负号分别落在同窗和跨窗位置，匹配字体、输出格式及总补丁数，并按距边界的像素数报告错误率。

## 相关论文笔记

[NaViT]({{ '/blogs/vision-language/navit/' | relative_url }}) · [RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }})

同系列阅读 · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }})

</div>
