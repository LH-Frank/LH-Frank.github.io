---
layout: page
title: "Qwen2-VL｜同一张图多给像素，何时反而读得更差？"
permalink: /technical-reports/qwen2-vl/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2409.12191v2](https://arxiv.org/pdf/2409.12191v2)

把一张细长的财报截图裁成正方形，可能丢掉右侧单位。等比缩小可以保住单位的位置，刻度却可能糊成一团。Qwen2-VL 让图像占用的 token 数随分辨率改变，使不同长宽比的材料能在同一个模型中处理。

## 从图像到语言序列，要过两道位置编码

视觉编码器使用二维旋转位置编码。不同尺寸的图可以打包，编码完成后用 MLP 将相邻 2×2 个视觉位置合为一个。这一步减少送入语言模型的序列长度，前面视觉编码的计算已经发生。

语言侧的 M-RoPE 再把位置拆为时间、高度和宽度。文本的三个坐标同步增长，静态图像的时间坐标固定，视频沿时间推进。这样同一列两个相邻单元格的空间关系不必完全由展平后的序号差来表达。

## 为什么固定 token 数是有用的对照

表 7 将同一款 7B 模型放在多种输入预算下。下列数值选取了三个设置。

| 视觉 token | InfoVQA 验证集 | OCRBench | MMMU |
| --- | ---: | ---: | ---: |
| 固定 1,600 | 74.99 | 824 | 52.89 |
| 固定 3,136 | 77.27 | 786 | 53.44 |
| 动态，平均 1,924 | 75.89 | 866 | 53.44 |

动态策略平均比固定 3,136 少约 39% 的 token，MMMU 持平，OCRBench 更高，InfoVQA 略低。不同任务的量纲也不同。若只优化文档小字，可以单独看这一类图的准确率和 token 分布，避免用全任务平均替代输入预算决策。

## 把位置收益与训练量分开

训练先集中更新视觉编码器，随后全参数学习图文、视频和纯文本，指令阶段冻结视觉编码器。报告第 2 节给出的累计预训练量为 1.4T，图像 token 计入输入量，监督只落在文本 token 上。

表 8 单独替换位置编码。ChartQA 从 68.0 到 68.4，视频任务 STAR 从 55.5 到 57.9，InfoVQA 从 50.8 到 50.3。最大的变化并不落在图表上。若想检验行列定位，可以保持数字和问题不变，只把表格转置，再分开统计横向与纵向查找错误。

## 相关论文笔记

[NaViT]({{ '/blogs/vision-language/navit/' | relative_url }}) · [RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }})

同系列阅读 · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }})

</div>
