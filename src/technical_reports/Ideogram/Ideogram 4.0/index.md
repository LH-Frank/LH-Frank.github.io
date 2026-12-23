---
layout: page
title: "技术报告 Ideogram|Ideogram 4.0 Technical Details: Open model at the forefront of design"
description: "核对结构化标注、双分支采样和四项评测，追查横幅尺寸在论文与参考实现间的差异。"
model: Ideogram
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /technical-reports/ideogram-4/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Ideogram AI · [arXiv v1](https://arxiv.org/abs/2612.32393v1) · [报告原文](https://arxiv.org/pdf/2612.32393v1)

设计师想在横幅右上角放一行字。生成结果把字写对了，却把它摆在正中间。换个随机种子，标题到了指定位置，又少了一个字。Ideogram 4.0 的报告把文字与布局分开测，**0.97 的英文 OCR 准确率和 0.69 的布局 mIoU，无法相乘得到一次交稿成功率**。

这份报告于 2026 年 12 月 16 日提交，出现在 22 日的 arXiv 公告。下文同时核对了[官方实现](https://github.com/ideogram-oss/ideogram4)的 990fe1c 版本。它使用了 Qwen3-VL 编码器，发布方是 Ideogram AI。

## 一张横幅如何进入模型

一条普通提示经过 Magic Prompt 扩写后，会变成包含总体描述、视觉风格和逐项元素的 JSON。对象可以有位置框，文字元素还把要印出来的字符串和字体风格分开。训练集也使用结构化描述，让“画什么、写什么、放哪儿”能够分别指定。第 4 节给出样例，未披露同数据量下改用自由文本训练的对照。

冻结的 [Qwen3-VL](/technical-reports/qwen3-vl/) 只读文本，取 13 层中间特征，在每个词元内部拼接。图像由冻结的自编码器压到八分之一边长，再把相邻 2 × 2 个潜位置合并，每个位置 32 通道，得到 128 维图像块。进入主干后，文本与图像共享同一条序列，34 层 Transformer 利用多模态旋转位置编码组织位置，时间步通过 AdaLN 调节残差分支。

表 1 的 9.3B 是接受训练的 DiT 主干参数规模。估算部署内存还要考虑文本编码器、自编码器、两条采样分支及运行时张量。具体的数据排列见[从边界框到 13 层文本特征](/blogs/vision-language/ideogram-conditioning/)。

## 为什么采样末尾换一个引导强度

训练用流匹配学习潜变量随时间的速度。推理时，Euler 采样器每一步都参考带文字的速度和去掉文字的速度。两者差距越大，提高引导权重的影响越明显。48 步预设先用 45 步权重 7，再用 3 步权重 3。后段保留文字条件，同时减小沿两支差异方向的外推。

第 3 节把末段设计与细节表现联系起来，但表 2 没有列出恒定权重对照。要区分“步数更多”和“末段权重更低”的收益，应该在相同步数下更换调度，保存相同初始噪声。[非对称引导的算例](/blogs/base-model/asymmetric-cfg/)还解释了少算多少注意力位置对。

## 四个数字分别能证明什么

| 报告表 2 | 得分 | 先核对的条件 |
| --- | ---: | --- |
| 7Bench | 0.69 | 布局框平均交并比，启用 Magic Prompt |
| X-Omni | 0.97 | 图中文字的英文 OCR 准确率 |
| SpatialGenEval | 0.76 | 合并空间关系和基础对象两组问题 |
| PRISM-Bench | 0.89 | 长提示的对齐分项 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

图 3 把空间关系和对象保真度拆成两根轴。表 2 的 0.76 合并了两组题，不能填回任一单轴。作者还把 SpatialGenEval 的裁判从 Qwen2.5-VL-72B 换为 Gemini 2.5 Flash，适合看本次同裁判下的相对结果，和公开榜的绝对分数要分开。

图 5 又换成设计师盲评，9 条生成流程共收集 4,366 票。Ideogram 4.0 的 Elo 为 1062，排在 GPT Image 2 的 1141 之后。票数不能换算成独立设计师人数。若交付要求是“指定文字全部正确且落入对应框”，还需要在同一批样本上统计联合通过率，尤其要另测中文和混排。

## 表 3 有一个尺寸需要先改

报告把社交横幅列为 1584 × 396。[命令行入口](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/run_inference.py#L181-L190)把宽高直接传给管线。[输入构造代码](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/pipeline_ideogram4.py#L344-L361)要求两边都能被 2 × 8 整除。1584 可以整除，396 除以 16 余 12。沿这个版本的默认路径，原尺寸过不了这道检查。

如果必须交付 4∶1 横幅，可以先用 1600 × 400 生成，再等比缩到目标大小，最后在成品上重新检查小字。这里复核了源码和整数运算，未下载模型权重或实际生成横幅。

</div>
