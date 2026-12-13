---
layout: page
title: "Qwen2.5-Omni｜如何让听觉、画面和回答共享时间线？"
permalink: /technical-reports/qwen2-5-omni/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2503.20215v1](https://arxiv.org/pdf/2503.20215v1)

一段演示视频里，讲者说「看右边这条线」，随后切换了幻灯片。先把整段录音转写在前、全部视频帧放在后，语言模型就要从两条很长的序列里重新寻找对应时刻。Qwen2.5-Omni 先在输入排列中保留局部时间关系。

## 每两秒交错一次

时间对齐的多模态旋转位置编码给不同模态提供共同的时间参照。带声音的视频按实际时间切成两秒片段，每段先排视觉表示、再排音频表示。这样，同一时段发生的事件在序列上也相邻。切块决定谁离谁近，位置编码负责表达时间与空间关系。

## 理解内容与生成声音分开优化

Thinker 处理多模态上下文并输出文字。Talker 利用上游表示生成语音编码，再通过分块的流匹配和波形生成模块合成声音。分块能提前开始合成，但每块仍需上下文。这正是下一代转向多码本逐帧生成时关注的等待成本。

第 4.3 节把 Talker 训练拆成语音续写、DPO 和多说话人指令微调。DPO 比较同一输入文字对应的不同语音结果，排序依据包括词错误率和标点停顿错误率。词都说对了却把小数或单位断开，听者仍可能理解错误，加入停顿信号便有了实际意义。

## 多一个模态，会不会损失原来的能力

表 5 中，7B Omni 在 MMMU 验证集为 59.2，7B VL 为 58.6。到 ChartQA 则分别为 85.3 和 87.3。这个同规模横向比较提示任务间取舍，但训练数据和结构都不同，不能据此把差异归因于音频模态。

更直接的测试可以固定同一段画面，分别配正确同步的声音、延后两秒的声音和静音。只在同步版本明显改善、错位时出现可预测的指代错误，才更能说明模型利用了时间关系。

## 相关论文笔记

[Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }}) · [EnCodec]({{ '/blogs/multimodal/encodec/' | relative_url }})

同系列阅读 · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }})

</div>
