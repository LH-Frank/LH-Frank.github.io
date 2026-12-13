---
layout: page
title: "Qwen3.5-Omni｜语音输入如何借用文本推理能力？"
permalink: /technical-reports/qwen3-5-omni/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2604.15804v2](https://arxiv.org/pdf/2604.15804v2)

把一句问题录成语音，再把逐字稿交给同一个模型，两次回答可能判若两人。若文字条件已经能答对，重学整套知识未必是最直接的办法。报告把同一问题在两种条件下的表现差距变成了训练信号。

## Thinker 的三段后训练

第一阶段从不同专门模型蒸馏能力。第二阶段使用配对语音和文字，在文字条件下生成质量较好的回答，用它监督相应语音输入。报告称这一阶段为在线蒸馏。这里最重要的变量是**输入条件**。Qwen3 主报告的学生蒸馏强调在学生前缀上对齐教师分布，两份报告披露的操作细节不同。

第三阶段沿多轮轨迹施加交互奖励，处理无意切换语言、角色前后不一致和长对话中遗忘指令。单轮识别错误率不能发现这些问题，评测应记录首次偏离约束发生在哪一轮。

## Talker 为什么要限制发声进度

文本 token 与语音编码的长度比例因语言、语速而变化。固定每几个文字 token 配几个语音 token，可能迫使语音提前说出尚未充分确定的内容。ARIA 用样本整体语音与文本 token 比例约束任意前缀的累计比例。它允许局部停顿和追赶，同时限制语音跑得过快。报告还为 Talker 引入独立提示，用于表达目标语音特征。

## 不同输入的等待时间如何变化

表 2 的 Flash 理论首包延迟，单并发时音频为 235 ms、视频为 426 ms。八并发时分别为 352 ms 和 1,625 ms。视频的 Thinker 首 token 等待从 255 ms 增至 765 ms。若应用要同时接收摄像头和麦克风，只测语音合成速度会低估等待。

针对跨模态蒸馏，可用逐字稿、无噪语音和带背景声的同一问题做配对。再加入必须利用语调才能回答的题，检查对齐文字答案会不会压低对非文字线索的敏感度。这是待验证的副作用。

## 相关论文笔记

[Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [EnCodec]({{ '/blogs/multimodal/encodec/' | relative_url }})

同系列阅读 · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
