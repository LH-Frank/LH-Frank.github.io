---
layout: page
title: "Qwen3-Omni｜234 毫秒首包延迟包含哪些步骤？"
permalink: /technical-reports/qwen3-omni/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2509.17765v1](https://arxiv.org/pdf/2509.17765v1)

语音助手开口快和整段话播放流畅是两个要求。前者取决于第一帧要等几步，后者取决于持续生成波形的速度。报告表 2 给出的理论估算可以把它们拆开看。

## 把一帧声音分成多个码本

Thinker 接收多模态输入并生成语义内容。Talker 沿时间推进，每步产生一帧的主要编码，轻量 MTP 模块补出该帧其余残差码本，最后用因果卷积网络逐帧重建波形。相较前代需要按块组织的声学生成，首帧不必等后面一大段内容。这里的 MTP 解决同一帧内的多个编码，不能直接按文本推测解码的接受率来衡量。

## 234 毫秒是怎样得到的

单并发音频输入下，表 2 把尾包处理、Thinker 首 token、Talker 首 token、MTP 与解码分别列为 72、88、57、14、3 毫秒，合计 **234 毫秒**。同条件视频为 547 毫秒。

| 并发 | 音频首包 | 视频首包 | 生成实时率 |
| --- | ---: | ---: | ---: |
| 1 | 234 ms | 547 ms | 0.47 |
| 4 | 728 ms | 1,517 ms | 0.56 |
| 6 | 1,172 ms | 2,284 ms | 0.66 |

实时率小于 1，表示生成一段声音的时间短于其播放时长。六并发仍可以持续播放，首次等待却已经超过一秒。表中没有计入用户网络、产品排队和麦克风停顿判定，不能直接作为实际对话延迟承诺。

## 理解与发声为什么分开训练

预训练先对齐音频和视觉编码器，再进行通用混合训练，最后将序列从 8K 扩到 32K。Thinker 在指令学习后采用教师示范、学生自己生成再对齐分布的蒸馏路线。Talker 则先学跨模态表示到语音的对应关系，用高质量数据继续训练，再用多语言偏好对做 DPO，最后做说话人微调。

评估时可以先固定文字答案检查合成质量，再让模型从原音频独立生成答案。两者差距有助于定位错误发生在语义理解还是语音实现。

同传场景把计时起点挪到了原声开始。可以接着读 [LIVoice-Simul 的读写决策](/technical-reports/livoice-simul/)，再用 [FluentS2STBench](/blogs/evaluation/fluent-s2st-bench/) 检查第一段声音播完以后，下一段有没有及时接上。

## 相关论文笔记

[EnCodec]({{ '/blogs/multimodal/encodec/' | relative_url }}) · [Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }})

同系列阅读 · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
