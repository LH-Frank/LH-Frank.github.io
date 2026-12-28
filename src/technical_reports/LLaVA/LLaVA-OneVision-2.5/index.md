---
layout: page
title: "技术报告 LLaVA|LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence"
description: "把每秒 30 帧输入、每秒一次决策和 187 毫秒峰值帧延迟放回各自的实验，再看手势是怎样留下来的。"
model: LLaVA
lang: zh-CN
date: 2026-12-25 00:00:00 +0800
permalink: /technical-reports/llava-onevision-2-5/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Yin Xie 等，Glint Lab、MVP Lab · [arXiv:2612.38897v1](https://arxiv.org/abs/2612.38897v1) · 2026-12-23 提交 · [原文 PDF](https://arxiv.org/pdf/2612.38897v1) · [作者仓库，67c57d6](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/tree/67c57d6b2f0b2eb26276a6354778d69926a477fe)

<div id="study" class="reading-point"></div>

一名观众指了指远处的球门。镜头里树叶一直在晃，手只抬起来几秒。给模型 66 个图像块，它会把多少个位置留给树叶？如果此时它还在解释上一个进球，等它说完，手势又过去了多久？

LLaVA-OneVision-2.5（下文简称 OV2.5）把这两次可能的遗漏分开处理。前者发生在视觉编码之前，后者发生在语言模型生成答案期间。项目在 12 月 20 日的发布记录中已列出报告、权重和代码。这里采用 12 月 24 日 arXiv 公告中的首版，分别核对两处干预。

实时解说可能错在没留下关键帧，也可能已经看见了却没及时开口。提高输入帧率只能直接改变第一个环节的可用信息。

<div id="mechanism" class="reading-point"></div>

## 把一秒钟交给语言模型

假设视频为 720 × 384 像素，每秒 30 帧。每个 48 × 48 的区域经过视觉编码和池化得到一个视觉词元，一幅画面有 15 × 8 = 120 个。逐帧输入每秒要花 3,600 个词元。均匀抽两帧只花 240 个，但发生在两帧之间的动作完全没有机会入选。

{% include paper-figure.html id="llava-onevision-2-5-fig-2" %}

OV2.5 在线时同样花 240 个视觉词元。第一张画布保留首帧，第二张由余下 29 帧各位置编码开销最大的块组成。视频解码器检查全部输入帧，语言模型每秒收到一对画布。若手在同一位置做了两次不同动作，这个位置在第二张画布上仍然只能留下一个瞬间。好处和代价来自同一条规则。

离线处理时，模型还可以根据全片各段的变化量分配画布。在线只有当前这一秒已经到达的帧可用。两种模式都要带上图块原来的行、列和时间，避免把拼接后的邻居当成原场景里的邻居。[Adaptive Peak-Canvas 的分配与选块](/blogs/vision-language/adaptive-peak-canvas/)给出了逐步演算。

## 让同一组权重学会看完再答和边看边答

{% include paper-figure.html id="llava-onevision-2-5-fig-3" %}

第 3 节从 OneVision-Encoder 和 Qwen3.5 出发，给出 4B、9B 两个版本。训练先冻结两端，用 55.8 万对图文训练连接器。接着放开视觉编码器，让它适应九个小块合成一个词元的输入，并加入部分经过上述处理的视频。第三步才联合训练全部参数，同一类视频会用不同的码率和画布预算编码。

长视频指令训练将序列扩到 100K，长视频占样本的 43%。最后用 128K 上下文混合离线与在线样本，流式交互占该阶段的 19%。在线样本按每次回复的触发时间截断，尚未完成的历史回答不提前出现。模型既要决定什么时候开口，也要学会在开口后给出答案。[分段焦点损失](/blogs/alignment/segment-balanced-focal-loss/)解释了为什么很容易预测的一串沉默不会一直主导训练。

<div id="comparison" class="reading-point"></div>

## 同样多的词元，证据留下了多少

第 5.2 节使用同一套 4B 架构、相同起点、79,800 条问答、相同数据顺序和随机种子，训练 4,497 步。每个视频的锚帧数和总画布数配平。在 512 条留出视频上，最后一个检查点有以下三种读法。困惑度越低，模型给参考答案的概率越高。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6 和第 5.2 节 · 4B 模型更换选块策略后，验证困惑度 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38897v1#page=13">图 6 和第 5.2 节 · 4B 模型更换选块策略后，验证困惑度 ↓ ↗</a></caption>
    <thead><tr><th scope="col">训练选块</th><th scope="col">验证选块</th><th scope="col">困惑度</th></tr></thead>
    <tbody>
      <tr><th scope="row">Readiness</th><td>Readiness</td><td>1.2297</td></tr>
      <tr><th scope="row">Readiness</th><td>APC</td><td>1.2243</td></tr>
      <tr><th scope="row">APC</th><td>APC</td><td>1.2177</td></tr>
    </tbody>
  </table>
</div>

前两行固定权重，只改验证输入，下降 0.0054。后两行固定验证方式，把训练也换成 APC，再降 0.0066。图 6 中 143 个检查点的同权重比较都指向同一个方向。这些检查点来自相互关联的训练过程，不能充当 143 次独立复现。

{% include paper-figure.html id="llava-onevision-2-5-fig-6" %}

{% include paper-figure.html id="llava-onevision-2-5-fig-7" %}

图 7 给了开头问题的一个实例。手势出现在第 59 至 66 秒。旧方法把 66 个名额花在 26 个位置上，预测区间跑到了第 100 至 102 秒。新方法覆盖 66 个位置，预测第 60 至 66 秒，交并比为 6/7。另一次固定候选和打分的回放中，同一个树叶位置被全局排序连续选了 13 次，逐位置选峰只选一次。

## 从看到一帧到说完一句

{% include paper-figure.html id="llava-onevision-2-5-fig-4" %}

模型决定回复时，解码分支读取此刻的上下文快照。主序列继续接收画面，等回答完成才把文字写回。第 5.3 节固定权重、vLLM、每帧 32 个视觉词元和单张 A800 80GB，报告三次运行的中位数。9B 模型在每秒输入 1 帧、生成 2,048 个词元时，串行的峰值帧延迟是 25.2 秒，并行时是 187 毫秒。

{% include paper-figure.html id="llava-onevision-2-5-fig-8" %}

这里计时的对象是新帧。已经开始生成的那句话仍然依据旧快照。若要在直播中纠正刚才的判断，还得测从新事实出现到第一条更正发出的时间。[并行接收与回答](/blogs/multimodal/fork-and-commit/)逐项拆开了图 8 的两种计时。

## 看得更密，什么时候仍然答得晚

OVO-Bench 用综合分观察视频理解和交互，ProactiveVideoQA 要求模型在有效时段主动回应。如果画面保留已经足够，两项排名还会一致吗？

<div class="evidence-scroll" role="region" tabindex="0" aria-label="报告表 2，整体视频理解与主动应答，分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.38897v1#page=11">报告表 2，整体视频理解与主动应答，分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">OVO-Bench</th><th scope="col">ProactiveVideoQA</th></tr></thead>
    <tbody>
      <tr><th scope="row">OV2.5 9B</th><td>72.0</td><td>37.2</td></tr>
      <tr><th scope="row">MOSS-VL-Realtime-11B</th><td>70.2</td><td>47.2</td></tr>
    </tbody>
  </table>
</div>

OVO-Bench 总分上 OV2.5 领先 1.8 分，ProactiveVideoQA 却落后 10 分。主动问答还依赖是否在有效时段作答。两个成品系统的采样配置不同，单看排名没法判断差距究竟出在视觉遗漏还是触发偏晚。

第 4 节还说明作者从多种输入配置中取最好成绩，选项提取可能误判时也会比较两种评分。要估计选块策略本身的效果，仍要回到同权重的困惑度对照。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保留相同输入与问题，先用标注时刻强制触发，再换回模型自己决定。比较答对率、首次触发偏差与重复回答次数。</p>

对于实时提醒，我会先找出模型错过的事件，检查事件画面能否在画布上找到，再看它何时触发回复。如果画面已经保留，才值得把训练重点移到[用文字练习等待与回答的 Imagining](/blogs/multimodal/imagining/)。本文核对原文和项目记录，复算词元预算与表中差值，未运行视频模型。

</div>
