---
layout: post
title: "技术报告 Evaluation|LIVoice-Simul Technical Report: 0.6B and 4B End-to-End Streaming Speech-to-Speech Simultaneous Translation Models"
archive_title: "FluentS2STBench｜怎样量出同传在半句话里停了多久？"
description: "按停顿位置和字符数手算 GAP，解释为什么换一个分母会改变两套同传系统的排名。"
topic: Evaluation
lang: zh-CN
date: 2026-12-18 00:00:00 +0800
permalink: /blogs/evaluation/fluent-s2st-bench/
---

Hao Guo 等 · [LIVoice-Simul 报告解读](/technical-reports/livoice-simul/) · [arXiv:2612.26159v1](https://arxiv.org/pdf/2612.26159v1) · 第 7.4 节、表 6、图 6

## Summary

一段同传开头等了两秒，之后一口气说完。另一段一秒就开口，却在一个词中间停了一秒。哪一段更快，取决于从哪里开始计时。FluentS2STBench 的 GAP 专门看开口后的停顿。第一段可以得零分，这仍然是最好的连续性得分。

## 领域问题

把一段译音转成文字，词序和语义都可能正确，听众却记得其中某句话被硬生生截成两半。原因很简单，转写文本里通常看不出声音何时断过。反过来，直接统计静音总时长，又会把换句、列举和缓冲区耗尽都混在一起。

[同传模型的 WAIT 动作](/blogs/multimodal/dual-path-gating-bridge/)也不能当成播放日志。模型在等下一块原声时，扬声器可能还在播放上一段。GAP 取的是听众那端的时间轴。

<div id="study" class="reading-point"></div>

## 研究动机

设想一次停顿长 0.95 秒。它出现在“我们今天讲到这里”之后，听起来像自然停顿。若它恰好劈开一个词，听众可能以为连接断了。第 7.4 节按语法位置给每个停顿预留不同的时间，超过的部分才计分。

| 停顿所在位置 | 容许时长（秒） | 停 0.95 秒时计入（秒） |
| --- | ---: | ---: |
| 词内 | 0.15 | 0.80 |
| 紧密相连的句法单元内 | 0.30 | 0.65 |
| 短语或分句边界 | 0.50 | 0.45 |
| 两句话之间 | 1.00 | 0 |

这些阈值是评测协议的选择。改变断词结果或边界分类，同一段录音就可能得出不同分数。上表首尾两行已经展示了最大的一档差别。

<div id="mechanism" class="reading-point"></div>

## 方法分析

先用语音活动检测找出播放过程中的静音，去掉开头等待和结尾空白，保留两段译音之间真实发生的等待。再把停顿位置与目标语转写对齐。每次停顿累加 `max(0, 时长 − 该位置容许时长)`，短暂停顿省下的时间不能抵消另一次长停顿。

{% include paper-figure.html id="livoice-simul-gap-definition" %}

接下来最容易算错。把一个子集内所有有效句子的超额静音相加，除以这些句子合计的非空白字符数，再乘 100。没有超额静音的有效句子也要计入分母。下列代码假定已经筛掉无效测量，每个元素存一条译文的字符数和一组“实测时长、容许时长”。

```python
def gap(rows):
    seconds = 0.0
    chars = 0
    for n, pauses in rows:
        chars += n
        seconds += sum(max(0, p - limit) for p, limit in pauses)
    return 100 * seconds / chars if chars else None
```

用两句短材料就能看到分母的影响。A 在 20 字符的短句中出现一次 0.95 秒的词内停顿和一次 0.70 秒的分句停顿，共超时 1 秒。80 字符的长句从头到尾都很连贯。B 的短句没有超时，长句超时 1.6 秒。两套系统的两句译文长度在这里设为相同。

| 系统 | 短句折算到每百字符 | 长句折算到每百字符 | 逐句等权平均 | 论文的 GAP |
| --- | ---: | ---: | ---: | ---: |
| A | 5.0 | 0 | 2.5 | 1.0 |
| B | 0 | 2.0 | 1.0 | 1.6 |

逐句平均偏向 B，按字符汇总偏向 A。前一种算法让短句里的每个字符占了长句字符四倍的权重。部署到大量短指令的场景，可以另报短句的表现，同时保留原论文算法以便横向比较。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 6 覆盖 RealSI 两个方向、ACL 60/60 一个方向和 FLEURS 十个方向。按每行可用系统重新排序，LIVoice-Simul 4B 拿到两次第一、十次第二和一次第三。两个第一都在译入韩语时取得。它在 FLEURS 英译中为 2.5975，排在 Qwen3.8-LiveTranslate 的 1.0732 和 Seed LiveInterpret 2.0 的 2.4967 之后。后者只参加了部分方向，每行的比较对象会变。

### 把输入块放大会更连贯吗

第 9.1 节固定 4B 权重和最大概率读写策略，在 11 个子集上调整步长。下表取作者对图 6 的两组读数，单位均为秒／百个非空白字符。

{% include paper-figure.html id="livoice-simul-fig-6" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="FLEURS · 固定读写策略，GAP 为每百个非空白字符的超额停顿秒数 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.26159v1#page=16">FLEURS · 固定读写策略，GAP 为每百个非空白字符的超额停顿秒数 ↓ ↗</a></caption>
    <thead><tr><th scope="col">方向</th><th scope="col">640 毫秒</th><th scope="col">1,920 毫秒</th><th scope="col">绝对变化</th><th scope="col">相对变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">韩译中</th><td>4.8069</td><td>4.4370</td><td>−0.3699</td><td>−7.7%</td></tr>
      <tr><th scope="row">英译日</th><td>0.5406</td><td>1.2717</td><td>+0.7311</td><td>+135.2%</td></tr>
    </tbody>
  </table>
</div>

步长扩大到三倍，两个方向的变化恰好相反。表 6 同样使用 1,920 毫秒步长，韩译中和英译日却是 2.9375 和 1.9570。区别在于这两行主实验把写出阈值设成了 0.2。若把主表的数直接接到消融曲线上，就同时换了步长和读写策略。

英译日的相对增幅显得很大，原因之一是起点只有 0.5406 秒。若要跨方向汇总，应先明确按句子、字符还是语种分配权重。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保留同一段声音和停顿，只更换标点切分器，测 GAP 排名是否稳定。若翻转，需同时报告边界识别误差。</p>

GAP 还有两个盲区。一个系统即使等到原声快结束才开口，只要后来没有卡顿，照样可以得零分。另一个系统若重复译出许多词，分母变大也可能稀释同样的停顿。比较时要保留方向、首音、收尾和翻译质量。在真实听评中还可以把同一段静音挪到不同语法位置，检验听众排序是否跟着变化。这里复算了表格和示例，没有做听评。
