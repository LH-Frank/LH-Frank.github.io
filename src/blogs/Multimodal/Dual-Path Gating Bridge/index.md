---
layout: post
title: "技术报告 Multimodal|LIVoice-Simul Technical Report: 0.6B and 4B End-to-End Streaming Speech-to-Speech Simultaneous Translation Models"
archive_title: "双路门控与流式训练｜一句话分三次翻译，语调怎样接上？"
description: "从 WAIT、WRITE 到 FILL，追踪同传模型如何标注可提交的短语、合成连续语音并分五步训练。"
topic: Multimodal
lang: zh-CN
date: 2026-12-18 00:00:00 +0800
permalink: /blogs/multimodal/dual-path-gating-bridge/
---

Hao Guo 等 · [LIVoice-Simul 报告解读](/technical-reports/livoice-simul/) · [arXiv:2612.26159v1](https://arxiv.org/pdf/2612.26159v1) · 第 3 至 5 节

## Summary

把“请把这份材料”“交给明天来访的”“三位代表”分三次送进语音合成器，最容易听出拼接痕迹的地方是“的”。说到这里，听众还在等一个名词。如果语调已经收住，后面的“三位代表”听起来就像另起了一句。

LIVoice-Simul 的训练做了两次不同的切分。先按已经听到的原声决定哪些词可以提交，再让连续短语共享一次合成的语调。文字可以分批确定，声音仍然有机会连起来。

## 领域问题

[Qwen3-Omni](/technical-reports/qwen3-omni/) 已经把理解和发声分给 Thinker 与 Talker。同传给这个接口额外加了一条约束。输入每隔一段时间就会增长，前半句可能对应好几种译法。Thinker 需要用新证据修正判断，Talker 却只能往听众耳朵里继续送声音。

以 “She took a seat near the bank of the river” 为例。听到 bank 时，如果系统已经把“银行”播出，再送入 river 也只能补救。可它早就能安全地译出“她坐了下来”。对整句统一设一个等待时长，很难同时利用这两条信息。

<div id="study" class="reading-point"></div>

## 研究动机

先决定一段文字有没有资格发声，再决定怎样发声。前一问需要知道原文中决定译法的证据何时出现。后一问需要知道当前短语是不是接着上一个短语说下去。

如果按固定间隔切开整句译文，很容易要求模型在 river 出现前就预测“河岸”。如果把每个片段独立送去合成，训练样本里就会反复出现“提交结束，语调收尾”。这两种偏差分别来自标签和声音，光改模型结构很难消除。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 哪些位置能影响声音

{% include paper-figure.html id="livoice-simul-fig-2" caption="橙色方块是已提交的译文，黄色方块是 Thinker 隐状态，蓝色方块是两者经过门控融合的结果。虚线上的 WAIT 和 FILL 控制何时交还发言权。" %}

第 3 节图 2 有三个动作。WAIT 让 Thinker 继续听，WRITE 提交已经确定的译文，FILL 由 Talker 在非末段生成结束时发出，把控制权交还。FILL 不需要通过连接两端的门控层。它也没有规定插入多少毫秒的静音。

对已提交的第 i 个词元，式 (1)、(2) 取两路信息。一路将 Thinker 隐状态投影为向量 g，另一路用独立的词嵌入表取出当前词，再投影成 t。把 g 和 t 拼接后做线性变换与 sigmoid，得到逐维开关 a。送往 Talker 的条件为 `m × RMSNorm(g + a ⊙ t)`。其中 m 只在提交的译文位置为 1。

| 位置 | 掩码 m | 送往 Talker 的内容 |
| --- | ---: | --- |
| 新音频块 | 0 | 留在 Thinker 中供后续判断 |
| WAIT | 0 | 不新增发声条件 |
| WRITE 所提交的译文词元 | 1 | 保留上下文，再逐维加入词向量 |
| 其他控制标记 | 0 | 不作为译文朗读 |

可以在纸上算一行。设 g 为 (2, 1)，t 为 (2, −2)，门值为 (0.25, 0.75)。相加得到 (2.5, −0.5)。忽略小常数，令归一化增益为 1，两维同除以 √3.25，结果约为 (1.387, −0.277)。若 m 为 0，该位置的条件整体归零。门值回答词向量加多少，掩码回答这个位置能不能过。这个二维例子只用来检验公式。

### 一段语音如何得到三类标签

{% include paper-figure.html id="livoice-simul-fig-3" %}

第 4.2 节先让语言模型把整句翻译改写成适合同传的短语，为每段标出最短的必要原文前缀。再用强制对齐找到对应时刻，把它落到 640 毫秒的原声窗口上。证据够了就标 WRITE，还不够就标 WAIT。

接着把相邻短语一起合成，再将语音单元对齐回各次提交。下一组合成还会参考前面已生成的目标语音。这样开头例子里“的”后面接着名词的语调，就能保留在前一段的末尾。实际推理时，声学后端从已经到达的原声中取说话人参考，不需要取得未来的目标语音。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.3、5.1 节 · 按训练阶段整理输入和更新对象">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.26159v1#page=7">第 4.3、5.1 节 · 按训练阶段整理输入和更新对象 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">主要输入</th><th scope="col">更新重点</th></tr></thead>
    <tbody>
      <tr><th scope="row">1</th><td>多语种文本和语音</td><td>Talker 学离散语音单元</td></tr>
      <tr><th scope="row">2</th><td>原声、离线译文</td><td>音频投影和 Thinker 学翻译</td></tr>
      <tr><th scope="row">3</th><td>文本转语音样本</td><td>门控，再加入 Talker</td></tr>
      <tr><th scope="row">4</th><td>原声、译文、译音</td><td>门控、投影和两端模型</td></tr>
      <tr><th scope="row">5</th><td>流式轨迹</td><td>LoRA、门控和控制标记嵌入</td></tr>
    </tbody>
  </table>
</div>

第一阶段只要求 Talker 从文字预测语音单元。第三阶段固定理解端，先让门控学会递交条件，再联合更新 Talker。第四阶段又先预热门控，随后让投影层、理解与发声两端参与联合训练。第五阶段才切到流式轨迹，主干和音频投影保持冻结，两端分别更新 LoRA。

据第 4.3、5.1 节，多语种语音合成数据约 19.1 万小时，在阶段 1 和 3 复用。离线语音译文、离线语音互译和流式轨迹分别约 17 万、15.4 万和 1.6 万小时。这些是各数据池的规模，不能把五个阶段相加当成互不重复的录音。最后一步将动作、增量文本和语音单元的交叉熵相加。

<div id="comparison" class="reading-point"></div>

## 实验分析

怎样确认语调确实延续了？第 7.5 节先去掉播放等待，拼接生成的语音，再比较译音和原声的韵律。为了扣除“任意两段演讲都可能有点像”的影响，作者用匹配原声的得分减去配错原声的得分，得到 AutoPCP Δ。

RealSI 中译英可以固定评测方向，以 Qwen3.8-LiveTranslate 检查模型之间的韵律差距。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7，RealSI 中译英">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.26159v1#page=15">表 7，RealSI 中译英 ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">AutoPCP 差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen3.8-LiveTranslate</th><td>0.548</td></tr>
      <tr><th scope="row">LIVoice-Simul 4B</th><td>0.549</td></tr>
    </tbody>
  </table>
</div>

LIVoice-Simul 4B 在 RealSI 英译中和 ACL 60/60 英译中分别得到 0.594 和 0.631。中译英两套系统只差 0.001，缺少足以解释这个差距的不确定性估计。播放时等不到下一段造成的空白已经被剪掉，要评估听众实际等了多久，还要看 [GAP](/blogs/evaluation/fluent-s2st-bench/)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保持译文、说话人与播放队列固定，把上下文通道置零。若跨段语调先变而停顿时间不变，支持桥在传递韵律信息。</p>

若只想验证开头那个“的”，可以固定译文、提交时刻和说话人，分别用逐段合成和连续合成的数据训练，再让听众判断边界处是否像一句话已经结束。随后固定数据，单独去掉词向量分支，检查同一批样本的错读率。报告的整系统比较无法分离这两项贡献，本文没有执行这两组训练。
