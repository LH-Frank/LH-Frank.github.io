---
layout: post
title: "技术报告 Evaluation|REAL: Reward Modeling through Evidence-Linked Analysis of Lifelikeness in Generated Speech"
archive_title: "REAL-Judge｜四个合成器排序全对，逐句能听准多少？"
description: "用时间标记消融和人评票数，区分逐对偏好、系统相关性与胜率校准。"
topic: Evaluation
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /blogs/evaluation/real-judge/
---

Yaodong Song 等 · [REAL 原文 v1](https://arxiv.org/pdf/2611.12406v1) 第 2–4 节 · [Xing-Audio 总报告 v2](https://arxiv.org/pdf/2612.14389v2) 第 6.4 节 · [系统解读](/technical-reports/xing-audio/)

## Summary

如果要挑四个语音合成系统里最好的一个，REAL-Judge 排出的顺序与人评完全一致。把问题改成「同一句话的两个读法，哪一个更自然」，它在细粒度测试中的准确率为 65.36%。前者可以帮忙筛选候选系统。后者提醒我们，给某一句配音定稿时仍要听原声。

## 领域问题

「明天，不用等我」和「明天不用，等我」可以有完全一样的字。只要停顿换个位置，听感甚至意思就变了。若评委只说「第一段更好」，开发者不知道该改读音、节奏，还是说话人风格。若它给出一句听起来合理的解释，开发者又要确认问题是否真的出现在那一秒。

REAL 把时间位置、局部现象、受影响的维度和整段偏好放进同一份训练目标。这里最值得检查的是，给声音加上显式时间标记，究竟有没有让最终判断更准。

<div id="study" class="reading-point"></div>

## 研究动机

人给出的 A 或 B 可以用来筛掉结论相反的机器解释。但一个评委可能猜对了赢家，仍然指错停顿位置。作者让两个模型先独立听，再由协调者把不同意见落实到具体字或时间段。这样有机会在训练前追问证据，代价是每对候选可能需要多次模型调用。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="real-judge-fig-1" %}

训练数据来自 SpeechJudge 中筛选出的偏好对。REAL-Jury 让 Qwen3.5-Omni 和 Step-Audio-R1.1 各自分析同一对音频。Wav2Vec2 把两段声音分别对齐到参考文字。协调者 DeepSeek-V4-Pro 对分歧发起复查，每对最多调用模型 15 次。若最终偏好与人评不符，这对样本会被过滤。留下的 11,947 对样本带有结构化报告。

REAL-Judge 接着学习生成整份报告。作者冻结 MiMo-Audio-Instruct 主干，使用秩为 64 的 LoRA 做监督微调，默认每隔两秒在音频表示的有效边界插入时间标记。推理时只运行这个学生模型。这里的两秒是显式参照的间隔，音频序列仍保留区间内部的信息。

这也解释了为什么应把两件事分开测。偏好准确率告诉我们选对了几次，定位误差则要把评委指出的时间和人工标注的缺陷逐个对齐。仅过滤结论错的报告，不能保证留下的每个时间戳都对。

<div id="comparison" class="reading-point"></div>

## 实验分析

表 1、2 的 Standard 有 400 对，Fine 有 207 对。Fine 使用四个较强的合成系统。每对交给十位标注者独立比较，只保留票数至少 7 比 3 的结果。训练与 Fine 测试的参考文字、参考语音和合成系统均不重叠。下表用两组各自的微平均偏好准确率。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1、2 · 逐对偏好准确率 ↑，括号内是相对同一评委去除标记的百分点变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.12406v1#page=4">表 1、2 · 逐对偏好准确率 ↑，括号内是相对同一评委去除标记的百分点变化 ↗</a></caption>
    <thead><tr><th scope="col">评委或设置</th><th scope="col">Standard</th><th scope="col">Fine</th></tr></thead>
    <tbody>
      <tr><th scope="row">MiMo-Audio-Instruct</th><td>68.42%</td><td>53.95%</td></tr>
      <tr><th scope="row">REAL-Judge 去除标记</th><td>82.92%</td><td>63.77%</td></tr>
      <tr><th scope="row">每秒标记</th><td>83.00%（+0.08）</td><td>64.07%（+0.30）</td></tr>
      <tr><th scope="row">每两秒标记</th><td>84.43%（+1.51）</td><td>65.36%（+1.59）</td></tr>
      <tr><th scope="row">Qwen3.5-Omni</th><td>79.82%</td><td>67.63%</td></tr>
    </tbody>
  </table>
</div>

Fine 上相对主干的 11.41 个百分点涵盖了整套训练变化。单看时间标记这个开关，相差 1.59 个百分点。把标记插得更密也没有继续提高分数。作者提出，太频繁的标记可能切碎原有音频表征，表中的对照还不能确定原因。另一个值得注意的结果是 Qwen3.5-Omni 在 Fine 上高了 2.27 个百分点，两套测试选出的第一名不同。

### 排序正确时，胜率还会差多少

{% include paper-figure.html id="real-judge-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 4 与第 4.3 节 · 预测胜率减人工胜率，越接近零越准">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2611.12406v1#page=4">图 4 与第 4.3 节 · 预测胜率减人工胜率，越接近零越准 ↗</a></caption>
    <thead><tr><th scope="col">合成系统</th><th scope="col">偏差（百分点）</th><th scope="col">方向</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen3-TTS</th><td>−14.6</td><td>低估</td></tr>
      <tr><th scope="row">CosyVoice3</th><td>+0.7</td><td>高估</td></tr>
      <tr><th scope="row">VoxCPM2</th><td>+0.1</td><td>高估</td></tr>
      <tr><th scope="row">OmniVoice</th><td>+13.4</td><td>高估</td></tr>
    </tbody>
  </table>
</div>

四个系统按胜率排序完全一致，预测值与人评的皮尔逊相关系数为 0.96。但把最高和最低两行相减，模型把两者的胜率差压小了 28.0 个百分点。中间两行由原文的预测值与人评值相减得到，分别为 57.4% 减 56.7%、51.1% 减 51.0%。

为什么相关系数没有揭示这种误差？举一个极端例子，若把所有真实胜率先减半再加 25 个百分点，相关系数仍为 1，80% 和 20% 却会被预测为 65% 和 35%。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　对同一对样本平移局部停顿，单独记录胜者是否不变、报告的缺陷位置是否等距平移。</p>

所以用自动评委缩小候选范围时，可以先看系统排序。若要承诺「新版多赢十个百分点」，应回到同一批句子的盲听比较，保留票数接近的句子，再按停顿、重音和情绪标注失败位置。文中的线性变换仅为算例，未另做听评。
