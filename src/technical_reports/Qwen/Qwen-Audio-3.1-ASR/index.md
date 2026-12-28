---
layout: page
title: "技术报告 Qwen|Qwen-Audio-3.1-ASR Technical Report"
description: "比较历史转写与分级热词对生僻词的影响，核对 Flash 和 Next 在四套多说话人数据上的差异。"
model: Qwen
lang: zh-CN
date: 2026-12-16 00:00:00 +0800
permalink: /technical-reports/qwen-audio-3-1-asr/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Alibaba Token Foundry · [arXiv:2610.28711v1](https://arxiv.org/abs/2610.28711v1) · 2026-10-20 · [原文 PDF](https://arxiv.org/pdf/2610.28711)

<div id="study" class="reading-point"></div>

“只能第八个模式”和“只能 debug 模式”听起来相似。报告表 5 里，前文已经提过这个模式的名字。把同一场会话先前的转写交给模型，它把“第八个”改回了 debug。这个例子有个容易忽略的前提，前一次识别得对。

如果第一次就写错了，后续几十次提及会不会一起出错？这正好把这份报告的两条线索串起来。一条是模型怎样学会使用外部提示，另一条是怎样评估它有没有用错提示。

<div id="mechanism" class="reading-point"></div>

## 从声音到带条件的文本

{% include paper-figure.html id="qwen-audio-3-1-asr-fig-3" %}

第 2 节的解码器同时接收音频嵌入、任务指令和可选文字条件。音频编码器保留声音线索，适配器把这些线索送进语言模型。要求逐字转写时，历史记录和候选词能帮助确定同音词的写法。要求标出说话人时，模型还得从音频里判断声音何时换人。

{% include paper-figure.html id="qwen-audio-3-1-asr-fig-7" %}

第 3.2 至 3.4 节交代了这些能力如何汇合。音频语言模型预训练阶段使用约两千万小时的多语言数据，冻结预训练的音频编码器，联合优化适配器和解码器。随后约一百万小时的高质量数据用于调整语言、方言和任务分布。监督微调时，训练样本开始明确规定哪些文字可以参考，以及输出应保留逐字稿还是清理口误。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.4 节 · 三种上下文在监督微调中的作用">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.28711v1#page=7">第 3.4 节 · 三种上下文在监督微调中的作用 ↗</a></caption>
    <thead><tr><th scope="col">条件</th><th scope="col">信息来源</th><th scope="col">怎样使用</th></tr></thead>
    <tbody>
      <tr><th scope="row">历史转写</th><td>同一会话的识别记录</td><td>只读取过去轮次</td></tr>
      <tr><th scope="row">热词 P0</th><td>高可信候选</td><td>匹配参考转写后提高优先级</td></tr>
      <tr><th scope="row">热词 P1</th><td>较宽的候选池</td><td>写入指令，偏好弱于 P0</td></tr>
    </tbody>
  </table>
</div>

真实会话按时间排序，合成训练样本还故意加入冲突、嘈杂和空白历史。两个热词名单也都能进入指令。这里的优先级来自构造样本时的语义匹配，P1 保留没能明确匹配、但仍可能出现的实体。

这里有一个训练与使用之间的差别。制作训练样本时可以核对参考转写，部署前只有通讯录、议程和历史识别结果。能否提前把真正需要的名字放进 P0，直接影响这项能力的实用价值。

{% include paper-figure.html id="qwen-audio-3-1-asr-fig-8" %}

<div id="comparison" class="reading-point"></div>

## 热词表能帮多少忙

表 4 统计给定类别的热词召回率。下表摘取非流式 Qwen-Audio-3.1-ASR 的四行，增量用百分点表示。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 固定实体类别与优先级，热词召回率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.28711v1#page=24">表 4 · 固定实体类别与优先级，热词召回率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">术语类别</th><th scope="col">未加热词</th><th scope="col">加入热词</th><th scope="col">增量</th></tr></thead>
    <tbody>
      <tr><th scope="row">人名 P0</th><td>62.12%</td><td>99.43%</td><td>+37.31</td></tr>
      <tr><th scope="row">学科术语 P0</th><td>69.36%</td><td>99.42%</td><td>+30.06</td></tr>
      <tr><th scope="row">学科术语 P1</th><td>88.46%</td><td>95.31%</td><td>+6.85</td></tr>
      <tr><th scope="row">AI 实体 P0</th><td>88.22%</td><td>99.39%</td><td>+11.17</td></tr>
    </tbody>
  </table>
</div>

同一行的前后差回答的是提供热词后能多找回多少。P0 和 P1 的学科术语在不给词表时就有不同的召回率。用 30.06 减 6.85 来估算同一个词从 P1 升到 P0 的效果，会把词本身的难度差异算进去。

更贴近会议的检验是固定音频，把同一姓名依次放在 P0、P1 或表外，再加入同音的干扰姓名。另选一组从未提过这些姓名的录音，统计每小时多插入多少次。将历史转写中的第一次提及分别写对和写错，就还能测到错误是否跨轮延续。这是待验证的设计，表 5 的订正案例没有给出这种错误率。

## 谁说的和说了什么，排名会分开

{% include paper-figure.html id="qwen-audio-3-1-asr-fig-5" %}

用第 2.4 节的命名，结果表中未带后缀的 ASR 指非流式 Flash。Flash 和 Next 都支持标说话人的转写。第 3.4.2 节为[说话人编号和时间戳](/blogs/multimodal/speaker-diarized-asr/)设置不同的训练方式。强化学习进一步按发言时间、各人的转写和带时间约束的词对齐打分，之后按任务给学生生成的回答分配专门的蒸馏教师。

表 7 将测试录音切成约四分钟的片段。DER 衡量谁在什么时间说话，cpWER 则按说话人拼接转写并寻找错误最少的配对。下表各格依次列出 Flash 和 Next，单位为百分比，越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · 两种错误率均越低越好。列出 Flash → Next 及百分点变化">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.28711v1#page=27">表 7 · 两种错误率均越低越好。列出 Flash → Next 及百分点变化 ↗</a></caption>
    <thead><tr><th scope="col">数据集</th><th scope="col">DER</th><th scope="col">cpWER</th></tr></thead>
    <tbody>
      <tr><th scope="row">AISHELL-4</th><td>3.26 → 2.70（−0.56）</td><td>15.02 → 13.51（−1.51）</td></tr>
      <tr><th scope="row">AliMeeting-test</th><td>2.11 → 2.15（+0.04）</td><td>15.78 → 12.04（−3.74）</td></tr>
      <tr><th scope="row">MLC-SLM</th><td>1.80 → 1.78（−0.02）</td><td>12.35 → 12.60（+0.25）</td></tr>
      <tr><th scope="row">MagicData-RAMC</th><td>3.08 → 3.18（+0.10）</td><td>13.32 → 13.58（+0.26）</td></tr>
    </tbody>
  </table>
</div>

两个指标分别统计，Next 都赢了两组。换成一场会议同时要求时间归属和逐人转写都更准，只有 AISHELL-4 满足。AliMeeting-test 的 cpWER 降了 3.74 个点，DER 却高了 0.04 个点，MLC-SLM 刚好相反。表中没有这些小差值的置信区间。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让两个说话人各读一个相近专名，再故意交换热词优先级。分别测错词和错归属，检查提示会不会压过声学证据。</p>

还有两个容易串用的数字。表 6 的 100 毫秒首字延迟属于 Flash-Message 的流式显示。表 7 的说话人结果来自非流式接口。另一份 [Captioner 报告](/technical-reports/qwen-audio-3-1-captioner/)虽然也测 AISHELL-4，却单独说明了片段筛选条件。要给同一款会议产品定指标，需要分别测首屏文字、最终逐人稿，以及错误热词进入最终稿的频率。

</div>
