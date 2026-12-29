---
layout: post
title: "技术报告 Multimodal|SherryOmni: How Far Can One GPU Take You? Parameter-Efficient Adaptation of Qwen4 for Spoken Dialogue"
description: "复算 1,495 万个接口参数，追踪转写、教师前缀蒸馏和部署顺序，再以保留集和精度对照检查结论。"
archive_title: "SherryOmni｜给 Qwen4 接上语音，为什么应该先查输入顺序？"
topic: Multimodal
lang: zh-CN
date: 2026-12-29 00:00:00 +0800
permalink: /blogs/multimodal/sherryomni/
---

José Carlos García Ortega、Marta Barea-Sepúlveda，Valendra Tech · [arXiv:2612.40932v1](https://arxiv.org/abs/2612.40932v1) · [原文 PDF](https://arxiv.org/pdf/2612.40932v1) · 2026 年 12 月 24 日提交

## Summary

同一套权重，语音 BBH 从 771/1,000 提高到 933/1,000。研究者改的是服务端解释混合消息的方式。原来的解析器无论收到哪种排列，都把音频放在前面。直到他们用两条次序相反的输入检查分词结果，才发现请求里的顺序丢了。

这是 Valendra Tech 的独立预印本。文中冻结的 [Qwen4-35B-A3B](/technical-reports/qwen4-35b-a3b/) 已经经过团队此前的适配。单张 96 GB RTX PRO 6000 Blackwell 承担本轮语音接口训练，之后又用于推理。预训练和此前的语言模型适配没有计入这次单卡实验。

## 领域问题

用户说出一个人名，系统可以先转写再回答，也可以把语音表示直接送进语言模型。前者提供可检查的中间文本，后者能避开一次显式解码。怎样知道直接输入保住了原本读文字能答对的问题？

<div id="study" class="reading-point"></div>

## 研究动机

假设文字答对 439 题，语音答对 416 题。损失了 23 题吗？表 2 在 OpenBookQA 的 S320 行同时给出两种输入都答对的题数 411。于是文字对而语音错的有 28 题，反过来有 5 题，净差才是 23。只看净值会低估需要排查的失败样本。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="sherryomni-fig-2" %}

**编码器。** 16 kHz 单声道输入 Cohere Transcribe 2.0 的 48 层编码器，每秒约产生 12.5 个 1,280 维状态。每层的 Q、K、V、O 投影各接一个秩 8 的 [LoRA](/blogs/alignment/lora/)，支路计算 2BAx。总计 48 × 4 × 2 × 1,280 × 8 = 3,932,160 个参数。转写解码器的文本与 CTC 预测均不送入语言模型。

**相邻帧配对和投影。** 两帧拼成 2,560 维向量，末帧落单则补零。RMS 归一化后，第一层分出两组 1,536 维向量，SiLU 门逐元素调制内容，再归一化并投到 2,048 维。输出再经归一化、乘 0.0115。两块无偏置矩阵与三个归一化向量共 2,560 × 3,072 + 1,536 × 2,048 + 2,560 + 1,536 + 2,048 = 11,016,192 个参数。加上编码器支路，首阶段共更新 **14,948,352** 个。

**语言输入和输出。** 预填充时，每个投影向量替换一个音频占位符的嵌入，平行的 n-gram 查表仍读占位符 ID。输出端另一个进程接收已确定的可见文字，SherryTalker 预测 16 组声学编码，Code2Wav 合成 24 kHz 音频。首个音频包、扬声器播放、用户打断后停止播放是三个不同的时刻。

**转写与蒸馏。** 第一步用 LibriSpeech 的 24,000 段录音训练 6,000 步，预测转写与结束标记。第二步冻结适配后的编码器，只更新投影。相同语言权重读文字时当教师，听合成语音时当学生。两侧共享教师已经写出的前缀，每条最多比较 64 个位置。

式 5 在每个位置只保留教师分数最高的 128 个词元，双方的分数都除以 1.2 后在这个集合内重新归一化。把两份分布各自到平均分布的 KL 散度取平均，得到 Jensen–Shannon 散度。即使学生原来把很多概率给了集合外的词，重新归一化后也可能与教师一致。训练还看不到学生自己写错前缀后会怎样继续。

{% include paper-figure.html id="sherryomni-fig-3" %}

作者先走 64 步，再换一组问题、重启优化器走 256 步，累计得到 S64 和 S320。后一段首尾各 32 步的平均散度从 0.0473 降至 0.0406，转写验证损失从 0.1231 升至 0.1271。两段训练窗口里的问题不同，判断迁移效果需要另外留题。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 先保留转写级联这个对照

表 5 固定语言主干，比较先转写再答、直接送入不同帧率、以及进一步蒸馏。BBH 是 VoiceBench 四类口语推理题中的 160 题先导集，OBQA 是 455 道口语 OpenBookQA。两者都按答对题数计。最后两列取自表 9 的对齐训练，峰值指已分配显存。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 及表 9 · 低推理档，未加体育专项提示。题数越高越好，用时和显存越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.40932v1#page=8">表 5 及表 9 · 低推理档，未加体育专项提示。题数越高越好，用时和显存越低越好 ↗</a></caption>
    <thead><tr><th scope="col">路径</th><th scope="col">BBH / 160</th><th scope="col">OBQA / 455</th><th scope="col">对齐秒数</th><th scope="col">峰值 GiB</th></tr></thead>
    <tbody>
      <tr><th scope="row">转写后回答</th><td>139</td><td>431</td><td>—</td><td>—</td></tr>
      <tr><th scope="row">12.5 Hz，6,000 步</th><td>141</td><td>410</td><td>22,276.61</td><td>80.04</td></tr>
      <tr><th scope="row">6.25 Hz，6,000 步</th><td>143</td><td>418</td><td>19,919.58</td><td>77.21</td></tr>
      <tr><th scope="row">6.25 Hz，S320</th><td>148</td><td>416</td><td>—</td><td>—</td></tr>
    </tbody>
  </table>
</div>

相同训练步数下，保留全帧的转写验证损失更低，0.1090 对 0.1229，但两组问答各少对 2 和 8 题。S320 在 BBH 先导集比级联多对 9 题，在 OBQA 少对 15 题。若目标是常识选择题，去掉转写这一步仍需额外证据。训练用时见[原表 9](https://arxiv.org/pdf/2612.40932v1#page=11)，每个帧率只跑了一次。

### 换成未参与选型的题

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · 固定编码器状态、提示和低档贪心解码，配对比较答对数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.40932v1#page=9">表 6 · 固定编码器状态、提示和低档贪心解码，配对比较答对数 ↗</a></caption>
    <thead><tr><th scope="col">保留任务</th><th scope="col">文字</th><th scope="col">对齐 6,000 步</th><th scope="col">S320</th><th scope="col">正确率变化，百分点</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMSU 192 题</th><td>172</td><td>154</td><td>148</td><td>−3.13</td></tr>
      <tr><th scope="row">SD-QA 352 段</th><td>99</td><td>89</td><td>87</td><td>−0.57</td></tr>
    </tbody>
  </table>
</div>

MMSU 选 12 个学科各 16 题。S320 修好 7 题，又错掉 13 题。按两个方向变化的 20 题复算双侧精确 McNemar 检验，p 约 0.263，未达到预设优胜标准，也不能据此宣布两者等效。SD-QA 用 32 个问题各录 11 种口音，短答案需归一化后精确匹配。同题录音共享语义，不能当成 352 个独立问题。文字控制本身也只命中 99 段。

### 部署时，先检查顺序，再比较精度

[第 10 节的顺序检查](https://arxiv.org/pdf/2612.40932v1#page=13)发生在后续训练得到的 transfer210 第 1,000 步，和上面的 S320 属于不同阶段。服务端自动探测选择了 `string`，改用 `openai` 内容格式后能保留两种排列。权重未变，BBH 修正 198 题，同时新增 36 道错题，净增 162 题。再看表 15，融合并导出后从 933 到 938，净增 5 来自 23 道修正和 18 道退步。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 16 · 同版执行器重测，正确题数越高越好，快照和首包中位数越小越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.40932v1#page=16">表 16 · 同版执行器重测，正确题数越高越好，快照和首包中位数越小越好 ↗</a></caption>
    <thead><tr><th scope="col">构建</th><th scope="col">BBH / 1,000</th><th scope="col">OBQA / 455</th><th scope="col">MMSU / 300</th><th scope="col">快照 GB</th><th scope="col">首个 PCM，毫秒</th></tr></thead>
    <tbody>
      <tr><th scope="row">BF16</th><td>937</td><td>418</td><td>235</td><td>122.75</td><td>653</td></tr>
      <tr><th scope="row">FP8</th><td>932</td><td>422</td><td>221</td><td>70.08</td><td>507</td></tr>
      <tr><th scope="row">NVFP4</th><td>920</td><td>422</td><td>229</td><td>55.99</td><td>491</td></tr>
    </tbody>
  </table>
</div>

表 16 的 BF16 对照是重测的 937，不能挪用表 15 首次运行的 938。与这组对照相比，NVFP4 快照缩小 54.4%，BBH 少对 17 题，OBQA 多对 4 题。快照是磁盘容量，时间列来自每个版本六次探针，均不能替代显存峰值或多人对话的尾延迟。这里比较推理构建，训练时压缩冻结权重的机制见 [QLoRA](/blogs/alignment/qlora/)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　为同一段语音分别构造文字在前和音频在前的请求，先对照序列化后的占位符位置，再固定正确顺序切换投影层。把专名识别错误、选项格式错误和答案变化分别记录，按问题而非录音重采样。本文复算了参数量和配对统计，未运行模型或合成语音。</p>
