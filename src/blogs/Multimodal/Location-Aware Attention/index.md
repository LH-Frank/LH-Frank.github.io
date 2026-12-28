---
layout: post
title: "技术报告 Multimodal|Attention-Based Models for Speech Recognition"
description: "从上一轮的注意力分布推到下一帧，分开看 TIMIT 短句音素错误率、强制对齐和自由解码。"
archive_title: "位置感知注意力｜一句话重复十一遍，模型读到哪儿了？"
topic: Multimodal
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/multimodal/location-aware-attention/
---

Jan K. Chorowski 等 · [NIPS 2015 Spotlight 议程](https://neurips.cc/archive/2015/Schedule%3Ftype=Spotlight.html) · [会议论文](https://proceedings.neurips.cc/paper_files/paper/2015/hash/1068c6e4c8051cfd4e9ea8072e3189e2-Abstract.html) · [会议版 PDF](https://proceedings.neurips.cc/paper_files/paper/2015/file/1068c6e4c8051cfd4e9ea8072e3189e2-Paper.pdf)

## Summary

同一句话在录音中出现了三次。听到第二次开头时，模型如何知道第一遍已经结束？Chorowski 等人让注意力读取上一轮对齐的位置，再根据当前发音选择新位置。短句测试上，完整方案将音素错误率从 18.7% 降到 17.6%。把录音拼长，两个模型出错的方式比这一分多的差距更有意思。

## 领域问题

编码器把每一帧转换为带上下文的向量。解码器每输出一个音素，就给整段录音的各帧打分，归一化后加权读取。假设两个位置的编码恰好相同，解码器当前状态也固定，式 7 的内容打分就会给它们相同的分数。

真实的双向循环网络会把邻近发音编码进去，所以重复并不必然导致失败。图 3 专门展示了一个反例，纯内容模型正确区分了短句里重复的音素组合。真正的压力测试需要把重复放到比训练样本更长的序列里。

<div id="study" class="reading-point"></div>

## 研究动机

只预测“往右再走几帧”也有风险。同一个音素在不同语速下持续时间不同。更自然的分工是利用上一轮的注意力给出位置线索，让当前的声学内容决定落点。这样既保留停留或回看的能力，也能区分远处的相似片段。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="location-aware-attention-fig-1" %}

式 8 在上一轮沿时间轴排列的注意力权重上做一维卷积。每个候选帧得到一组向量特征，描述附近上次受关注的程度。式 9 把这些特征与解码器状态、当前帧的编码分别投影，相加后经过双曲正切函数，再得到一个标量分数。实验使用 10 个宽度为 201 的卷积核。

{% include paper-figure.html id="location-aware-attention-fig-3" %}

举一个单核例子。上一步五帧权重为 `[0, 0.1, 0.8, 0.1, 0]`，若让特征读取左邻的权重，第四帧得到 0.8，第二帧得到 0。两帧即使听起来一样，打分网络也有信息可以区分它们。这个手设滤波器演示了相对位置，实际卷积核由训练学习。

还有两个看似相反的操作。窗口以先前注意力的中位位置为中心，排除远处无关的帧。平滑则将窗口内分数先过 sigmoid 再除以总和，减少单帧独占。以 4 和 2 两个分数为例，softmax 给第一帧约 88.1%，归一化 sigmoid 只给约 52.7%。一个缩小搜索范围，另一个保留邻近帧的共同证据。

<div id="comparison" class="reading-point"></div>

## 实验分析

TIMIT 实验用 462 位说话人训练，50 位开发集说话人用于早停，核心测试集 24 人。训练使用 61 种音素并加入结束符，评分映射到 39 类。表 1 的音素错误率越低越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · TIMIT 音素错误率 ↓，括号为较上一行变化的百分点">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2015/file/1068c6e4c8051cfd4e9ea8072e3189e2-Paper.pdf#page=6">表 1 · TIMIT 音素错误率 ↓，括号为较上一行变化的百分点 ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">开发集</th><th scope="col">核心测试集</th></tr></thead>
    <tbody>
      <tr><th scope="row">只看内容</th><td>15.9%</td><td>18.7%</td></tr>
      <tr><th scope="row">加位置卷积</th><td>16.1%（+0.2）</td><td>18.0%（−0.7）</td></tr>
      <tr><th scope="row">再加平滑</th><td>15.8%（−0.3）</td><td>17.6%（−0.4）</td></tr>
    </tbody>
  </table>
</div>

卷积一步使测试错误率相对下降约 3.7%，平滑相对前一行再降约 2.2%。表后文字中的 5.9% 与从首行到末行的总相对降幅吻合。若看绝对变化，合计下降 1.1 个百分点。

两次改动在测试集上方向一致，位置卷积却使开发集误差略升。音素错误率把插入、删除和替换合在一起，很难区分局部识别失误与整段跳回。需要把解码器放到更容易迷路的条件下。

{% include paper-figure.html id="location-aware-attention-fig-4" %}

第 5.1 节把同一句反复拼接，或将不同句随机拼接，最长达到 15 句。研究者直接喂给解码器正确音素，检查至少 90% 的权重是否落在真值区间两侧各扩 20 帧的范围内。这样可以先排除“上一音素预测错了”的干扰。失败时，纯内容模型可能跳到录音尾部来回循环。带位置特征的模型则可能把注意力分得太散，找不到明确落点。

读图 4 时要注意一个原图中的矛盾。图顶端写的是错位音素数，纵轴写的却是正确对齐数。这里按纵轴和第 5.1 节的文字解释。看最左列、没有额外窗口限制时，纯内容模型在重复同一句时能跟到约 120 个音素，混合不同句子时约 150 个。引入位置卷积后可到约 200 个音素，但一旦失败，整条序列上可能几乎没有正确对齐的位置。

### 由模型自己接着读，还能跟到哪里

{% include paper-figure.html id="location-aware-attention-fig-5" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 4、5 与第 5 节 · 两项长序列试验的条件和评价标准">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2015/file/1068c6e4c8051cfd4e9ea8072e3189e2-Paper.pdf#page=8">图 4、5 与第 5 节 · 两项长序列试验的条件和评价标准 ↗</a></caption>
    <thead><tr><th scope="col">测试</th><th scope="col">解码前缀</th><th scope="col">长度</th><th scope="col">指标</th></tr></thead>
    <tbody>
      <tr><th scope="row">强制对齐</th><td>正确音素</td><td>最多 15 句</td><td>对齐正确的音素数 ↑</td></tr>
      <tr><th scope="row">自由解码</th><td>模型的输出</td><td>最长报告到 11 句</td><td>音素错误率 ↓</td></tr>
    </tbody>
  </table>
</div>

图 5 的实线表示混合不同的句子，虚线表示重复同一句子。纯内容基线在几句之后就超出了纵轴范围，不能把消失的曲线读成零错误。加入位置特征后，两种模型配合较宽窗口，都能解码由 11 条测试语句拼出的录音，音素错误率约 20%。自由解码需要承受自己前几步的错误，所以不能拿强制对齐的 15 句作为它的实测上限。人工拼接的 TIMIT 也没有覆盖多人抢话。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　拼接长度保持一致，比较完全重复、同一人不同句和不同人不同句，另记首次跳回的帧距与连续漏掉的音素数。</p>

后来的 [Whisper](/blogs/multimodal/whisper/) 直接预测窗口中的时间，[dots.scribe](/blogs/multimodal/interleaved-timestamps/) 则在输入中写入秒数。对读三篇论文时，可以追问模型靠什么确认自己仍在正确的位置。本文复核了原图和计算，没有重训循环网络。
