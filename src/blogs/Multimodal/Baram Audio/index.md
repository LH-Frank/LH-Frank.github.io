---
layout: post
title: "技术报告 Multimodal|Baram Technical Report: Real-Time Audio-Driven Talking-Avatar Video Generation"
description: "把每个潜帧的 52 个音频位置、脸部误差加权和 31 张参考人像的选点过程放在一起检查。"
archive_title: "音频交叉注意力｜口型分数高了，换过人脸掩码吗？"
topic: Multimodal
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/multimodal/baram-audio/
---

Geonsu Lee 等，Neosapience · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46015v1](https://arxiv.org/abs/2612.46015v1) · [报告 PDF](https://arxiv.org/pdf/2612.46015v1)

## Summary

[Baram](/technical-reports/baram/) 第二阶段选中了口型置信度 8.12 的模型。一个更晚的检查点原本只有 7.71，修正推理时的人脸掩码后却到了 8.43。由于其余检查点没用新掩码重测，无法据此改排训练进度。

## 领域问题

一段话往往只决定嘴部和附近肌肉怎样动。若将整段语音摊给整幅画的所有位置，模型既要自己定位人脸，又要从远处的语音找到当前音节。小小的嘴部在全画面损失中也只占很小一部分。

<div id="study" class="reading-point"></div>

## 研究动机

先训练一套只看图片和文字就能延续动作的模型，再加一条从零开始影响画面的音频分支，就能单独追踪新参数学到的同步信号。推理时的人脸框决定信号能到哪里，选点时必须连这个框一起固定。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="baram-fig-8" %}

**时间窗口。** wav2vec 2.0 Base 每帧保留 13 组宽 768 的隐藏特征。线性投影和层归一化将它们映射到 3,072 维。普通潜帧代表四个视频帧，因而只读 4 × 13 = 52 个音频位置。首个潜帧只对应一帧，缺口补零。每秒 25 帧时，四帧约 160 毫秒。这里限制的是注意力直接可见的特征位置，语音编码器自身仍能编码附近上下文。

**空间窗口。** 每层在文字交叉注意力之后接入声音。按脸部关键点围框，各边向外扩 10%，映射到格点时下界向下、上界向上取整。把音频注意力的输出乘以该掩码，再交给下一步。训练时部分样例放开全图，关键点不可靠时也放开。推理从参考图取框，人物大幅移动可能走出初始区域。

**梯度。** 新分支的输出投影用零初始化，因此第一步的前向输出仍与第一阶段相同。假设脸框占 5% 的格点，脸内误差在附加项中按面积倒数放大 20 倍，外层再乘 0.1。按相同归一化演算，每个脸内位置额外得到约 2 份权重。参考图与历史位置仍不计生成损失。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.2–4.3 节 · 总批量为每次更新的样本数，续段步数取选中的模型">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=15">第 4.2–4.3 节 · 总批量为每次更新的样本数，续段步数取选中的模型 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">更新对象</th><th scope="col">步数</th><th scope="col">全局批量</th></tr></thead>
    <tbody>
      <tr><th scope="row">适配第一段</th><td>LoRA 与图块嵌入</td><td>45,000</td><td>768</td></tr>
      <tr><th scope="row">适配续段</th><td>合并后重建 LoRA 与更新图块嵌入</td><td>6,000</td><td>768</td></tr>
      <tr><th scope="row">音频第一段</th><td>音频投影和交叉注意力</td><td>15,000</td><td>960</td></tr>
      <tr><th scope="row">音频续段至选点</th><td>同上，重置优化器</td><td>45,000</td><td>448</td></tr>
    </tbody>
  </table>
</div>

作者对比检查点，确认前一阶段的 825 个张量逐位相同，新增 363 个张量承载 1.14B 可训练参数。冻结能保护已有权重，但新增分支仍会改变后续层的输入。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="baram-fig-9" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 9 与第 16 页 · 31 张人像，每次有效 29–31 条，平均 Sync-C 越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=16">图 9 与第 16 页 · 31 张人像，每次有效 29–31 条，平均 Sync-C 越高越好 ↗</a></caption>
    <thead><tr><th scope="col">比较对象</th><th scope="col">掩码</th><th scope="col">Sync-C</th></tr></thead>
    <tbody>
      <tr><th scope="row">选中前一个检查点</th><td>原版</td><td>8.00</td></tr>
      <tr><th scope="row">续训 45,000 步</th><td>原版</td><td>8.12</td></tr>
      <tr><th scope="row">续训 75,000 步</th><td>原版</td><td>7.71</td></tr>
      <tr><th scope="row">续训 75,000 步</th><td>修正版</td><td>8.43</td></tr>
    </tbody>
  </table>
</div>

SyncNet 在 ±10 帧偏移内计算音画距离，用距离中位数减最小值作为置信度。第二阶段监控损失波动小于 0.001，所以转用生成片段测同步。前两行只差 0.12，邻近检查点差异可达 0.36。最后两行只看同一权重，掩码修正带来 0.72 的读数差。把末行同第二行直接比较会把训练和推理改动合在一起。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 21 · 最终三步学生，口型 254 例、身份 258 例，共同有效样例">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=39">表 21 · 最终三步学生，口型 254 例、身份 258 例，共同有效样例 ↗</a></caption>
    <thead><tr><th scope="col">推理设置</th><th scope="col">Sync-C ↑</th><th scope="col">身份余弦 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">参考块放三份参考</th><td>8.36</td><td>0.831</td></tr>
      <tr><th scope="row">参考块混入早期生成内容</th><td>8.44</td><td>0.803</td></tr>
      <tr><th scope="row">窗口内双向注意力</th><td>8.54</td><td>0.789</td></tr>
    </tbody>
  </table>
</div>

只改后续的历史读取方式，也能改变同步分数。表 21 是最终学生的另一组实验，不能拼入图 9 的训练曲线。31 张选点人像中 26 张还用于构建评测变体，这进一步限制了对新人物的推断。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定修正后的掩码，给全部候选检查点使用相同的音频、种子与检测有效集合，再换一组未参与选点的人像。同步报告检测失败率，避免直接排除最难样例。</p>
