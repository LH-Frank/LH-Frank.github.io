---
layout: post
title: "技术报告 Multimodal|Qwen3.8-Omni: Towards Native Omni-Modal Agents"
archive_title: "Spatial AuT｜一句话转写完全正确，为什么还会找错说话人？"
description: "从双通道的相位差到空间位置编码，设计一组只改变声源方位的对照。"
topic: Multimodal
lang: zh-CN
date: 2026-12-14 00:00:00 +0800
permalink: /blogs/multimodal/spatial-aut/
---

Qwen3.8-Omni 第 2 节 · arXiv 2609.25611v1 · [原文 PDF](https://arxiv.org/pdf/2609.25611v1)

## Summary

Spatial AuT 在语音内容之外保留多通道的相位和幅度关系。要验证模型真能靠声音辨别方位，可以让同一段话从左右两侧分别传来。

## 领域问题

会议里两个人先后说“同意”。把这两个字转写得再准确，也不足以回答“第二次是左侧还是右侧的人说的”。如果输入阶段已经把多通道录音混成单声道，两套不同的座位安排甚至可能得到完全相同的波形。增加语言模型的推理轮数无法从相同输入中恢复这条区别。

<div id="study" class="reading-point"></div>

## 研究动机

[Qwen3.8-Omni](/technical-reports/qwen3-8-omni/) 在已有的内容编码器 AuT 旁边放了空间分支 Spatial AuT。理解这个改动，可以先做一个比真实阵列简单得多的计算。

### 交换通道后，哪些量看不见变化

只取某个频率分量，构造两路振幅都为 1 的信号。第一路相位为零，第二路超前 90 度，写成复数就是 1 和 i。交换两路，单通道幅值仍各为 1，混合平均也始终为 (1+i)/2。若计算第二路乘以第一路的共轭，交换前为 i，交换后为 −i。相对相位符号变了。

这个例子说明保留复数信息可以给后续网络留下线索。它没有模拟真实的麦克风阵列，也没有证明单个频率能唯一确定左右。实际定位还会遇到混响、几何布局和多个声源同时出现的问题。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 图 2 的两条音频路径

{% include paper-figure.html id="qwen3-8-omni-fig-2" %}

普通 AuT 接收 16 kHz 音频的 128 通道梅尔谱，时间步长 10 毫秒。四个卷积块合计把时间分辨率降为原来的 1/16，约每 160 毫秒一个 token，即 6.25 Hz。这条路承担语音内容与一般声学理解。

空间分支先把多通道音频转换为一阶 Ambisonics（FOA）格式，再对各通道做短时傅里叶变换。实部和虚部都保留，后面的卷积与时序注意力就有机会利用通道之间的幅度和相位关系。FOA 是对声场的表示，不能把上面的双通道玩具例子直接当成网络输入格式。

两支输出各自经过适配器送进 Thinker。第 2.2 节说明，同一时间片的空间嵌入共享时间索引，同时保留不同的空间位置索引。这样多个空间特征可以描述同一时刻，模型不必把它们误解成连续发生的几句话。第 3 节的第一阶段固定语言模型，分路训练适配器和编码器，随后才开放联合训练。

<div id="comparison" class="reading-point"></div>

## 实验分析

### 能标出声音的起止，能否说出它从哪里来

把同一段录音左右镜像，关门声仍在第 2 到第 3 秒响起。时间定位的标签没有变，声源方向却必须反转。技术报告有两张表分别接近这两个问题。

[SpotSound-Bench 的原论文](https://arxiv.org/pdf/2604.13023v1#page=5)要求返回事件出现的时间区间。假定预测为 2 至 4 秒、标注为 2 至 3 秒，交集长 1 秒，并集长 2 秒，时间交并比为 0.5。对题取平均得到 mIoU，统计交并比达到阈值的比例得到 R1。Qwen 表 4 只给单个分值，未注明对应哪一种汇总，下面沿用原表分数。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Qwen3.8-Omni 表 4、5 · 两项各自独立计分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2609.25611v1#page=11">Qwen3.8-Omni 表 4、5 · 两项各自独立计分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">SpotSoundBench 时间定位</th><th scope="col">OmniEchoBench 视听空间</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen3.5-Omni-Plus</th><td>64.2</td><td>23.3</td></tr>
      <tr><th scope="row">Gemini 3.8 Flash</th><td>39.7</td><td>32.0</td></tr>
      <tr><th scope="row">Qwen3.8-Omni-Flash</th><td>67.2</td><td>43.9</td></tr>
    </tbody>
  </table>
</div>

旧版 Qwen 的时间定位高于 Gemini 24.5 分，视听空间反而低 8.7 分。两项排名已经出现反转。换代后，Qwen 在时间定位上提高 3.0 分，在空间任务上提高 20.6 分。后一项按表 5 计算，[报告第 13 页正文](https://arxiv.org/pdf/2609.25611v1#page=13)写的是 41.7，按那个数算则提高 18.4 分。两个数字都支持提升，精确幅度仍需作者澄清。

### 只保留一条音频路径会损失什么

{% include paper-figure.html id="omniecho-fig-2" %}

[OmniEcho 原论文](https://arxiv.org/html/2609.23407v1#S5)给出了更接近模块贡献的对照。OmniEchoBench-QA 根据第一视角画面和声音判断相机转动、声源方向、三维位置、运动和场景布局。表 4 在 Qwen3-Omni-30B-A3B 上改变音频编码器和第三阶段的更新方式。各列是对应问答的准确率，摘录三项和全任务总体。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="OmniEcho 表 4 · 问答准确率（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2609.23407v1#page=9">OmniEcho 表 4 · 问答准确率（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">音频配置</th><th scope="col">方向</th><th scope="col">三维定位</th><th scope="col">场景地图</th><th scope="col">总体</th></tr></thead>
    <tbody>
      <tr><th scope="row">只用原生编码器</th><td>16.2</td><td>14.2</td><td>21.8</td><td>19.8</td></tr>
      <tr><th scope="row">只用 FOA，冻结</th><td>18.9</td><td>13.6</td><td>47.2</td><td>26.2</td></tr>
      <tr><th scope="row">双路，更新 FOA</th><td>21.6</td><td>13.2</td><td>45.2</td><td>26.2</td></tr>
      <tr><th scope="row">双路，冻结 FOA</th><td>22.6</td><td>14.2</td><td>47.5</td><td>28.5</td></tr>
    </tbody>
  </table>
</div>

读第一行和末行，加入冻结的空间分支后，方向提高 6.4 个百分点，场景地图提高 25.7 个百分点，三维定位却持平。再读最后两行，第三阶段继续更新 FOA 的总体成绩低 2.3 个百分点。这个消融支持两种特征互补，也留下了一个问题。保留了方向信息之后，距离判断是否仍在限制三维定位？这些差值来自 OmniEcho，不能当成 Qwen3.8 的直接消融。

<div id="open-question" class="reading-point"></div>

更干净的检验是用同一段干净语音，在相同房间响应和音量设置下生成成对场景，只镜像声源方位，再加一份匹配的单声道对照。固定说话内容和身份，模型应当保留转写结果，并在镜像后反转方向回答。统计成对方向都正确的比例、转写变化率和对单声道问题的弃答率，便能检查模型有没有只靠说话人身份猜方向。这是未执行的实验设计。

另一个对照是保持各路幅度谱，只扰动相对相位。若定位分下降、转写基本不变，才有更直接的理由把定位收益和跨通道相位联系起来。
