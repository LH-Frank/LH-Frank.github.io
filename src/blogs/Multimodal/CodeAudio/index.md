---
layout: post
title: "技术报告 Multimodal|Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation"
archive_title: "CodeAudio｜局部声音编辑的时间范围"
description: "用 NumPy 验算一项余弦系数的幅度与影响范围，检查重叠窗和全局限幅的影响。"
topic: Multimodal
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /blogs/multimodal/codeaudio/
---

Qwen-Image Team · arXiv:2612.15631v1 · 2026-12-09 · [论文与版本](https://arxiv.org/abs/2612.15631v1) · [原文 PDF](https://arxiv.org/pdf/2612.15631)

[Qwen-SVG](/technical-reports/qwen-svg/) · 第 3.3 节、式 (1) 至 (3)、图 6 和图 7

## Summary

在 CodeAudio 的 q9 配置下，把一个频率格点的量化值从 −3 改到 −6，保持其他条件固定，该分量的幅度变成四倍。在论文的 16 kHz 示例里，这次改动直接影响一段 64 毫秒的波形。若播放时触发全局限幅，窗外也可能发生变化。

## 领域问题

有一段声音，想把其中一个短促的高音压低。对于 [EnCodec](/blogs/multimodal/encodec/) 这样的神经音频编解码器，码本编号指向学习得到的向量，改编号后很难直接从编号差算出某个频率的变化。CodeAudio 换了一个编辑单位。给出时间、频率索引和权重，就能写下那一项对波形的贡献。

<div id="study" class="reading-point"></div>

## 研究动机

图 6 用二次贝塞尔曲线作类比。移动中间控制点，两个端点保持原位，曲线中点移动控制点位移的一半。音频也可以这样追踪局部改动，只要知道一个基函数在哪些采样点上有值。作者选择了带窗的余弦。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="qwen-svg-fig-7" %}

图 7 以每秒 16,000 个采样点、N 为 512 为例。每帧覆盖 2N 个点，即 64 毫秒，相邻帧只向前移 N 个点，即 32 毫秒。一个采样点通常收到两帧的贡献。把步长当成作用范围，少算了一半。

第 k 个频率格点的中心频率为 `(k + 0.5) × 16000 / 1024`。取 k 为 27，得到 429.6875 Hz。这里的半格偏移来自修正离散余弦变换，直接套用整数倍频率会算成 421.875 Hz。

q9 配置用 −9 到 9 的整数存系数。帧增益由组增益与帧偏移相加得到，记为 g，单位为 dB。式 (3) 解出的权重为 `sign(q) × 10^(g/20) × (|q|/9)²`。符号不变，幅度随绝对值的平方变化。−3 和 −6 对应两个负权重，后者的绝对值是前者的四倍。

<div id="comparison" class="reading-point"></div>

### 在一段静音里只放一个分量

以下是我运行的 NumPy 算例。取零分贝增益，把一个完整窗口放在从 0 开始编号的第 1024 个采样点，不加背景和邻帧，也不做峰值限制。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="式 3 与图 7 · 零分贝、相同频率和位置下的理论值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.15631v1#page=9">式 3 与图 7 · 零分贝、相同频率和位置下的理论值 ↗</a></caption>
    <thead><tr><th scope="col">量化值</th><th scope="col">系数权重</th><th scope="col">作用窗</th><th scope="col">相对能量</th></tr></thead>
    <tbody>
      <tr><th scope="row">−3</th><td>−1/9</td><td>64 ms</td><td>1</td></tr>
      <tr><th scope="row">−6</th><td>−4/9</td><td>64 ms</td><td>16</td></tr>
    </tbody>
  </table>
</div>

```python
import numpy as np
n, k = 512, 27
r = np.arange(2*n) + 0.5
basis = np.sin(np.pi*r/(2*n)) * np.cos(np.pi/n*(r+n/2)*(k+0.5))
def wave(q):
    out = np.zeros(4096)
    out[1024:2048] = np.sign(q)*(abs(q)/9)**2 * basis
    return out
a, b = wave(-3), wave(-6)
print((k+0.5)*16000/(2*n), np.linalg.norm(b)/np.linalg.norm(a))
print(np.flatnonzero(a != b)[[0, -1]])
```

输出的中心频率为 429.6875，两个向量的二范数之比为 4.0，第一个和最后一个变化的位置分别为 1024、2047。换成时间区间是 [64, 128) 毫秒。这里测量的是单个分量的波形，无法据此推出人耳觉得整段声音响了四倍。

能量是波形逐样本平方后求和。若只保留一个分量，二范数变为四倍意味着能量变为十六倍。下一步需要检验其余成分会不会抵消这个差距。

## 论文里的完整声音能验证什么

论文图 14 展示了九个提示对应的波形和代码片段。取同在 1.024 秒处的三个语音帧，可以用两种写法交叉核对上述计算。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 14 · 第 3、4、6 行的增益参数，最右列按式 3 前的定义求和">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.15631v1#page=16">图 14 · 第 3、4、6 行的增益参数，最右列按式 3 前的定义求和 ↗</a></caption>
    <thead><tr><th scope="col">示例行</th><th scope="col">组增益（dB）</th><th scope="col">帧偏移（dB）</th><th scope="col">实际帧增益（dB）</th></tr></thead>
    <tbody>
      <tr><th scope="row">第 3 行</th><td>−28</td><td>+4</td><td>−24</td></tr>
      <tr><th scope="row">第 4 行</th><td>−23</td><td>0</td><td>−23</td></tr>
      <tr><th scope="row">第 6 行</th><td>−24</td><td>+1</td><td>−23</td></tr>
    </tbody>
  </table>
</div>

第 4、6 行用不同的参数组合得到相同的帧增益。若要测试解码器能否正确处理增益，可以复制第 4 行的一帧，保留频率、系数和背景设置，只把组增益和偏移改成第 6 行的组合。两次输出应当相同。这是根据公式设计的检查，原图中两段语音的系数本来就不同，不能直接比较波形。

论文没有为这九个提示提供同一听评协议下的对照系统和盲听得分。要把上面的局部结论带到完整渲染，还有三个变量需要控制。

1. **重叠相加。** 另一帧的贡献可以抵消当前分量，所以局部合成波形的峰值未必同比变化。
2. **背景填充。** 解码器用 11 个频带的包络和随机序列填补主系数为零的格点。把非零值直接改到零会改变哪些格点需要填充。比较两次渲染还要固定随机序列。
3. **峰值限制。** 若新峰值越过阈值，解码器可能整体缩小输出。即使只动了一个窗口，窗外的非零样本也会跟着变小。

<div id="open-question" class="reading-point"></div>

因此可以先比较限幅前的差分波形，再记录两次全局缩放因子。本文只验证了孤立分量的计算，未运行完整 JavaScript 解码器或听感测试。

给相邻帧加入同频反相分量，逐步提高它的幅度，记录限幅前后的窗内能量与窗外误差。
