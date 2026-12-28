---
layout: post
title: "技术报告 Base Model|Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model"
archive_title: "Causal-MMDiT｜扩散模型跨步复用前缀 KV 的两个条件"
description: "用四个位置的数值例子验证注意力掩码和时间调制的作用，再比较文生图与编辑的缓存收益。"
topic: Base Model
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /blogs/base-model/causal-mmdit/
---

Qwen-Image Team · arXiv:2612.18943v1 · 2026-12-11 · [论文与版本](https://arxiv.org/abs/2612.18943v1) · [原文 PDF](https://arxiv.org/pdf/2612.18943)

[Qwen-Image-2.1](/technical-reports/qwen-image-2-1/) · 第 3.3 节、图 6、表 8

## Summary

扩散模型要在多步去噪之间复用条件前缀的键和值，需要切断两条变化路径。前缀不能读到正在变化的目标图，也不能随当前时间步改变自身的表示。Qwen-Image-2.1 用分块注意力和固定时间嵌入分别处理它们。

## 领域问题

给两张参考图，要求把第一张的杯子画到第二张桌上。采样第 1 步和第 40 步看到的是同一个杯子、同一张桌子和同一句话。看似可以先算好这些条件，随后只更新目标图。但如果图像之间能双向交换信息，第一层的杯子就读到了还在变化的噪声，下一层拿到的杯子已经变了。

<div id="study" class="reading-point"></div>

## 研究动机

自回归文本模型的因果掩码可以阻止前面的位置看见未来。直接把这条规则搬到图像上，按行铺平的左上角就看不到右下角。作者希望同一张图内的各个位置能互相看见，又要把整张目标图对参考图的影响截断。式 (4) 因此把因果顺序分成两个粒度。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="qwen-image-2-1-fig-4" %}

以下按图 4 省略系统前缀。每张图是独立的一块，文字逐 token 排列。表中列出每一行查询能读取的范围。

| 查询来自 | 可以读取 |
| --- | --- |
| 杯子图 A | 整张 A |
| 桌子图 B | 整张 A 和整张 B |
| 指令第 i 个字词 | 两张图、指令开头至 i |
| 目标图 X | 两张图、完整指令、整张 X |

接着把 A、B 和指令的时间步固定为 0，只有 X 用当前的 t。第一层前缀输入固定，前缀只能读取固定的位置，所以它的输出也固定。逐层重复这个推理，每层都能把第一次计算的前缀 KV 留下来。后续仍须用目标查询读取这些键值，目标与参考图之间的注意力计算依然存在。

### 如果漏掉固定时间步会怎样

下面是我运行的单层标量示例。前两个位置同属一张图，第三个是指令，第四个是目标。用加法代替真实网络的时间调制，令 Q、K、V 都等于输入。这个例子只检查依赖关系。

```python
import numpy as np
def layer(t, fixed):
    h = np.array([1., 2., 3., t]) + [0 if fixed else t, 0 if fixed else t, 0 if fixed else t, t]
    scores = np.outer(h,h)
    mask = np.tril(np.ones((4,4), dtype=bool))
    mask[0,1] = True
    w = np.exp(scores)*mask
    return (w@h) / w.sum(axis=1)
for fixed in [True,False]:
    x,y=layer(.8,fixed),layer(.2,fixed)
    print(fixed,x,y,np.max(abs(x[:3]-y[:3])))
```

t 从 0.8 改成 0.2，固定前缀时间时，前三个输出的最大绝对差为 0。让前缀也加上 t，差值约为 0.690。同一张掩码始终禁止前三个位置读取第四个位置。变化来自前缀自己的输入，足以让下一层的旧缓存失效。

<div id="comparison" class="reading-point"></div>

## 实验分析

先固定混合粒度掩码，只切换缓存。表 8 的两组英文评测给出了相当不同的结果，时间单位为秒。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · 固定掩码后开关缓存，差值按原表复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.18943v1#page=15">表 8 · 固定掩码后开关缓存，差值按原表复算 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">关（秒）</th><th scope="col">开（秒）</th><th scope="col">节省（秒）</th><th scope="col">两次总分</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen-Image-Bench 文生图</th><td>42.97</td><td>40.28</td><td>2.69</td><td>60.28</td></tr>
      <tr><th scope="row">GEdit 图像编辑</th><td>94.14</td><td>56.12</td><td>38.02</td><td>8.366</td></tr>
    </tbody>
  </table>
</div>

按表中数字，耗时分别减少约 6.3% 和 40.4%。加入参考图后，能省下的前缀投影与前馈计算变多。两次分数在表格精度下相同，这项对照没有逐像素检查输出是否完全一致。

{% include paper-figure.html id="qwen-image-2-1-fig-6" %}

图 6 在 H800 上用 40 步生成 1024 × 1024 图像，给八张同分辨率参考图。以未缓存的因果版本为基线，198.9 秒降到 37.4 秒，按展示值约为 5.32 倍。论文写作 5.33 倍。常被引用的 6.70 倍还包含从全注意力版本切换到因果版本的变化。

单算八张图上的缓存，省去 161.5 秒。这个绝对数还取决于静态前缀在序列中的占比，不能直接套给表 8 的平均请求。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　逐层记录两次去噪时前缀键值的最大差异，寻找首次偏离的层，再比较最终像素偏差。</p>

如果实际流量大多没有参考图，先按参考图张数分组计时，再按流量加权。还应单独记录保存每层前缀 KV 的峰值显存。上表只有延迟和质量，无法据此推出服务可以多开多少并发。
