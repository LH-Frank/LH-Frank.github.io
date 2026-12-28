---
layout: post
title: "技术报告 Long Context|LIVoice-Simul Technical Report: 0.6B and 4B End-to-End Streaming Speech-to-Speech Simultaneous Translation Models"
archive_title: "RelayCache｜一直等不到句号，什么时候换缓存？"
description: "核对 4B 同传模型的双缓存源码。用三段位置序列检查句末、最小上下文和强制切换条件。"
topic: Long Context
lang: zh-CN
date: 2026-12-18 00:00:00 +0800
permalink: /blogs/long-context/relaycache/
---

Hao Guo 等 · [LIVoice-Simul 报告解读](/technical-reports/livoice-simul/) · [arXiv:2612.26159v1](https://arxiv.org/pdf/2612.26159v1) · 第 6.2 节 · [腾讯推理代码，版本 3744e42](https://github.com/Tencent/LIVoice-Simul/blob/3744e42bc8dee275a18905ac76632b5a3c290d4e/inference/dual_thinker.py#L1-L141)

## Summary

一场同传里，发言人连续列举了十几个项目，始终没有给出完整的句号。模型的上下文快满了，还能等到句末再换缓存吗？

报告第 6.2 节描述的是在句末、两次决策之间交接。公开代码里，句末是优先选择。当前缓存的位置达到硬阈值后，即使没有句末标志，也会在这一步结束时切换。**一次 WRITE 的中途仍然不会切换。**

## 领域问题

4B 的 Thinker 用 Qwen3.5-4B，交替使用全注意力和 [Gated DeltaNet](/blogs/base-model/gated-deltanet/)。前者保存每个位置的键和值。丢掉最老的一段，至少可以明确指出哪些位置从键值表里消失了。后者把前缀压进一个递归状态，里面没有对应第 300 个词的独立一行可以删除。

看一个简化递推 `s ← 0.5s + x`，初值为 0。先读 8，再读 2，状态是 6。如果决定只保留最后一次输入，从头只读 2 的状态应当是 2。哪怕另一层已经删掉了 8 的键和值，这里的 6 也不会自动变成 2。这个例子只说明历史混合的后果，实际线性注意力还包含矩阵更新和门控。

<div id="study" class="reading-point"></div>

## 研究动机

把全部状态清零可以去掉旧信息，却也把刚才说到哪一项忘掉了。到缓存耗尽时，再从系统提示开始重放最近的内容，又把重算放在听众最不愿等待的时刻。

RelayCache 让两份独立的状态使用同一套权重。A 负责当前输出。B 启动时只读系统提示，随后接收 A 新消费的输入嵌入。等 B 已经跟读一段最近的内容，再把输出权交给 B。它保留的历史从启动时就与 A 不同，无需从递归状态中倒推出某个旧词的贡献。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="livoice-simul-fig-2" caption="先定位需要持续接收语音的 Thinker 和负责发声的 Talker。图 2 给出整体数据流，主备缓存的切换规则在第 6.2 节和代码中另行定义。" %}

### 启动与接管是两个判断

[默认阈值](https://github.com/Tencent/LIVoice-Simul/blob/3744e42bc8dee275a18905ac76632b5a3c290d4e/inference/dual_thinker.py#L19-L45)对应 2,048 个位置的静态缓存。下表的主缓存位置包含提示，备用缓存的新增上下文则要扣除提示长度。位置数既不等于译文字数，也不等于音频毫秒数。

| 动作 | 句末优先条件 | 无需句末的条件 |
| --- | --- | --- |
| 启动备用缓存 | 主位置达到 768 | 主位置达到 1,024 |
| 切换到备用缓存 | 主位置达到 1,280，备用已新增至少 256 个位置 | 主位置达到 1,728 |

沿 [advance 和两个条件函数](https://github.com/Tencent/LIVoice-Simul/blob/3744e42bc8dee275a18905ac76632b5a3c290d4e/inference/dual_thinker.py#L80-L120) 看，之前没有备用缓存时，达到启动条件的那一步结束后只给 B 装入提示。下一步开始，B 才跟读新输入。已有备用缓存时，先把本步消费的嵌入交给 B，再检查切换条件。B 接管后，A 清空备用。

[在线会话的调用位置](https://github.com/Tencent/LIVoice-Simul/blob/3744e42bc8dee275a18905ac76632b5a3c290d4e/inference/live_session.py#L488-L499)解释了句末的含义。每一步关闭时，代码检查本步终止符是否等于模型的 EOS 标记。译文中出现一个可见的句点，不能直接代替这个判据。B 收到的输入来自[实际消费的嵌入](https://github.com/Tencent/LIVoice-Simul/blob/3744e42bc8dee275a18905ac76632b5a3c290d4e/inference/dual_thinker.py#L136-L141)，也没有重新自由生成一份译文。

### 等不到句末会发生什么

把主缓存位置记为 a，把备用缓存扣除提示后的长度记为 b。按源码顺序简写接管判定，前提是备用缓存已经启动并收到本步输入。

```python
def switch_reason(a, b, sentence_end):
    if a >= 1728:
        return "hard"
    if sentence_end and a >= 1280 and b >= 256:
        return "sentence_end"
    return None
```

硬阈值在前面，意味着它也不等待最小上下文条件。1,728 到 2,048 留下 320 个位置。源码注释按一次最多 10 个输入词元和 256 个翻译词元解释预留量。阈值在决策步末检查，实际记录的切换点有可能超过 1,728。

<div id="comparison" class="reading-point"></div>

## 实验分析

我用独立的 Python 计数器复算了三条人为构造的位置序列。它只模拟上面的分支和更新顺序，不加载权重。假设每个普通步骤增加 200 个位置，以下单独标出较短的步骤。

| 序列 | 备用何时启动 | 接管时 a / b | 触发原因 |
| --- | --- | --- | --- |
| 800 和 1,300 处有句末 | 800 | 1,300 / 500 | 跟读两步各 200，再读 100，满足句末条件 |
| 连续九步都没有句末 | 1,200 | 1,800 / 600 | 两次都越过硬阈值 |
| 1,300 和 1,460 处有句末 | 1,200 | 1,460 / 260 | 第一个句末只跟读了 100，第二次再加 160 |

第三行能发现一种容易漏掉的实现错误。若把启动当步的 200 个位置也算入备用历史，第一次遇到句末时 b 就成了 300，会提前切换。反过来，若切换判定在跟读之前执行，又会漏掉第二次句末。

把差异换成距离容量上限的余量，能看出逐步检查阈值的代价。下面的 1,280 是阈值参照，1,800 是上表第二行的实际接管点。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="据 4B 默认阈值复算，单位为位置">
  <table>
    <caption class="evidence-note"><a href="https://github.com/Tencent/LIVoice-Simul/blob/3744e42bc8dee275a18905ac76632b5a3c290d4e/inference/dual_thinker.py#L19-L45">据 4B 默认阈值复算，单位为位置 ↗</a></caption>
    <thead><tr><th scope="col">接管点</th><th scope="col">主缓存余量</th></tr></thead>
    <tbody>
      <tr><th scope="row">1280</th><td>768</td></tr>
      <tr><th scope="row">1728</th><td>320</td></tr>
      <tr><th scope="row">1800</th><td>248</td></tr>
    </tbody>
  </table>
</div>

在 2,048 位置容量下，强制切换阈值为 1,728，理论余量 320。按整步检查可能越过阈值，正文例子实际只剩 248。阈值能核对控制逻辑，不能证明译名在接管后稳定。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让同一术语首次解释出现在备用启动前后各一格，控制后文完全相同。比较接管后的译名和首个停顿。</p>

这组检查只能说明何时换。两套状态重叠期间会多用多少显存、占用多少算力，不能从阈值直接算出来。表 4 也没有给出开关 RelayCache 的成对结果。若要评估长会话质量，可以在接管前后放入同名术语，分别让第一次解释落在 B 启动前和启动后，按句末切换与强制切换分组，同时记录译名一致率、显存峰值和[播放停顿](/blogs/evaluation/fluent-s2st-bench/)。这项实机对照尚未运行。
