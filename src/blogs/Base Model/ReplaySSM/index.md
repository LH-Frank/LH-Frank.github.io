---
layout: post
title: "技术报告 Base Model|ReplaySSM: Cache SSM Inputs, Not State"
description: "逐步计算拒绝后缀后的状态，再对照单请求降速、大批量提速和 KT 的三项联合优化。"
archive_title: "ReplaySSM｜草稿只接受一半，递推状态如何回退？"
topic: Base Model
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /blogs/base-model/replayssm/
---

Ze-Wei Liou 等 · [原论文 v1](https://arxiv.org/abs/2610.13778v1)，第 4–5 节、表 3、8、10 · [Inco AI 的 DFlash 2](https://inco.ai/blog/dflash2/) · [Mi:dm K 3.0 Pro](/technical-reports/midm-k-3-pro/) 第 6 节，[arXiv:2612.37199v1](https://arxiv.org/abs/2612.37199v1)

## Summary

投机解码一次验证多个候选，只接受前几个。状态空间模型每读一个词元就覆盖一次递推状态，提前算到最后可能留下错误的历史。ReplaySSM 保存一个较早的状态和此后用过的输入，验证结束后只让已接受的前缀生效。节约的是频繁读写大状态和保存中间副本的成本。

## 领域问题

假设递推为 `h = 0.5 × h + x`。起点是 8，本轮输入依次是 2、1、4。走完三步得到 6、4、6.0。若只接受前两步，下一轮应从 4 出发。直接沿用最后的 6，相当于把被拒绝的 4 留在了历史中。

一种实现是把每步的状态都保存起来，再挑出正确副本。在这个标量例子中代价很小。原论文附录 A 表 3 里，单层单份状态约 4.2 MB，批量 256 时约 1.07 GB。若每个候选位置都要写一份，显存流量会随验证长度增长。

<div id="study" class="reading-point"></div>

## 研究动机

起点和输入足以重建中间结果。例如上面的第二步可以直接写成 `0.5² × 8 + 0.5 × 2 + 1 = 4`。若每步输入比状态小得多，就有机会多做少量运算，换取更少的大矩阵读写。要控制的代价变成了从检查点往后重放多远。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="replayssm-fig-1" %}

ReplaySSM 在普通步骤从最近的状态检查点和短输入缓冲区计算所需输出，无需每次写出完整新状态。验证多个候选时，计算各位置输出后记录接受长度，后续只重放有效前缀。到刷新时机再合并并写回完整状态。真实模型还有门控和投影，上面的标量只说明何时舍弃后缀。

DFlash 2 在此前负责提出候选。起草器用块内短卷积交流相邻信息，再用相邻候选的兼容性选择路径。起草质量影响一次能接纳多少个词元。ReplaySSM 则影响验证这些候选时要搬运多少状态。判断吞吐来源时，两者要分别测。

<div id="comparison" class="reading-point"></div>

## 实验分析

原论文表 8 比较同样启用投机解码的两套实现。Nemotron-3-Super-120B-A12B-NVFP4 在单张 B300 上使用长度 16 的重放窗口。表中为相对常规 vLLM 投机解码的吞吐倍数。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · Nemotron-3-Super 使用 ReplaySSM 的吞吐倍数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.13778v1#page=28">表 8 · Nemotron-3-Super 使用 ReplaySSM 的吞吐倍数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">验证长度</th><th scope="col">批量 1</th><th scope="col">批量 128</th><th scope="col">批量 256</th></tr></thead>
    <tbody>
      <tr><th scope="row">2</th><td>0.88</td><td>1.24</td><td>1.34</td></tr>
      <tr><th scope="row">4</th><td>1.04</td><td>1.29</td><td>1.77</td></tr>
      <tr><th scope="row">8</th><td>1.17</td><td>1.90</td><td>2.09</td></tr>
    </tbody>
  </table>
</div>

### 吞吐翻倍时，草稿真的更准了吗？

将表 8 的吞吐和表 10 的接受长度对齐到同一个配置。若提升主要来自猜对更多词元，平均接受长度也应明显增加。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8、10，Nemotron-3-Super，批量 256、验证长度 8，吞吐以常规实现为 1">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2610.13778v1#page=28">表 8、10，Nemotron-3-Super，批量 256、验证长度 8，吞吐以常规实现为 1 ↗</a></caption>
    <thead><tr><th scope="col">实现</th><th scope="col">平均接受长度</th><th scope="col">相对吞吐</th></tr></thead>
    <tbody>
      <tr><th scope="row">vLLM 投机解码</th><td>4.40</td><td>1.00</td></tr>
      <tr><th scope="row">ReplaySSM</th><td>4.44</td><td>2.09</td></tr>
    </tbody>
  </table>
</div>

单张 B300 上，批量 256、验证长度 8 时，接受长度相差仅 0.04，吞吐却高出 109%。常规 vLLM 也开了投机解码，这使数据更支持减少状态搬运的解释。批量 1、验证长度 2 时只有基线的 0.88 倍，收益受并发制约。

再看表 3，非刷新步骤实测流量 1.18–1.28 GB，刷新步骤 2.22–2.30 GB，常规快照在验证长度 2 至 8 间达到 3.22–9.73 GB。状态搬运量给出了与吞吐方向一致的另一项证据。

KT 表 5 改用 B200，要求第 99 百分位首词元延迟不超过 2 秒，后续每词元不超过 80 毫秒，统计每卡每秒达标词元。全部开启时为 15,595。只去掉 ReplaySSM 降至 7,767，只去掉 DFlash2 降至 5,461，只去掉 NVFP4 降至 6,770。三个降幅都以完整系统为参照，彼此有交互，不能相加。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　回放同一串预先记录的接受长度，扫描重放窗口，单列刷新步的高分位延迟和实际读写字节，检验节省是否抵消重放。</p>

对于批量很小的桌面应用，先量单请求延迟。对于持续排队的服务，再固定候选长度和负载，记录接受长度与状态读写。上述算例只验证了前缀恢复，未复测 GPU 吞吐。
