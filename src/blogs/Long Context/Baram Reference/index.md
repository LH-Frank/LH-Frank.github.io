---
layout: post
title: "技术报告 Long Context|Baram Technical Report: Real-Time Audio-Driven Talking-Avatar Video Generation"
description: "按三个时钟还原 7.68 秒循环，核对 6,240 张快照和分段嘴形分数，辨认“更像原图”与“动得自然”的差别。"
archive_title: "一小时视频｜只移动一个参考键，画面能保持多久？"
topic: Long Context
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/long-context/baram-reference/
---

Geonsu Lee 等，Neosapience · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46015v1](https://arxiv.org/abs/2612.46015v1) · [报告 PDF](https://arxiv.org/pdf/2612.46015v1)

## Summary

[Baram](/technical-reports/baram/) 保留三份参考潜帧，周期性改变其中一个键的旋转位置。一小时实验里，每八次外层迭代恢复一次，比固定位置更接近参考图。口型置信度却从 8.55 小幅降到 8.47。把静态照片维持一小时也能取得很好的参考相似度，视频系统还需要动作和同步证据。

## 领域问题

在线视频每轮都读上一段生成结果，轻微的偏色和姿态误差可能逐步累积。保留所有历史会增加缓存，定期重置又可能打断手势。可以固定记忆长度，只调整当前查询读到参考图时的相对位置吗？

<div id="study" class="reading-point"></div>

## 研究动机

旋转位置编码影响注意力打分。把同一个参考键放在不同位置，内容值不变，查询与它的相对角度会变。报告通过只修改读出坐标考察这种变化，避免同时替换全部缓存。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="baram-fig-12" %}

**保留内容。** 参考块初始化坐标为 −1、0、1。前两份不动。第三份每次用旋转前的键在坐标 p 重新编码，值保持不变。最近的运动块占位置 1 至 3，接着生成位置 4 至 6 和 7 至 9。不能把 p 大简单等同于注意力一定更强，方向需要实测。

**区分时钟。** 去噪三步生成一个块，块有三个潜帧，解码为 12 帧。每秒 25 帧，一个块对应 0.48 秒。正常外层迭代产生两个块，所以 p 依次读 10、7、12、12、12、12、12、12，共 8 × 2 × 0.48 = 7.68 秒。第一轮没有历史，要生成三块，不能用稳态周期反推冷启动。

**条件切换。** 换参考、文字和脸框时重建参考块，保留最后的运动块，从 p = 10 重新计数。频繁切换会打断循环。这里没有每 7.68 秒重启生成器。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 10 · 一小时等间隔抽帧，同一组参考、音频和种子。身份距离、LPIPS 和 1−SSIM 越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=23">表 10 · 一小时等间隔抽帧，同一组参考、音频和种子。身份距离、LPIPS 和 1−SSIM 越低越好 ↗</a></caption>
    <thead><tr><th scope="col">第三个参考键</th><th scope="col">身份距离 ↓</th><th scope="col">LPIPS ↓</th><th scope="col">1−SSIM ↓</th><th scope="col">PSNR dB ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">固定 1</th><td>0.2955</td><td>0.2722</td><td>0.3808</td><td>17.01</td></tr>
      <tr><th scope="row">固定 12</th><td>0.2265</td><td>0.1917</td><td>0.3263</td><td>19.39</td></tr>
      <tr><th scope="row">周期 16</th><td>0.2075</td><td>0.1507</td><td>0.2938</td><td>20.51</td></tr>
      <tr><th scope="row">周期 8</th><td>0.1925</td><td>0.1321</td><td>0.2733</td><td>21.32</td></tr>
    </tbody>
  </table>
</div>

每个策略用 26 张参考，其中身份距离只用 20 张写实人像。每条视频从第 60 秒到第 3,600 秒每分钟取一帧，共 4 × 26 × 60 = 6,240 张。身份距离是 1 减 ArcFace 余弦，LPIPS 比较整幅图的感知特征，SSIM 和 PSNR 分别看结构和像素保真。原表另有优化版，精度、编译和解码器都变了，故不参与这四行的排序。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 22 中 Recovery 组 · 每条视频取 21 个一分钟窗口。身份和口型用 20 例，晃动和亮度用 26 例">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=39">表 22 中 Recovery 组 · 每条视频取 21 个一分钟窗口。身份和口型用 20 例，晃动和亮度用 26 例 ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">身份余弦 ↑</th><th scope="col">口型 Sync-C ↑</th><th scope="col">GMI ↓</th><th scope="col">亮度漂移 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">固定 1</th><td>0.693</td><td>8.57</td><td>0.601</td><td>0.460</td></tr>
      <tr><th scope="row">固定 12</th><td>0.759</td><td>8.55</td><td>0.536</td><td>0.371</td></tr>
      <tr><th scope="row">周期 16</th><td>0.778</td><td>8.52</td><td>0.543</td><td>0.387</td></tr>
      <tr><th scope="row">周期 8</th><td>0.794</td><td>8.47</td><td>0.540</td><td>0.361</td></tr>
    </tbody>
  </table>
</div>

第二张表的时间采样更密集且偏重开头。1 − 0.1925 = 0.8075，与 0.794 并不矛盾。两个统计量依赖不同的帧。固定 12 换成周期 8，身份余弦增加 0.035，GMI 却从 0.536 变为 0.540，不能据此说所有运动指标都改善了。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　报告把约 61 秒音频循环到一小时，模型状态持续推进。可换成不重复的长音频，设置静止、持续手势、频繁换场三个条件，逐分钟盲评动作和身份，同时记录最差窗口。现有快照无法排除两次采样之间的短暂崩坏。</p>
