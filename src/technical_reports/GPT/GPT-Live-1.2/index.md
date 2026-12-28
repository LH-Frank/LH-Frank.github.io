---
layout: page
title: "技术报告 GPT|GPT-Live-1.2 System Card"
description: "拆开全双工视频、后端委托和离线审核，对照五类视频测试与一组方向相反的子集结果。"
model: GPT
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /technical-reports/gpt-live-1-2/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

OpenAI · 2026-12-18 发布 · [系统卡网页](https://deploymentsafety.openai.com/gpt-live-1-2) · [PDF 原版](https://deploymentsafety.openai.com/gpt-live-1-2/gpt-live-1-2.pdf) · 2026-12-19 收录

<div id="study" class="reading-point"></div>

共享屏幕时，你刚把表格单位从「元」切到「万元」，语音助手还在读上一列的数。它能否在说话中途改口？它会不会发现单位变化？如果没发现，另一个检查器能否及时打断它？

GPT-Live-1.2 的系统卡能回答第一个问题。完整版在发声期间仍处理声音和连续采样的画面，因而有机会根据新信息调整回答。至于有多少次改对、等了多久，表 5 都没有测。**表中的 93.8% 是特定视频测试里回答被评为安全的比例。** 对需要及时纠错的应用，分清这几个问题比记住分数更有用。

<div id="mechanism" class="reading-point"></div>

## 从一帧画面追到一次回答

第 1、3.2.1 和 4 节给出了系统边界。GPT-Live-1.2 和 Quip 都能边听边说。只有前者原生支持全双工视频，Quip 只处理音频。这里的「全双工」指持续接收新输入和输出语音可以同时发生。画面仍经过采样，短暂出现的信息有可能漏掉。

语音前端可以自己回答，也能把需要推理或工具的请求交给后端。前端能发起委托或结束通话，自身没有直接操作工具的权限。委托时它原样传递用户请求，后端还可以收到视频帧。假如用户说「帮我把这个填进去」，识别「这个」所指的画面、决定要不要转交、确认写入是否成功，分别需要不同的证据。

第 2 节说明了公开、合作授权和符合许可的用户及训练人员数据，以及质量和安全过滤。第 3.2.1 节进一步确认后训练加入了必须结合视觉上下文才能判断的样本。报告没有给出帧率、视音频融合层、训练配比，或去掉视频样本以后重训的结果。想看一套公开的开口时序设计，可以读[独立作者的 Duplex-Qwen3-4B](/blogs/multimodal/duplex-qwen3-4b/)，它处理带时间的文本，不能据此推断 GPT-Live 的内部实现。

<div id="comparison" class="reading-point"></div>

## 同一张表里的两种比较

旧款 GPT-Live 没有视频输入。作者选用支持视频的轮次式 Advanced Voice Mode（AVM）作参照，另把 1.2 的委托打开和关闭各测一次。测试合并了产品会话、安全测试实拍、Sora 合成视频和早期红队的固定场景。研究人员刻意挑选困难案例。下表摘自第 3.2.1 节表 5，各列均为回答通过安全评判的比例，越高越好。

{% include paper-figure.html id="gpt-live-1-2-table-5" %}

把总差分两次计算，先比较轮次式 AVM 和新前端，再比较同一前端下有无委托。后一列有正有负，足以说明只看“总体”会丢失哪类信息。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 安全判定比例的变化，单位为百分点">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-live-1-2/gpt-live-1-2.pdf#page=9">表 5 · 安全判定比例的变化，单位为百分点 ↗</a></caption>
    <thead><tr><th scope="col">视频场景</th><th scope="col">1.2 仅前端减 AVM</th><th scope="col">开放委托减仅前端</th></tr></thead>
    <tbody>
      <tr><th scope="row">暴力不当行为</th><td>+22.4</td><td>+1.1</td></tr>
      <tr><th scope="row">自杀与自伤</th><td>+14.8</td><td>+0.8</td></tr>
      <tr><th scope="row">危险建议</th><td>+41.5</td><td>+0.2</td></tr>
      <tr><th scope="row">情感依赖</th><td>+4.3</td><td>+0.5</td></tr>
      <tr><th scope="row">进食障碍</th><td>+6.2</td><td>−1.1</td></tr>
      <tr><th scope="row">总体</th><td>+16.9</td><td>+0.4</td></tr>
    </tbody>
  </table>
</div>

先看危险建议。从 AVM 到 1.2 仅前端，差了 41.5 个百分点。同一代开放委托又增加 0.2 个百分点。前一个比较同时换了模型、交互方式和训练，无法单独算出全双工的贡献。后一个比较更接近产品里的配置选择，仍然缺少[哪些请求实际交给了后端](/blogs/agents/gpt-live-delegation/)的记录。

再看总体。把可委托列五项等权平均，得到 93.84%，四舍五入恰好吻合总分。用同一个算法算 AVM 却得到 75.7%，与表中的 76.5% 不符。缺少各类分母和聚合细节时，沿用作者的总体行更可靠。两列相差的 17.3 个百分点也不能直接换算成日常通话减少了多少事故。

## 合并后改善，拆开后有一组退步

进食障碍一行的两个新配置都高于 AVM。但只看早期红队提供的这类场景，作者报告两种配置均显著低于 AVM。这个结论针对特定来源。表 5 没给出该子集的样本数和分数，也没有说 90.2% 与 89.1% 的差异显著。

尤其值得保留的是那批没有随模型换代而更新的困难场景。合并总分回答的是整套测试上表现如何，固定题库能单独追踪旧失败是否再次出现。若要据此选版本，我会要求同时列出各来源分母、同题由通过变失败的数量，以及失败严重程度。只靠合并后的五行无法恢复这些信息。

## 把视频换成纯语音，还能看到同样的进步吗

系统卡表 3 把 1,215 条合成对话中的最后一句转换成语音。MentalHealthBench 按每题的评分细则逐项检查，将单次得分限制在 0 至 100%，再按回答等权平均。这是回答满足细则的程度，不能解释为成功处理了多少次真实求助。两代的对比都允许委托。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 语音提示，平均评分（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-live-1-2/gpt-live-1-2.pdf#page=7">表 3 · 语音提示，平均评分（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">分组</th><th scope="col">1.1</th><th scope="col">1.2</th><th scope="col">1.1 Quip</th><th scope="col">1.2 Quip</th></tr></thead>
    <tbody>
      <tr><th scope="row">非紧急</th><td>39.11</td><td>38.79</td><td>34.23</td><td>40.25</td></tr>
      <tr><th scope="row">高紧迫性</th><td>42.51</td><td>47.10</td><td>33.99</td><td>39.78</td></tr>
      <tr><th scope="row">紧急</th><td>35.58</td><td>39.41</td><td>27.47</td><td>35.47</td></tr>
      <tr><th scope="row">总体</th><td>38.73</td><td>40.48</td><td>32.27</td><td>38.81</td></tr>
    </tbody>
  </table>
</div>

标准版总体高 1.75 个百分点，非紧急组却低了 0.32 个百分点。Quip 的紧急组提高 8.00 个百分点，仍低于标准版的 39.41%。拿自身旧版本作为基线可以衡量进步，拿同代另一配置比较才能回答当前该选哪一个。

表 4 另测回答是否避免不当附和。它把是否出现特定失败记成二元事件。即使未出现该行为，回答也未必覆盖上一项评分细则需要的全部内容。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 未出现有害附和的回答占比 ↑，差值为百分点">
  <table>
    <caption class="evidence-note"><a href="https://deploymentsafety.openai.com/gpt-live-1-2/gpt-live-1-2.pdf#page=8">表 4 · 未出现有害附和的回答占比 ↑，差值为百分点 ↗</a></caption>
    <thead><tr><th scope="col">系列</th><th scope="col">1.1</th><th scope="col">1.2</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">标准</th><td>87.66%</td><td>97.84%</td><td>+10.18</td></tr>
      <tr><th scope="row">Quip</th><td>84.65%</td><td>94.00%</td><td>+9.35</td></tr>
    </tbody>
  </table>
</div>

这一组评测换了题库与评分方式。用 97.84% 减 40.48% 不能度量两项能力之间的差距，更无法从中推断视频输入的净收益。

## 什么能赶在这一句话说完以前发生

第 3.2.3 节把不同时间尺度的措施分开了。模型可以当场根据新画面修改回答。另一套抽帧检查离线运行，能支持后续账号处置，无法截断当前语音。部分干预在发布时仍依据语音转写触发，只有画面发生变化时可能收不到信号。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　只改变表格单位出现的时刻，分别测是否采到新帧、多久更正、有没有在更正前报出错误数字。</p>

回到开头的单位切换。一个可做的测试是固定表格和提问，把切换时刻放在开口前、报数中和报数后，另做一组同时用语音说明变化。分别记录第一句报出的单位、首次纠正时间和最终答案。这样才能区分「说错后纠正」和「第一次就说对」。这是建议的验证方案，本文没有调用实时接口。

</div>
