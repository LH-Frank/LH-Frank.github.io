---
layout: post
title: "技术报告 Long Context|REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash"
description: "沿着 128 位置滑窗、两两池化和统一 softmax 检查哪些状态可以复用，再拆开显存驻留与传输量。"
archive_title: "双路 KV｜相同文件前面多一个词元，哪里必须重算？"
topic: Long Context
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /blogs/long-context/redknot-dual-bank/
---

小红书 RedKnot 团队等 · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46785v1](https://arxiv.org/abs/2612.46785v1) · [报告 PDF](https://arxiv.org/pdf/2612.46785v1)

## Summary

给文件前面添一个 token，文件里的字一个没变，原来两两分组的相邻位置却换了搭档。[REDKNOT-MLA](/technical-reports/redknot-mla/)在第 8 和第 14 层要为这种错位准备池化前的数据。只存压缩后的键值，会失去恢复正确配对的机会。

## 领域问题

[跳过一部分深层行](/blogs/agents/redknot-compaction/)减少了需要生成的查询。保留下来的查询仍可能访问被跳过的位置。省下投影计算之后，系统如何给这些查询提供符合当前坐标的键和值？

<div id="study" class="reading-point"></div>

## 研究动机

局部窗口只需要最近邻居，全局分支需要稀疏检索更远的内容。把两者当作完全相同的一块缓存，要么复制大量不会被读的位置，要么在新旧状态的交界漏掉依赖。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="redknot-mla-fig-4" caption="沿第三行看两条数据路径。左边从旧页补足滑窗邻居，右边检查池化分组。两路合流时只归一化一次。" %}

**窗口分支。** 宽度 128 的滑窗包含当前位置，一段连续重算区起点之前最多还要 127 个位置。系统取出旋转编码前的行，换到新坐标，并对齐 FP8 缩放。内部旧页仍可只读共享。这里的 127 是向前补足的邻居数，与选择重算区域时保留的 128 行用途不同。

**全局分支。** L2 已经整层重做。L8 和 L14 每两位置形成一个 C2 槽，L20 每个位置形成一个 C1 槽。新旧坐标同相且组内没有在线更新行时，可以整段迁移。错位或跨边界时，把当前计算、上一块携带和旧页原始状态拼回完整组，在私有页更新，避免污染别的会话。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="按式 10 构造的配对例子 · 旧文件从偶数位开始，A–F 代表连续六个词元">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=12">按式 10 构造的配对例子 · 旧文件从偶数位开始，A–F 代表连续六个词元 ↗</a></caption>
    <thead><tr><th scope="col">新起点相对旧起点</th><th scope="col">文件内完整 C2 组</th><th scope="col">旧组可否原样沿用</th></tr></thead>
    <tbody>
      <tr><th scope="row">不动</th><td>AB、CD、EF</td><td>无活跃行时可以</td></tr>
      <tr><th scope="row">后移 1</th><td>BC、DE</td><td>两组都得重建，A 和 F 另查边界</td></tr>
      <tr><th scope="row">后移 2</th><td>AB、CD、EF</td><td>相位一致，仍查边界与活跃行</td></tr>
    </tbody>
  </table>
</div>

**共同归一化。** 修复后的全局候选经索引筛选，最多取 512 项。式 11 让局部项、全局项与一个注意力汇点共用分母。用一个标量例子，局部与全局的指数权重分别为 2 和 6，值为 1 和 3，汇点权重为 2。正确结果是 (2 × 1 + 6 × 3) ÷ (2 + 6 + 2) = 2。去掉汇点就变成 2.5。如果把全局权重增至 16，正确值也变成 2.5，而两路各自归一后简单平均始终为 2。这个退化例子说明要让分支权重发生变化才能查出错误。

<div id="comparison" class="reading-point"></div>

## 实验分析

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 10a–c · 并发 16，每个并行进程的 KV 显存，GiB，越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=23">图 10a–c · 并发 16，每个并行进程的 KV 显存，GiB，越低越好 ↗</a></caption>
    <thead><tr><th scope="col">工作流</th><th scope="col">前缀缓存</th><th scope="col">双路复用</th><th scope="col">按显示值相减</th></tr></thead>
    <tbody>
      <tr><th scope="row">OpenCode</th><td>23.5</td><td>8.5</td><td>15.0</td></tr>
      <tr><th scope="row">Pi Agent</th><td>27.2</td><td>10.8</td><td>16.4</td></tr>
      <tr><th scope="row">GPT-Researcher</th><td>14.7</td><td>5.5</td><td>9.2</td></tr>
    </tbody>
  </table>
</div>

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 10d · 同节点每请求的缓存传输，MB，越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46785v1#page=23">图 10d · 同节点每请求的缓存传输，MB，越低越好 ↗</a></caption>
    <thead><tr><th scope="col">工作流</th><th scope="col">整体搬运</th><th scope="col">按头分开传输</th><th scope="col">作者报告降幅</th></tr></thead>
    <tbody>
      <tr><th scope="row">OpenCode</th><td>892</td><td>350</td><td>60.8%</td></tr>
      <tr><th scope="row">Pi Agent</th><td>1,034</td><td>458</td><td>55.7%</td></tr>
      <tr><th scope="row">GPT-Researcher</th><td>557</td><td>235</td><td>57.8%</td></tr>
    </tbody>
  </table>
</div>

第一张表决定常驻开销，第二张表影响搬运工作量。Pi Agent 图注另写节约 16.5 GiB，按一位小数显示值相减为 16.4 GiB，可能受舍入影响。这里比较两套完整实现，不能把全部节省归给奇偶修复，更不能把这些数字当作跨机带宽实测。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把同一文件的前缀长度分别增加 0、1、2，固定内容和位置映射。先与逐组重建核对 C2，再用同一组查询对照式 11 的直接实现，最后比较完整前向和复用后的问答结果。正确修复池化分组并不能消除旧隐状态携带的语义差异。</p>
