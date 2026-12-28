---
layout: post
title: "技术报告 Evaluation|LLMs Get Lost In Multi-Turn Conversation"
archive_title: "ICLR 2026 Outstanding Paper｜多轮对话的可靠性"
description: "从拆句对照、逐题分位数和末轮回顾实验，判断需求分轮给出后，模型的哪部分表现变化最大。"
topic: Evaluation
lang: zh-CN
date: 2026-12-15 00:00:00 +0800
permalink: /blogs/evaluation/lost-in-conversation/
---

Philippe Laban、Hiroaki Hayashi、Yingbo Zhou、Jennifer Neville · [ICLR 2026 Outstanding Paper](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/) · [会议定稿 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/59f6421e64707225fdf5b28840679a07-Paper-Conference.pdf)

## Summary

同一批要求，改写成短句后一次交给模型，平均还能保留完整原题 95.1% 的表现。把这些短句分轮给出，平均表现相对完整原题下降约 39%。论文最值得关注的是同一题重复执行时的分散程度。即使模型有时能做对，也很难保证下一次还走到相同的结果。

## 领域问题

“帮我统计每月的新增客户。”助手写了按注册时间分组的查询。用户接着补充“以第一笔付款为准”，最后又说“退款的不算”。

此时有两种看似合理的修补办法。先找首次付款再去掉退款客户，或先去掉退款订单再找首次付款。一个客户一月付款后退款、二月再次付款且未退款，前一种写法可能把他完全剔除，后一种会把他计入二月。一个早早写好的查询，很容易让后续讨论只剩下在哪儿补过滤条件。

<div id="study" class="reading-point"></div>

这是本文构造的例子。若要研究这种现象，第一步还得消除例子里本来就有的歧义。假定最终口径明确为“按首次未退款付款的月份统计”，怎样判断模型究竟卡在了哪一步？

## 研究动机

直接比较一条完整需求和一段多轮聊天，会同时改变措辞与信息出现的时机。第 3 节多加了一组很便宜的对照。先把完整要求切成片段，检查能否保留原意，再把同一批片段重新拼成一条消息。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3 节 · 三种披露条件改变了哪些信息">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/59f6421e64707225fdf5b28840679a07-Paper-Conference.pdf#page=3">第 3 节 · 三种披露条件改变了哪些信息 ↗</a></caption>
    <thead><tr><th scope="col">条件</th><th scope="col">模型在第一次回答前知道什么</th><th scope="col">这组比较回答什么</th></tr></thead>
    <tbody>
      <tr><th scope="row">Full</th><td>完整原题</td><td>原任务能做到什么程度</td></tr>
      <tr><th scope="row">Concat</th><td>一次收到全部改写片段</td><td>拆句和改写损失了多少</td></tr>
      <tr><th scope="row">Sharded</th><td>先看到意图，再逐轮获得条件</td><td>分轮披露和中间回答共同带来什么影响</td></tr>
    </tbody>
  </table>
</div>

表 1 的 Concat 成绩接近 Full，说明单凭改写很难解释大部分落差。Sharded 还多了助手自己的历史回答、更多上下文以及随交流变化的片段顺序。这个对照仍然不能把全部损失归到某一种记忆机制上。

<div id="mechanism" class="reading-point"></div>

## 方法分析

第 4.3 节覆盖 15 个模型和六类生成任务，每类约 100 题，每个模型在各题、各设置下重复模拟 10 次，总计超过 20 万次模拟。任务包含代码、数据库、动作调用、数据转文本、数学和摘要。

{% include paper-figure.html id="lost-in-conversation-fig-2" %}

对于数据库等任务，模拟用户知道完整要求，能根据追问挑选下一条相关信息。系统判断助手是否提交了答案，提取答案后交给任务评分器。摘要和数据转文本属于逐步修改任务，逐轮提供内容，不依赖同样的模拟用户选择过程。

第 3.2 节的评分细节很重要。多轮里一旦答对可以提前停止，多个作答机会取最高分。实际产品如果只执行最后一版 SQL，测到的成功率可能不同。

### 为什么对同一题重复十次

作者对每题的重复得分取第 90 百分位，估计发挥较好时能达到的水平，再用第 90 与第 10 百分位之差衡量不稳定程度。先逐题计算，再跨题汇总，可以把题目之间的难度差异与同题反复执行的波动分开。

设两道示例题的得分都是百分制。第一题十次全是 60 分，第二题五次 20、五次 100。均值同为 60，分位差却分别为 0 和 80。第二题偶尔交出满分答案，对只能执行一次的用户仍有很大风险。十次重复得到的分位数也很粗，不宜把单题高分位当成模型的能力上限。

<div id="comparison" class="reading-point"></div>

## 实验分析

图 5 与正文分析显示，分轮条件下，高分位指标平均相对下降约 16%，分位差则平均相对增加约 112%。这是两个不同指标的相对变化，不能相加，也不能把 112% 当成错误率。

### 把要求再说一遍，能找回多少

附录表 5 缩小到代码、数据库、数学与动作四类任务。以下是 GPT-4o 的平均分，不能与前面的六任务平均直接拼接。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 5 · GPT-4o 四任务均分，增量按分轮组复算">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/59f6421e64707225fdf5b28840679a07-Paper-Conference.pdf#page=26">附录表 5 · GPT-4o 四任务均分，增量按分轮组复算 ↗</a></caption>
    <thead><tr><th scope="col">输入安排</th><th scope="col">得分 ↑</th><th scope="col">相对分轮</th></tr></thead>
    <tbody>
      <tr><th scope="row">完整原题</th><td>93.0</td><td>+33.9</td></tr>
      <tr><th scope="row">拼成一条消息</th><td>90.9</td><td>+31.8</td></tr>
      <tr><th scope="row">分轮提供</th><td>59.1</td><td>0</td></tr>
      <tr><th scope="row">每轮重复此前的用户要求</th><td>65.3</td><td>+6.2</td></tr>
      <tr><th scope="row">末轮集中回顾</th><td>76.6</td><td>+17.5</td></tr>
    </tbody>
  </table>
</div>

完整题改写成短句后一次拼接，少了 2.1 分。把同样的短句拆到多轮又少了 31.8 分。若用后一个差距做分母，末轮回顾找回约 55%。若对照完整原题，找回的比例约为 52%。

附录 N 说明，末轮组直接沿用已有的分轮记录，多追加一次完整回顾。每轮重复组则从头生成整段对话。两者的历史和回答机会都可能不同，线上系统也很难预知哪一轮是最后一轮。

<div id="open-question" class="reading-point"></div>

这提醒我在数据库助手里优先测一个具体改动。用户确认执行时，把已经确认的口径单独列出，并用上面那位跨月退款客户检查查询结果。实验可以固定同一段历史，分别追加普通重答请求和完整口径回顾，给两组相同的额外作答机会。这样才能估计多一次回答本身贡献了多少。这个对照尚未执行。

还可以保留所有用户消息，只删除或置换前几轮助手的猜测。让末轮输入长度与作答机会相同，观察错误是否仍沿用原来的口径，才能进一步检验模型有没有被自己的早期答案锚定。

论文测的是当时的模型和受控模拟。现实中用户可能改变目标、遗漏条件或中途离开。这里的 39% 适合说明为什么需要多轮评测，不能直接当作新一代模型在真实业务中的损失率。
