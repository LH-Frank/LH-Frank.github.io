---
layout: post
title: "Best-fit Packing｜少切断几份文档，为什么会影响代码编辑？"
description: "用相同 token 预算比较连续切分、补齐与装箱，追踪补丁相似度和空补丁率。"
topic: Pre-training
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/pre-training/fewer-truncations/
---

<div id="study" class="reading-point"></div>

## 数据没有丢，依赖关系却断了

设训练序列最多容纳 10 个 token，四段文档依次长 6、7、4、3。拼完每 10 个位置切一次，第二篇被分成两段。下一段若从函数体中间开始，前面的签名已经不在上下文中。每个 token 都还存在，但模型失去一次利用签名预测实现的机会。

<div id="mechanism" class="reading-point"></div>

## 剩余空间怎样决定下一篇放在哪里

{% include paper-figure.html id="fewer-truncations-fig-1" %}

把 6 和 4 放在一起，7 和 3 放在一起，仍是两个样本，文档全部完整。Best-fit Packing 为新文档寻找能放下它、放完剩余空间又尽量小的容器。超过单个窗口的文档仍然需要切分或另行处理。

每次给文档找一个放得下且装完后余量最小的序列，尽量把大空位留给后面的长篇。如果单篇本身超过上限，再好的装箱顺序也无法原样放入，必须单独说明超长样本是切开还是舍弃。

举一个容量为 8 的例子。两条已打开的序列分别空 5 和 3 个位置，新文档长 3。先放进只空 3 的那条，后续长 5 的文档就能完整放下。若把它放进空 5 的那条，虽然总空位仍有 5，却已分散成 2 和 3。注意力掩码能禁止读到别篇的内容，无法把这些空位重新连起来。

<div id="comparison" class="reading-point"></div>

## 为什么要同时测紧凑度和任务表现

原论文表 2 在自然语言和编程语料上比较训练样本数量。2K 和 8K 设置中，装箱增加的序列数量不超过 0.01%。这能排除通过大量填充换取更少截断的解释。对不同文档长度分布，仍需重新统计碎片率和填充率。

名称错误是另一种更接近代码依赖的观察量。若调用和定义共同进入上下文，模型可能更少引用不存在的变量或函数。通过率还要求整段程序满足所有测试。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9 · 相同 2K 序列长度，未定义名称率 ↓ 与 pass@1 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.10830v2#page=9">表 9 · 相同 2K 序列长度，未定义名称率 ↓ 与 pass@1 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">切分方式</th><th scope="col">未定义名称</th><th scope="col">一次通过</th></tr></thead>
    <tbody>
      <tr><th scope="row">HumanEval</th><td>连续拼接</td><td>5.10%</td><td>17.54%</td></tr>
      <tr><th scope="row">HumanEval</th><td>装箱</td><td>2.41%</td><td>18.32%</td></tr>
      <tr><th scope="row">MBPP</th><td>连续拼接</td><td>9.52%</td><td>22.60%</td></tr>
      <tr><th scope="row">MBPP</th><td>装箱</td><td>3.97%</td><td>23.48%</td></tr>
    </tbody>
  </table>
</div>

MBPP 的未定义名称率降了 5.55 个百分点，相对降幅约 58.3%，一次通过率却只涨了 0.88 个百分点。HumanEval 也呈现同样方向。程序还可能有边界或逻辑错误，汇总率无法告诉我们修好名称的那批程序最后有没有通过。

### 把跨文档掩码单独拿出来测

附录 C.3 加训一个 2K 自然语言模型，保留连续拼接，只屏蔽跨文档注意力。第一、二行比较掩码，第二、三行保持掩码再比较装箱。阅读理解和按上下文回答看任务得分，摘要用 ROUGE-2 看相邻词对重合。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 10 · 自然语言模型，2K，验证困惑度与下游任务">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.10830v2#page=19">表 10 · 自然语言模型，2K，验证困惑度与下游任务 ↗</a></caption>
    <thead><tr><th scope="col">切分</th><th scope="col">跨文档屏蔽</th><th scope="col">困惑度 ↓</th><th scope="col">阅读 ↑</th><th scope="col">上下文 ↑</th><th scope="col">摘要 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">拼接</th><td>关</td><td>9.64</td><td>46.71%</td><td>40.60%</td><td>12.16</td></tr>
      <tr><th scope="row">拼接</th><td>开</td><td>9.53</td><td>47.92%</td><td>42.41%</td><td>11.79</td></tr>
      <tr><th scope="row">装箱</th><td>开</td><td>9.53</td><td>48.92%</td><td>46.30%</td><td>13.14</td></tr>
    </tbody>
  </table>
</div>

只开掩码就能把困惑度降到 9.53，摘要分反而低 0.37。保留掩码再装箱，困惑度按展示精度持平，上下文任务多 3.89 个百分点，摘要多 1.35。这里仍缺装箱但允许跨文档读取的一组，无法完整估计两个因素的交互。

Qwen3-Coder-Next 表 13 固定 73B token，普通拼接切分与基础装箱的空补丁率分别为 38.94% 和 36.26%。再比较超长文档策略，切分与丢弃对应的平均补丁相似度分别为 20.17% 和 20.84%。报告正文指出主要实验仍采用切分。局部指标占优不代表应该从训练中删掉所有长文件。

<div id="open-question" class="reading-point"></div>

## 如何验证真正保住了依赖

可在带有定义和调用关系的文件中标记跨边界引用。固定语料后比较两种打包方式让定义和调用共同出现的比例，再分别检查能否定位目标文件、能否生成非空补丁和最终测试是否通过。三个指标分别定位上下文、编辑和行为层面的错误。

对每个程序同时记录名称解析及功能通过，追踪修好名称以后究竟被哪些错误卡住。

---

论文原文 · [arXiv 2404.10830v2](https://arxiv.org/pdf/2404.10830v2)

相关报告 · [Qwen3-Coder-Next]({{ '/technical-reports/qwen3-coder-next/' | relative_url }})
