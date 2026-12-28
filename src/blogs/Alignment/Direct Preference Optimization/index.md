---
layout: post
title: "DPO｜不用单独训练奖励模型，偏好信号从哪里来？"
description: "将一个最小回答对代入目标函数，比较 Qwen2 的在线配对与 Qwen2.5 的离线验证。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/direct-preference-optimization/
---

<div id="study" class="reading-point"></div>

## 同一句话的两个版本

问题要求只输出数字，回答甲为「25%」，乙为「根据计算结果可以得知，答案为 25%」。两者都算对了，甲更符合格式。只拿甲做监督，模型不知道乙输在什么地方。偏好对至少告诉模型，这两份候选之间应该拉开方向明确的差距。

<div id="mechanism" class="reading-point"></div>

## 正负回答怎样进入损失

{% include paper-figure.html id="direct-preference-optimization-fig-1" %}

DPO 为每个回答计算当前策略相对参考策略的对数概率变化，再比较甲乙的变化。设甲的相对概率变成参考策略的两倍，乙降为一半，偏好间隔就是 log 4。乘上温度系数后送入 sigmoid，用二分类损失鼓励正例领先。这个目标允许甲乙的绝对概率都下降，只要相对间隔改善，因此审查训练时还要看正例本身的概率。

把同一对回答的概率都除以二，若参考策略保持不变，两者相对参考的对数变化各减去同样的 log 2，差值仍然不动。这解释了为什么一个训练批次的成对准确率可以很好，真正生成时用户喜欢的答案却更少出现。需要同步追踪模型把剩余概率分配给了哪些没有参加比较的回答。

<div id="comparison" class="reading-point"></div>

## 为什么原论文比较奖励与偏离程度

从带 KL 约束的奖励最大化可以得到策略概率比与隐式奖励的关系。对同一问题比较两份回答时，与回答无关的归一化项抵消。原文图 2 在可测奖励的设置下绘制奖励与相对参考策略 KL 的关系。若允许一种方法离起点更远，单比奖励无法说明哪一种更新更有效。摘要任务再用偏好胜率检验开放表达。

{% include paper-figure.html id="direct-preference-optimization-fig-2" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 2 右幅 · TL;DR，温度 0，GPT-4 判胜，按图估读">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2305.18290v3#page=7">图 2 右幅 · TL;DR，温度 0，GPT-4 判胜，按图估读 ↗</a></caption>
    <thead><tr><th scope="col">策略</th><th scope="col">共同对手</th><th scope="col">偏好胜率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">PPO</th><td>数据集参考摘要</td><td>约 57%</td></tr>
      <tr><th scope="row">DPO</th><td>数据集参考摘要</td><td>约 61%</td></tr>
    </tbody>
  </table>
</div>

两行都与参考摘要比较。相差约 4 个百分点无法推出直接对战胜率，两种策略可能恰好赢在不同文章上。IMDb 上固定 KL 再读奖励，才是在控制策略偏移后比较能拿到多少奖励。

### 把裁判换成人，结论还成立吗

论文第 6.4 节换了比较对象。这里各候选直接对阵温度 0 的 PPO，DPO 与 SFT 的采样温度为 0.25，PPO-1 的温度为 1.0。GPT-4 的简单提示只问哪份摘要更好，另一版还要求考虑简洁性。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · TL;DR，对贪心 PPO 的偏好胜率与逐题一致率（%）">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2305.18290v3#page=10">表 2 · TL;DR，对贪心 PPO 的偏好胜率与逐题一致率（%） ↗</a></caption>
    <thead><tr><th scope="col">候选</th><th scope="col">简单提示胜率</th><th scope="col">强调简洁胜率</th><th scope="col">人评胜率</th><th scope="col">简洁裁判与人一致</th></tr></thead>
    <tbody>
      <tr><th scope="row">DPO</th><td>47</td><td>54</td><td>58</td><td>67</td></tr>
      <tr><th scope="row">SFT</th><td>27</td><td>32</td><td>43</td><td>79</td></tr>
      <tr><th scope="row">PPO-1</th><td>13</td><td>12</td><td>17</td><td>85</td></tr>
    </tbody>
  </table>
</div>

DPO 这一行，改变裁判提示就让胜率从五成以下跨到五成以上。强调简洁后，与人评的胜率差从 11 缩到 4 个百分点，逐题一致率却从原表的 70% 降为 67%。平均偏好接近和每题选择一致可以朝相反方向变动。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让同一批文章的两个候选直接交手，随机交换顺序并匹配长度。再请人单独标出事实错误，检查裁判偏好与忠实性是否同向。</p>

## 在线采样与 DPO 可以共存

Qwen2 先用固定偏好对，再用当前模型生成候选，让奖励模型排序后继续做 DPO。Qwen2.5 离线阶段用执行结果和答案匹配构造偏好对。Qwen2.5-Omni 则把候选换成语音，用词错误率和停顿辅助排序。DPO 省去了在目标函数内部单独拟合显式奖励的必要，外部创建标签仍可能需要模型或人工判断。

---

论文原文 · [arXiv 2305.18290v3](https://arxiv.org/pdf/2305.18290v3)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }})
