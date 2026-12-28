---
layout: post
title: "在线蒸馏｜为什么学生写错以后，教师的分布更有用？"
description: "比较标准答案、教师答案和学生轨迹三种前缀，解释 Qwen3-8B 的训练对照。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/generalized-knowledge-distillation/
---

<div id="study" class="reading-point"></div>

## 学生会走到教材里没有的地方

一道增长率题中，学生第一步就把分母写成了本期值。若训练时一直给它正确的上文，它学到的是如何沿正确轨迹继续，很少练习在已有错误的情况下修正。生成时每一步都依赖自己写出的历史，两种前缀的分布因此逐渐分离。

<div id="mechanism" class="reading-point"></div>

## 谁先走到下一步

{% include paper-figure.html id="generalized-knowledge-distillation-algorithm-1" %}

GKD 让学生先生成序列，再让教师在这些位置提供下一词的概率分布。教师可能在某处提高「重新检查」或正确公式的概率。训练改变的是这些前缀下的预测分布，教师并没有为已经写出的错误提供必然可行的恢复路径。

算法 1 的 λ 控制用学生采样序列的批次比例。λ 为零时只读固定样本，为一时每批都沿学生实际生成的前缀学习。散度函数控制如何衡量两份概率分布的差距。改变 λ 改的是监督发生在哪里，改变散度改的是同一位置上怎么罚。

要分开看这两种选择，可以设想学生在算式中漏了一个负号。只读正确示范，教师从未看到错误的中间结果。学生先写，教师才有机会在已经漏写的前缀上分配概率。即便此时教师认为应该退回检查，训练信号仍取决于采用哪种分布距离。

<div id="comparison" class="reading-point"></div>

## 原论文图 1 为什么区分三种来源

{% include paper-figure.html id="generalized-knowledge-distillation-fig-1" %}

固定教师，用不同规模的 T5 学生分别在标注答案、教师生成答案和学生自采样答案上学习。把标注前缀换成教师前缀，改变示范内容。再换成学生前缀，则让监督覆盖模型部署时常访问的状态。论文还比较不同散度，因为小模型未必有能力同时拟合教师分布的所有模式。若要隔离前缀来源，必须保持散度和温度一致。

XSum 摘要用 ROUGE-2 看双词组重合，机器翻译用 BLEU 衡量与参考译文的匹配，GSM8K 直接看数学答案。图 1 中比较在线 GKD 和使用标注前缀的监督蒸馏，才能讨论学生走过的状态有没有帮助。另一个常被混用的数字来自指令微调实验。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 9 页 · 指令蒸馏前的准确率，末列为教师减学生">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2306.13649v3#page=9">第 9 页 · 指令蒸馏前的准确率，末列为教师减学生 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">T5-Large 学生</th><th scope="col">FLAN-T5-XL 教师</th><th scope="col">差距（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMLU</th><td>35.6%</td><td>52.4%</td><td>16.8</td></tr>
      <tr><th scope="row">BBH</th><td>31.25%</td><td>41.0%</td><td>9.75</td></tr>
    </tbody>
  </table>
</div>

两行测的是可借鉴的能力差距。MMLU 上的起始差距更大，并不意味着蒸馏后可以回收 16.8 个百分点。

### 固定师生与题库，只换前缀来源和散度

GSM8K 实验从已经用推理示范微调过的 T5-Base 出发，教师为 T5-XL。测试提供四个例题和外部计算器，按最终答案是否正确计分。图 7 的格子是相对学生起点的准确率增量，摘录其中三列。

{% include paper-figure.html id="generalized-knowledge-distillation-fig-7" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7 · GSM8K 测试集，准确率增量（百分点）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2306.13649v3#page=8">图 7 · GSM8K 测试集，准确率增量（百分点）↑ ↗</a></caption>
    <thead><tr><th scope="col">学生自采样占比</th><th scope="col">正向 KL</th><th scope="col">JSD（0.5）</th><th scope="col">反向 KL</th></tr></thead>
    <tbody>
      <tr><th scope="row">0%</th><td>4.7</td><td>5.1</td><td>5.7</td></tr>
      <tr><th scope="row">50%</th><td>6.8</td><td>6.4</td><td>6.9</td></tr>
      <tr><th scope="row">100%</th><td>8.8</td><td>7.0</td><td>8.0</td></tr>
    </tbody>
  </table>
</div>

固定正向 KL，由全用既有示范改成全由学生采样，改善幅度多 4.1 个百分点。横向读，零自采样时反向 KL 更好，全自采样时正向 KL 更好。两个选择相互影响。只拿一组损失函数作比较，可能漏掉这种排序反转。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　只在学生第一次偏离参考之后切换到教师监督，固定教师调用数。若后续错误率下降，说明恢复路径比重复学习正确开头更值得投入。</p>

## Qwen3 把两类蒸馏接在一起

先用教师两种回答模式的完整输出做离线蒸馏，再让学生选择模式、生成上文，并在这些上文上对齐教师分布。表 21 中 8B 的 AIME 2025 主分数从离线起点 42.8 提至 65.5，同起点追加 RL 为 55.5。已有教师是这项比较的重要资源。

Qwen3.5-Omni 还用文字条件生成的回答监督语音输入。阅读同名方法时，需要分别确认谁产生前缀、教师看到哪种模态、训练目标是离散答案还是逐位置分布。

---

论文原文 · [arXiv 2306.13649v3](https://arxiv.org/pdf/2306.13649v3)

相关报告 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen3-Coder-Next]({{ '/technical-reports/qwen3-coder-next/' | relative_url }}) · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }})
