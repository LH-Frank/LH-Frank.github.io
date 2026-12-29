---
layout: post
title: "技术报告 Evaluation|FactorLLM1.0 Technical Report"
description: "逐行核对公开题库，分清目标去重、有效回答和逐因子增量的分母，再检查十个基线种子的影响。"
archive_title: "FactorLLM-Benchmark｜50 道开放题对应多少种目标公式？"
topic: Evaluation
lang: zh-CN
date: 2026-12-29 00:00:00 +0800
permalink: /blogs/evaluation/factorllm-benchmark/
---

Yuehan Jin 等，AlphaEnd Labs · [arXiv:2612.41077v1](https://arxiv.org/abs/2612.41077v1) · [报告 PDF](https://arxiv.org/pdf/2612.41077v1) · [评测仓库，e0a525b](https://github.com/alphaend-labs/factorllm-benchmark/tree/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3) · [Library 模型卡](https://huggingface.co/alphaend-labs/factorllm-1.0-qwen3.8-27b-library)

## Summary

公开题库的 Hard 文件第 9、10、11 行提出了三个不同的问题，最后都指向同一个目标表达式。对一个问答系统来说，这是三次回应研究者的机会。对想要一组不同参考特征的人来说，目标只有一个。按[作者题库](https://github.com/alphaend-labs/factorllm-benchmark/blob/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3/data/README.md)原始字符串复核，50 道开放题有 **45 种参考目标式**。

## 领域问题

[FactorLLM 报告](/technical-reports/factorllm-1-0/)里的有效因子数从 41/50 到 50/50 不等。这个分数统计能提取表达式的题数。即使每题都有输出，也需要再检查同一公式是否被反复写出，以及不同公式在数据上是否产生近乎相同的排序。

<div id="study" class="reading-point"></div>

## 研究动机

假设一份问卷给三个不同的起始表达式，都要求推导出同一个目标。一个模型只会答这三题，另一个只会答三个互不相同的目标。按题计两者都答对三道，按答出的目标种类计却是 1 对 3。哪种成绩有用，取决于研究者要覆盖提问方式，还是扩充候选库。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="factorllm-fig-2" caption="图中研报分支以关系出题，因子库分支可以从部件出题。起点不同的任务能够共享同一目标，保留出题关系才便于追查。" %}

**第一步，按字段复核。** 固定作者仓库 e0a525b，逐行读取 [Easy](https://github.com/alphaend-labs/factorllm-benchmark/blob/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3/data/easy.jsonl)、[Medium](https://github.com/alphaend-labs/factorllm-benchmark/blob/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3/data/medium.jsonl) 和 [Hard](https://github.com/alphaend-labs/factorllm-benchmark/blob/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3/data/hard.jsonl)。前两组取 `reference_expression`，最后一组取 `expression_j_qlib`。下表按字符串完全相等去重，未化简代数表达式。结果来自本站复核。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="公开题库 e0a525b · 按原始字段计数，单位为条">
  <table>
    <caption class="evidence-note"><a href="https://github.com/alphaend-labs/factorllm-benchmark/blob/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3/data/README.md">公开题库 e0a525b · 按原始字段计数，单位为条 ↗</a></caption>
    <thead><tr><th scope="col">分组</th><th scope="col">题数</th><th scope="col">不同问题文本</th><th scope="col">不同目标式</th><th scope="col">出现多次的目标种类</th></tr></thead>
    <tbody>
      <tr><th scope="row">Easy</th><td>100</td><td>100</td><td>100</td><td>0</td></tr>
      <tr><th scope="row">Medium</th><td>100</td><td>100</td><td>100</td><td>0</td></tr>
      <tr><th scope="row">Hard</th><td>50</td><td>50</td><td>45</td><td>4</td></tr>
    </tbody>
  </table>
</div>

Hard 的重复组按文件行号从 1 算起，分别为 1 和 3、8 和 12、9 至 11、17 和 18。三对加一组三题，共占 9 行，余下 41 个目标只出现一次。于是 41 + 4 = 45。三个难度之间没有完全相同的目标字符串。这项检查没有排除代数等价、近似同义或训练集重合。

在固定版本仓库的根目录运行下段即可复核分组。保留行号便于回到原问题检查修改方向。

```python
import json
from collections import defaultdict
from pathlib import Path

for level in ("easy", "medium", "hard"):
    field = "reference_expression"
    if level == "hard":
        field = "expression_j_qlib"
    groups = defaultdict(list)
    questions = set()
    path = Path(f"data/{level}.jsonl")
    with path.open(encoding="utf-8") as rows:
        for number, line in enumerate(rows, 1):
            item = json.loads(line)
            groups[item[field]].append(number)
            questions.add(item["query"])
    print(level, len(questions), len(groups),
          [ids for ids in groups.values() if len(ids) > 1])
```

**第二步，确认判分规则。** 前两组先归一化常见写法，再比较直接匹配或语法树等价。原文第 4.4 节指出，分母多一个防零的小量可能改变判分。直接删掉这个常数也有风险。当分母等于零时，两条公式的定义域就不同。报告保留主规则，另做敏感性检查。

**第三步，区分三种回测。** 打开[固定版本配置](https://github.com/alphaend-labs/factorllm-benchmark/blob/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3/configs/backtest.yaml)。默认训练段为 2016 至 2020 年，2021 年验证，测试段从 2022 年 1 月 1 日到 2025 年 12 月 26 日。标签来自后两个收盘价的比值，策略成交价字段为开盘价。组合取前 50 名，n_drop 为 5，开仓费率 0.0005，平仓费率 0.0015。这些是仓库默认值，无法据此确认论文每次运行的最终覆盖参数。

全库把候选共同交给 LightGBM，单因子检查每条特征的独立排序相关，增量每次向 Alpha158 添加一个候选。三者分别检验组合可用性、单独关联和已有库之外的信息。模型产生的答案可以不同于参考式，不能拿 45 去替换论文的 50。

<div id="comparison" class="reading-point"></div>

## 实验分析

{% include paper-figure.html id="factorllm-fig-1" caption="斜纹柱按列取最好的本地微调结果。最后两列是加入候选后表现改善的占比，需要和平均改变量一起看。" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3、4 节选 · 有效题数、加入 Alpha158 后的正向占比与平均增量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=10">表 3、4 节选 · 有效题数、加入 Alpha158 后的正向占比与平均增量 ↗</a></caption>
    <thead><tr><th scope="col">候选来源</th><th scope="col">有效题</th><th scope="col">Rank IC 改善率</th><th scope="col">ΔRank IC</th><th scope="col">ARR 改善率</th><th scope="col">ΔARR，百分点 ± 标准误</th></tr></thead>
    <tbody>
      <tr><th scope="row">基座</th><td>47/50</td><td>66%</td><td>+0.0005</td><td>43%</td><td>+0.06 ± 0.13</td></tr>
      <tr><th scope="row">Library</th><td>41/50</td><td>76%</td><td>+0.0007</td><td>51%</td><td>+0.15 ± 0.13</td></tr>
      <tr><th scope="row">Kimi-K3</th><td>50/50</td><td>76%</td><td>+0.0009</td><td>40%</td><td>−0.01 ± 0.12</td></tr>
    </tbody>
  </table>
</div>

Rank IC 看预测排序与目标排序的相关性，ARR 看历史模拟的年化收益率。两列改善率都以增加为好。Library 与 Kimi-K3 的 Rank IC 改善率都印作 76%，有效题数却相差 9。两行的平均增量也不同。一个很小的正增量和一个很大的正增量在改善率里各记一次。

再看基线。[表 4 下方](https://arxiv.org/pdf/2612.41077v1#page=10)给出十个种子平均 ARR 约 2.09%，默认种子 42 恰好得到最高的 3.90%。举一个固定候选结果为 2.24% 的算例，减十种子均值是 +0.15 个百分点，减默认种子是 −1.66 个百分点。这个符号翻转只改了参照值。若候选端也受随机种子影响，应该同时重跑基线和候选。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　同时输出按题平均、按参考目标先组内平均再组间平均、按模型生成式去重后的结果。前两项检查重复目标的权重，第三项检查实际候选多样性。固定同一组种子和时间段，在种子内求差，再按目标组汇总不确定性。</p>

这里执行了题库计数和差值复算。尚未拿到逐题生成、逐种子结果，不能判断改用目标等权后哪个模型会排在前面。
