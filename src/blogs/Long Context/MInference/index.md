---
layout: post
title: "MInference｜长文档的第一枚输出为何要等这么久？"
description: "拆开离线模式搜索和在线关键位置选择，分析百万长度预填充的精度代价。"
topic: Long Context
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/long-context/minference/
---

<div id="study" class="reading-point"></div>

## 长输入的第一笔开销

用户只要一句摘要，模型也要先处理整份文档。在标准因果注意力中，长度从一万变成十万，允许的查询与键组合接近原先的一百倍。优化逐步生成对这部分成本帮助有限。MInference 把目标放在模型开始输出前的预填充。

<div id="mechanism" class="reading-point"></div>

## 先决定找哪种图案，再看当前内容

{% include paper-figure.html id="minference-fig-4" %}

原论文归纳三类模式。A 形偏向开头和近邻。纵列与斜线分别对应多个查询共同关注的位置、以及重复出现的相对距离。块稀疏模式则适合一片区域共同重要的情况。

离线阶段为不同头寻找合适的模式与预算。在线阶段再根据当前输入寻找实际的列、斜线或块。对纵列与斜线，可用最后一部分查询估计重要位置。若某条线索只对文档中段有用，后面的查询不再提它，这种近似就可能漏掉它。

具体看一列和一条斜线的区别。若所有问题都需要文首术语表，第 20 个位置会反复被选中，重要的是绝对列号。如果每个位置都依赖前 16 个词元，重要的是查询减键的相对距离。前者保留同一列，后者要让键的位置跟着查询移动。预算相同，两种索引能保住的证据完全不同。

<div id="comparison" class="reading-point"></div>

## 为什么速度和检索要在同一长度上测

表 3 固定 128K，比较各自的原模型和加上 MInference 后的 RULER 综合任务分。这样能看出稀疏计算在不同骨干上的影响方向。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · RULER 128K，得分越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2407.02490v2#page=7">表 3 · RULER 128K，得分越高越好 ↗</a></caption>
    <thead><tr><th scope="col">骨干</th><th scope="col">原模型</th><th scope="col">MInference</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">LLaMA-3-8B-262K</th><td>72.2</td><td>77.6</td><td>+5.4</td></tr>
      <tr><th scope="row">Yi-9B-200K</th><td>62.9</td><td>56.9</td><td>−6.0</td></tr>
      <tr><th scope="row">GLM-4-9B-1M</th><td>80.8</td><td>84.0</td><td>+3.2</td></tr>
    </tbody>
  </table>
</div>

Yi 的方向和另两款相反。原论文图 1 的百万词元加速只计预填充，无法把这里的 128K 得分配给它。Qwen2.5-1M 图 6 也提供了一个迁移反例。直接沿用原始方案，超过 400K 后部分单针检索准确率可以跌至 60% 或更低。加入与位置映射配合的筛选和预算细化，才恢复大部分表现。

### 把所有头强制改成同一种稀疏模式

表 4 固定 LLaMA-3-8B-Instruct-262K，改用 InfiniteBench。在同一骨干上限制可选模式，能比跨模型总分更直接地检验离线选型。口令和数字任务要求取回指定字符串，键值任务还要找对对应关系，英文选择题检验长文理解。末列是十项任务的原表均分。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · InfiniteBench 各任务得分（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2407.02490v2#page=9">表 4 · InfiniteBench 各任务得分（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">可用模式</th><th scope="col">英文选择</th><th scope="col">取口令</th><th scope="col">取数字</th><th scope="col">键值查询</th><th scope="col">均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">只用块稀疏</th><td>5.7</td><td>59.5</td><td>60.3</td><td>0.0</td><td>18.7</td></tr>
      <tr><th scope="row">只用纵列与斜线</th><td>62.1</td><td>100.0</td><td>100.0</td><td>5.0</td><td>37.1</td></tr>
      <tr><th scope="row">逐头选择</th><td>65.9</td><td>100.0</td><td>100.0</td><td>12.8</td><td>38.8</td></tr>
    </tbody>
  </table>
</div>

从第二行换到第三行，两项简单检索都已满分，均值提高 1.7 分，键值查询提高 7.8 分。选择只测口令会得出两者等价的结论。键值分即使改善后也只有 12.8，说明稀疏模式选择仍留下很大的关联检索误差。

<div id="open-question" class="reading-point"></div>

这说明测速度时应同步报告同一长度的证据命中率。做文档实验还可以把同一线索放在开头、中间、结尾，记录被保留比例和首 token 时间。它与后来的 QSA 有一个关键差别，QSA 专门训练了索引器，MInference 依靠已有注意力结构决定计算位置。

若 Yi 的额外漏选集中在少数头，可以只恢复这些头的密集计算，再看相同延迟预算下答案是否改善。这项定位实验尚未执行。

---

论文原文 · [arXiv 2407.02490v2](https://arxiv.org/pdf/2407.02490v2)

相关报告 · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }}) · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})
