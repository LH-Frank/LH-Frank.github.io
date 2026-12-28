---
layout: page
title: "Qwen3 Embedding｜怎样分辨召回、重排和合成数据的贡献？"
permalink: /technical-reports/qwen3-embedding/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2506.05176v3](https://arxiv.org/pdf/2506.05176v3)

<div id="study" class="reading-point"></div>

假设问题是「哪一版报告更改了公司的收入口径」。同一家公司的旧报告是很难的负例，另一份明确写出新口径的公告又可能是漏标的正例。简单地把所有非标注文档推远，会同时伤害这两种情况。

<div id="mechanism" class="reading-point"></div>

## 两级模型的错误边界

{% include paper-figure.html id="qwen3-embedding-fig-1" %}

向量模型分别编码问题和文档，可提前构建索引。训练采用改进的对比目标，纳入显式难负例和批内多个方向的比较，并屏蔽部分重复或异常高相似的候选。相似度筛选只能降低假负例风险，真正容易混淆的旧版本也可能被屏蔽。

重排模型联合读取指令、问题和候选，以回答 yes 与 no 的相对倾向打分。召回阶段决定哪些文档能进入比较，重排阶段决定它们的顺序。若正确版本没进入前 100，重排器也找不回它。

<div id="comparison" class="reading-point"></div>

### 把同一百个候选交给不同的重排器

表 4 固定由 0.6B 向量模型提供前 100 名。首行沿用它的原始排序，随后分别换用不同重排器。MTEB-R 和 CMTEB-R 取英、中评测中的检索子集，代码列单独观察程序相关查询。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 固定候选的检索任务得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2506.05176v3#page=8">表 4 · 固定候选的检索任务得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">重排方式</th><th scope="col">MTEB-R</th><th scope="col">CMTEB-R</th><th scope="col">MTEB-Code</th></tr></thead>
    <tbody>
      <tr><th scope="row">原始向量顺序</th><td>61.82</td><td>71.02</td><td>75.41</td></tr>
      <tr><th scope="row">BGE-reranker-v2-m3</th><td>57.03</td><td>72.16</td><td>41.38</td></tr>
      <tr><th scope="row">Qwen3-Reranker-0.6B</th><td>65.80</td><td>71.31</td><td>73.42</td></tr>
      <tr><th scope="row">Qwen3-Reranker-4B</th><td>69.76</td><td>75.94</td><td>81.20</td></tr>
      <tr><th scope="row">Qwen3-Reranker-8B</th><td>69.02</td><td>77.45</td><td>81.22</td></tr>
    </tbody>
  </table>
</div>

同为 0.6B 的 Qwen 重排器让英文检索多 3.98 分，却让代码检索少 1.99 分。扩大到 8B，代码列只比 4B 多 0.02 分，英文反而低 0.74 分。要为代码库决定是否增加第二次推理，还需要记录这 100 份候选的处理时延。

## 三个训练环节如何比较

{% include paper-figure.html id="qwen3-embedding-fig-2" %}

向量模型先用合成配对做弱监督，控制语言、长度与难度，再以高质量数据监督微调，最终对多个检查点作球面插值。重排模型跳过第一阶段。表 5 给出了 0.6B 向量模型的分项结果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 0.6B 向量模型在三套评测上的训练消融">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2506.05176v3#page=8">表 5 · 0.6B 向量模型在三套评测上的训练消融 ↗</a></caption>
    <thead><tr><th scope="col">训练配置</th><th scope="col">MMTEB</th><th scope="col">英文 MTEB</th><th scope="col">CMTEB</th></tr></thead>
    <tbody>
      <tr><th scope="row">只有合成数据</th><td>58.49</td><td>60.63</td><td>59.78</td></tr>
      <tr><th scope="row">去掉合成数据</th><td>61.21</td><td>65.59</td><td>63.37</td></tr>
      <tr><th scope="row">去掉模型合并</th><td>62.56</td><td>68.18</td><td>64.76</td></tr>
      <tr><th scope="row">完整流程</th><td>64.33</td><td>70.70</td><td>66.33</td></tr>
    </tbody>
  </table>
</div>

去掉合成数据，英文与中文分别下降 5.11 和 2.96 分。去掉合并则下降 2.52 和 1.57 分。英文的两种降幅相差 2.59 分。只用合成数据仍远低于完整流程，支持分阶段使用数据。不同配置的计算预算可能不同，两个差值也不能相加解释成独立贡献。

## 缩短向量时应重测什么

表 1 列出的 0.6B、4B、8B 默认维度为 1,024、2,560 和 4,096，均支持自定义维度。对实际检索系统，我会先在不同维度重建索引，记录 Recall@100 和索引大小。再用同一重排器测 nDCG@10，区分向量压缩导致的候选丢失与名次变化。

Recall@100 看相关文档有多少进入候选集，nDCG@10 给排在前面的相关结果更高权重。综合任务均分无法给出目标文档排在第几位。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按年份相同或不同构造近邻负例。只在正确版本已入围的查询上测排序，再列出全部查询的召回上限。</p>

## 相关论文笔记

[Matryoshka Representation Learning]({{ '/blogs/retrieval/matryoshka-representation-learning/' | relative_url }}) · [Chinchilla]({{ '/blogs/pre-training/chinchilla/' | relative_url }})

同系列阅读 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
