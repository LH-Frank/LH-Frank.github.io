---
layout: page
title: "技术报告 FactorLLM|FactorLLM1.0 Technical Report"
description: "把图 1 的逐项最优还原为三个独立模型，核查 250 道题，分开看公式匹配、解释、因子覆盖和增量回测。"
model: FactorLLM
lang: zh-CN
date: 2026-12-29 00:00:00 +0800
permalink: /technical-reports/factorllm-1-0/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape | replace: '|', '|<wbr>' }}

Yuehan Jin 等，AlphaEnd Labs · [arXiv:2612.41077v1](https://arxiv.org/abs/2612.41077v1) · [报告 PDF](https://arxiv.org/pdf/2612.41077v1) · [评测仓库，e0a525b](https://github.com/alphaend-labs/factorllm-benchmark/tree/e0a525b5813e5b8aa72ac3e6499d026d8510c1a3) · [Library 模型卡](https://huggingface.co/alphaend-labs/factorllm-1.0-qwen3.8-27b-library)

<div id="study" class="reading-point"></div>

一位研究员看完摘要图，想下载那个“排序相关性 0.0450、年化收益率 5.28%、最大回撤 12.1%”的模型。**三个数字分别来自 Library、Distill、Report 三套权重。** 把它们放在一起可以看出三类数据各自有用在哪里，却找不到一套权重能同时交出这张成绩单。

这份 12 月 24 日提交、25 日列入 arXiv 公告的技术报告来自 AlphaEnd Labs。研究团队沿用 Qwen3.8-27B 的基座架构，针对金融因子挖掘做监督微调，主要检验不同训练数据能改变哪些能力。

{% include paper-figure.html id="factorllm-fig-1" %}

金融因子是一条把价格、成交量等观测转换成数值特征的规则。研究员可以问三个逐渐变难的问题。给定两个部件，模型能不能按要求组合？给定研究关系，能不能解释修改的理由？把生成的表达式交给相同的下游模型，它能否在已有特征之外提供信息？回答这三个问题，各自需要不同的参照物。

<div id="mechanism" class="reading-point"></div>

## 一条公式怎样变成训练样本

{% include paper-figure.html id="factorllm-fig-2" %}

**研报路径保留推导依据。** 在 1,800 多份报告里，作者先选出 120 份适合挖掘因子的报告。系统把文档转成带章节的文本，提取字段、窗口和公式，给因子两两标记有方向的关系。若目标因子只是把原式的某个统计量换掉，就能围绕这一步出题。生成器看得到目标，交给学生的问题要删去目标名称和公式指纹，证据中也会去掉历史回测数值。其余报告用于有出处的金融问答。

**因子库路径约束能写的表达式。** 系统把可解析的公式拆成抽象语法树，记录算子、参数和子树。生成题从字段表出发，组合题先交给模型两个部件。归一化后去重，再检查解释有没有把信号方向说反。术语与语法任务则提供字段含义和算子规则。这几步能排除一部分形式错误，暂时回答不了特征是否有用。

**教师路径先验算再收录。** DeepSeek、GPT 等模型提出候选，系统提取表达式，检查解析和计算，再用 Alpha-Kernel 筛选。学生学习通过筛选的文字推导与答案。回测在这里决定样本能否进入训练集，训练目标仍是逐词预测。报告未给出足以完整重建筛选集合的全部阈值与原始轨迹。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 与第 3.2 节 · 来源记录数及固定预算实验的用法">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=5">表 1 与第 3.2 节 · 来源记录数及固定预算实验的用法 ↗</a></caption>
    <thead><tr><th scope="col">来源</th><th scope="col">监督任务</th><th scope="col">记录数</th><th scope="col">主对照</th></tr></thead>
    <tbody>
      <tr><th scope="row">研报</th><td>因子关系推导</td><td>694</td><td>Report 抽 200</td></tr>
      <tr><th scope="row">其他研报</th><td>金融问答</td><td>35,796</td><td>未单列训练</td></tr>
      <tr><th scope="row">因子库</th><td>从目标生成</td><td>1,932</td><td>Library 取 61</td></tr>
      <tr><th scope="row">因子库</th><td>已知部件组合</td><td>779</td><td>Library 取 139</td></tr>
      <tr><th scope="row">定义</th><td>术语</td><td>469</td><td>未单列训练</td></tr>
      <tr><th scope="row">定义</th><td>语法</td><td>845</td><td>未单列训练</td></tr>
      <tr><th scope="row">教师</th><td>回测筛选轨迹</td><td>680</td><td>Distill 抽 200</td></tr>
    </tbody>
  </table>
</div>

生成任务的 718 条优选样本已经包含在 1,932 条之中。表中七行相加是 41,195 条来源记录。主对照训练了三个模型，每个只看 200 条。不要用 41,195 去估算一次微调的步数。

**基座改写和参数更新分两次完成。** 先把原问题和目标答案一起交给 Qwen3.8-27B，让它按自己的表述习惯重写答案。再用问题预测改写后的推导与答案，最小化这些目标词元的负对数似然。第一遍能看到参考答案，第二遍学习如何在没有答案时生成。作者未设置保留原文的对照组，无法从这三组实验估计改写本身的收益。

[第 3.2 节](https://arxiv.org/pdf/2612.41077v1#page=8)对所有线性层加秩 8 的 [LoRA](/blogs/alignment/lora/)。两张 48 GB A6000 上使用 BF16、ZeRO-3 和梯度检查点，单卡批量 1，累积 4 步，学习率 0.0001，预热 10% 后余弦调度，共 3 轮。截断上限为 8,192 个词元。不同来源的推导长短不同，固定条数没有固定有效监督词元数。模型卡说明发布时已合并权重，未公开训练集。有关改写后该检查哪些字段，见[从一条关系生成训练题](/blogs/alignment/factorllm-supervision/)。

<div id="comparison" class="reading-point"></div>

## 实验一　公式写对、解释到位和交出答案

FactorLLM-Benchmark 用中文出题。Easy 的 100 题里有 73 道组合、27 道生成。Medium 的 100 题里有 88 道字段替换、8 道参数修改、4 道组合。两组按归一化公式或语法树等价计正确。给定原式再改一个字段，可能比从约束重建整条公式更容易，因此不能把两组分数直接当作难度曲线。

Hard 有 50 道开放题。DeepSeek-v4-pro 给出两个百分制分数，完整性考察约束、可实施性等维度，可解释性检查参考要点覆盖。空答等情况不进裁判均分，但有效表达式仍以全部 50 题为分母。下表各列越高越好。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 及表 3 的覆盖列 · 两组正确率为 %，裁判为分，最后一列为题数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=9">表 2 及表 3 的覆盖列 · 两组正确率为 %，裁判为分，最后一列为题数 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">Easy</th><th scope="col">Medium</th><th scope="col">完整性</th><th scope="col">可解释性</th><th scope="col">可提取</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen3.8-27B</th><td>46</td><td>87</td><td>97.5</td><td>71.8</td><td>47/50</td></tr>
      <tr><th scope="row">Report</th><td>46</td><td>85</td><td>95.9</td><td>77.5</td><td>43/50</td></tr>
      <tr><th scope="row">Library</th><td>57</td><td>86</td><td>95.7</td><td>72.1</td><td>41/50</td></tr>
      <tr><th scope="row">Distill</th><td>45</td><td>88</td><td>97.8</td><td>68.6</td><td>48/50</td></tr>
      <tr><th scope="row">DeepSeek-v4-pro</th><td>31</td><td>88</td><td>93.1</td><td>65.6</td><td>49/50</td></tr>
      <tr><th scope="row">Qwen-3.8-max 低档</th><td>32</td><td>89</td><td>90.1</td><td>64.2</td><td>44/50</td></tr>
      <tr><th scope="row">Kimi-K3</th><td>49</td><td>86</td><td>98.6</td><td>75.0</td><td>50/50</td></tr>
    </tbody>
  </table>
</div>

与共同基座相比，Library 多答对 11 道 Easy，却少交出 6 条可提取的 Hard 表达式。Report 可解释性高出 5.7 分，同时可提取数少 4。若读者需要的是每一道题都能进入下一环节，先看最后一列。三个 API 模型给出外部参照，推理预算不同，而且 DeepSeek 同时担任裁判，无法用它们隔离训练数据的作用。

## 实验二　把所有候选一起用，还是逐个加到旧库

报告在沪深 300 数据上用 LightGBM 做下游预测。全库实验把一个模型的候选一起使用。对应的得分来自一整个候选集合，候选数随有效回答数变化。IC 衡量预测值与目标的线性相关，Rank IC 衡量次序相关。单因子列先分别评估，再对有定义的结果取平均。ARR 是年化收益率，IR 是信息比率，MDD 是最大回撤幅度。除 MDD 越小越好，其余列按原文取大。这里的收益和风险仅描述历史模拟。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 全库单次回测与单因子均值。ARR 和 MDD 为 %，其余无量纲">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=10">表 3 · 全库单次回测与单因子均值。ARR 和 MDD 为 %，其余无量纲 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">全库 IC</th><th scope="col">全库 Rank IC</th><th scope="col">ARR</th><th scope="col">IR</th><th scope="col">MDD ↓</th><th scope="col">单因子平均 Rank IC</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen3.8-27B</th><td>0.0158</td><td>0.0438</td><td>4.77</td><td>0.66</td><td>14.4</td><td>0.0186</td></tr>
      <tr><th scope="row">Report</th><td>0.0162</td><td>0.0422</td><td>3.79</td><td>0.56</td><td>12.1</td><td>0.0195</td></tr>
      <tr><th scope="row">Library</th><td>0.0170</td><td>0.0450</td><td>4.60</td><td>0.60</td><td>13.7</td><td>0.0177</td></tr>
      <tr><th scope="row">Distill</th><td>0.0148</td><td>0.0401</td><td>5.28</td><td>0.74</td><td>12.4</td><td>0.0171</td></tr>
      <tr><th scope="row">DeepSeek-v4-pro</th><td>0.0155</td><td>0.0422</td><td>2.77</td><td>0.40</td><td>9.6</td><td>0.0183</td></tr>
      <tr><th scope="row">Qwen-3.8-max 低档</th><td>0.0109</td><td>0.0366</td><td>1.60</td><td>0.23</td><td>10.8</td><td>0.0199</td></tr>
      <tr><th scope="row">Kimi-K3</th><td>0.0188</td><td>0.0440</td><td>8.06</td><td>1.13</td><td>11.7</td><td>0.0196</td></tr>
    </tbody>
  </table>
</div>

Library 在本地模型中全库 Rank IC 最高，单因子平均 Rank IC 却低于基座。候选之间可能互补，也可能受特征数量、树模型抽样影响。只看这两列分不清原因。Distill 的单次全库 ARR 比基座多 0.51 个百分点，排序相关性却少 0.0037。排序衡量整个截面，组合结果还取决于哪些样本被选入以及换手成本。

把 Alpha158 作为已有特征库，每次只补一个候选，再和十个随机种子的基线均值比较。这里的 lift 是得到改善的候选占比。比如 76% 表示约四分之三的候选使指标上升，不能理解为相关性增长了 76%。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 本地模型逐个添加候选。ΔARR 及其跨因子标准误以百分点计">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=10">表 4 · 本地模型逐个添加候选。ΔARR 及其跨因子标准误以百分点计 ↗</a></caption>
    <thead><tr><th scope="col">候选来源</th><th scope="col">ΔRank IC</th><th scope="col">Rank IC 改善率</th><th scope="col">ΔARR ± 标准误</th><th scope="col">ARR 改善率</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen3.8-27B</th><td>+0.0005</td><td>66%</td><td>+0.06 ± 0.13</td><td>43%</td></tr>
      <tr><th scope="row">Report</th><td>+0.0005</td><td>60%</td><td>−0.10 ± 0.16</td><td>42%</td></tr>
      <tr><th scope="row">Library</th><td>+0.0007</td><td>76%</td><td>+0.15 ± 0.13</td><td>51%</td></tr>
      <tr><th scope="row">Distill</th><td>+0.0006</td><td>71%</td><td>+0.14 ± 0.13</td><td>50%</td></tr>
    </tbody>
  </table>
</div>

十次基线 ARR 在 0.56% 到 3.90% 之间，均值约 2.09%，标准差 1.11 个百分点。按原表复算，均值的标准误约为 1.11 ÷ √10 = 0.351 个百分点。Library 和 Distill 的增量只差 0.01 个百分点。基线跨种子的波动与候选间的波动来自两种抽样，不能把两列标准误随意合成显著性检验。单次全库实验更没有给出跨种子的稳定排名。

## 实验三　推理时间增加，哪些题还在分母里

作者发现 Qwen-3.8-max 初次用了低推理档，随后用最高档重跑，并改成流式请求，把超时从 600 秒放宽到 1,800 秒。这是同一模型的两套运行配置。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 至 7 及第 4.4 节 · Hard 输出中位数约值，ARR 与 MDD 为 %">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.41077v1#page=11">表 5 至 7 及第 4.4 节 · Hard 输出中位数约值，ARR 与 MDD 为 % ↗</a></caption>
    <thead><tr><th scope="col">档位</th><th scope="col">输出词元</th><th scope="col">有效题</th><th scope="col">完整性</th><th scope="col">全库 ARR</th><th scope="col">MDD ↓</th><th scope="col">ΔRank IC</th></tr></thead>
    <tbody>
      <tr><th scope="row">low</th><td>2,500</td><td>44/50</td><td>90.1</td><td>1.60</td><td>10.8</td><td>+0.0005</td></tr>
      <tr><th scope="row">max</th><td>13,600</td><td>29/50</td><td>80.2</td><td>4.19</td><td>20.0</td><td>+0.0005</td></tr>
    </tbody>
  </table>
</div>

最高档有 10 条回答陷入重复，几乎没有最终答案。有效率从 88% 降到 58%，全库实验的输入随之改变。只读 1.60% 和 4.19% 会漏掉覆盖率下降、回撤加深和逐项增量相同三件事。两套配置都能提取公式的那批题，才适合做下一轮逐题比较。

<div id="open-question" class="reading-point"></div>

## 还差哪组对照

我按作者仓库 e0a525b 逐行核查了 250 条公开题目。50 条 Hard 的问题文本都不同，参考目标式按原始字符串去重后有 45 条。[题目复核与回测配置](/blogs/evaluation/factorllm-benchmark/)列出了重复组的行号和复算办法。这项统计描述参考目标的分布，不能据此推断某个模型生成了多少种公式。

<p class="test-idea"><strong>待验证的实验</strong>　让每个模型在相同题目、相同种子上和 Alpha158 成对运行。先报告全体题目的可用率，再报告共同可用子集的增量。按参考目标分组抽样，检查同一目标换一种提问方式后结论是否保持。</p>

本文核对了技术报告、模型卡、题库和配置，复算了表中差值。未重新训练模型、调用裁判或运行市场回测。

</div>
