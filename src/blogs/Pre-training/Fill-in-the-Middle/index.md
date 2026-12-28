---
layout: post
title: "Fill-in-the-Middle｜为什么会补一整行，却不会补半个变量名？"
description: "从片段重排到字符级切分，分析代码中间补全的训练分布。"
topic: Pre-training
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/pre-training/fill-in-the-middle/
---

<div id="study" class="reading-point"></div>

## 光标右边也是条件

写到函数中间时，程序往往已经有返回语句。模型如果只看到左侧，可能选一个与右侧不一致的变量名。FIM 把原代码拆为前缀、中段和后缀，再把中段挪到最后，用特殊标记区分各部分。这样，因果语言模型仍按从左到右预测，却能在生成缺失部分时同时看到两侧约束。

<div id="mechanism" class="reading-point"></div>

## 先排列两侧上下文，再生成中间缺口

{% include paper-figure.html id="fill-in-the-middle-fig-10" %}

训练可以先放前缀也可以先放后缀。光标不断移动时，后缀相对稳定，先放后缀有机会复用缓存。真正的补全效果还取决于训练时如何模拟光标位置。

训练时先抽出缺口，用特殊标记把可见的两侧和待生成的内容分开。推理时只给两侧，让模型继续生成中段。排列顺序决定缓存能否重用，切分单位则决定模型能否遇到只输入半个变量名的场景。

右图中，中段所在行可以读到完整后缀，后缀所在行却看不到中段。模型获得了右侧上下文，也放弃了用缺口内容预测这段后缀的条件关系。评测需要分开看正常续写和中段补全。

缓存复用还取决于编辑方向。假设右半段文件固定，用户在左半段再打两个字。若模型先读后缀再读前缀，开头那段后缀缓存可以继续用。若模型先读前缀，修改处之后的后缀虽然字面没变，所依赖的历史已经不同。相同的填空通过率不保证相同的交互延迟。

<div id="comparison" class="reading-point"></div>

## 表 2 为什么专门测随机跨度

{% include paper-figure.html id="fill-in-the-middle-fig-2" %}

论文图 2 把中段补全的损失单独画出。若要知道哪种切分更像用户操作，还需要看实际生成能否通过测试。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 中等规模模型，按原表通过比例换算为 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2207.14255v1#page=12">表 2 · 中等规模模型，按原表通过比例换算为 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">训练切分</th><th scope="col">单行</th><th scope="col">多行</th><th scope="col">随机跨度</th></tr></thead>
    <tbody>
      <tr><th scope="row">按行</th><td>58.6</td><td>26.9</td><td>1.5</td></tr>
      <tr><th scope="row">按词元</th><td>54.8</td><td>24.2</td><td>10.2</td></tr>
      <tr><th scope="row">按字符</th><td>55.7</td><td>25.0</td><td>32.1</td></tr>
    </tbody>
  </table>
</div>

整行切分擅长完整语句，但用户可能已输入变量名的一半。先在字符上切，再分别分词，能产生完整代码分词时不会出现的边界。原论文还用无 FIM 与混入 FIM 的模型比较常规续写损失，检查新增能力是否挤占原任务。

在 1,640 个随机跨度题上，字符切分比按行训练高 30.6 个百分点，按舍入分数折算约多通过 502 题。单行却回退 2.9 个百分点。几组样本的构造方式和数量不同，部署前应按真实编辑频率加权。

### 训练顺序与线上输入顺序不一致会怎样

表 1 固定 FIM 样本比例为 90%，比较只用一种顺序和两种各半的训练。PSM 先前缀、再后缀、最后中段，SPM 对调两个已知片段。测试温度 0.2，每项任务采样 100 次，下表将原文通过比例换算成百分数。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 大模型，按测试排列和缺口类型分别计分，单位 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2207.14255v1#page=11">表 1 · 大模型，按测试排列和缺口类型分别计分，单位 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">训练排列</th><th scope="col">单行 PSM</th><th scope="col">单行 SPM</th><th scope="col">随机跨度 PSM</th><th scope="col">随机跨度 SPM</th></tr></thead>
    <tbody>
      <tr><th scope="row">只用 PSM</th><td>58.3</td><td>62.5</td><td>36.2</td><td>27.4</td></tr>
      <tr><th scope="row">只用 SPM</th><td>2.3</td><td>58.6</td><td>0.7</td><td>38.6</td></tr>
      <tr><th scope="row">两种各半</th><td>61.6</td><td>62.2</td><td>39.7</td><td>42.0</td></tr>
    </tbody>
  </table>
</div>

只学 SPM 的模型改用 PSM 测单行，跌了 56.3 个百分点。反方向切换却没有同样的代价。混合训练在随机跨度的两列都领先，单行 SPM 则比只学 PSM 低 0.3。编辑器选择输入排列时需要同时核对缺口类型和训练分布。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按缺口是否穿过分词边界分组，固定缺口字符数。优势是否集中在断词处？</p>

## 放到仓库编辑中

Qwen3-Coder-Next 除了对话式 FIM，还训练查找替换形式的编辑。前者给定明确缺口，后者要表达原片段和替换内容。若测试只看最终单元测试通过率，无法区分选错修改位置与写错代码。建议分别测补丁能否应用、是否命中目标区域、行为测试是否通过。

---

论文原文 · [arXiv 2207.14255v1](https://arxiv.org/pdf/2207.14255v1)

相关报告 · [Qwen3-Coder-Next]({{ '/technical-reports/qwen3-coder-next/' | relative_url }})
