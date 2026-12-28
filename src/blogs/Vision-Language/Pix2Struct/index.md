---
layout: post
title: "技术报告 Vision-Language|Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding"
archive_title: "Pix2Struct｜把问题画在图上，模型先要学会什么？"
description: "ICML 2023 论文。固定十万步比较读字、遮挡与网页结构恢复，追踪 ChartQA 上问题标题占掉的图块预算。"
topic: Vision-Language
lang: zh-CN
date: 2026-12-20 00:00:00 +0800
permalink: /blogs/vision-language/pix2struct/
---

Kenton Lee、Mandar Joshi、Iulia Turc 等 · [ICML 2023，PMLR 202，第 18893–18912 页](https://proceedings.mlr.press/v202/lee23g.html) · [会议论文](https://proceedings.mlr.press/v202/lee23g/lee23g.pdf) · [Google Research 开源项目](https://github.com/google-research/pix2struct)

## Summary

问一张折线图「蓝线在哪一年超过红线」，Pix2Struct 先把问题画到图片上方。模型收到的是一张带标题的新图，输出可以只有一个年份。一个容易忽略的代价是，问题变长时，坐标轴上的小字也可能跟着变小。

论文的训练对照解释了单纯读字的局限。把十万步都用来学读字，DocVQA 验证集只有 12.2 分。把后七万步改为恢复网页截图的结构，分数变成 67.8。两组总步数相同，但模型要从图里找回的信息完全不同。

## 领域问题

一张网页上有两张商品卡片，各有名称、缩略图和价格。把所有文字都读出来，仍可能把第一件商品的名称配给第二个价格。图表也有类似问题。横轴年份、图例和两条曲线必须按关系组合，单独抄出「2021」并不能回答哪条线先超过另一条。

<div id="study" class="reading-point"></div>

## 研究动机

网页同时提供了渲染后的像素和描述嵌套关系的源文件。作者从 C4 的网址收集约 8,000 万对截图与 HTML。网页里和视觉任务无关的源码很多，直接生成整份 HTML 会让解码器花大量篇幅预测样式、链接和不可见元素。论文第 2.3 节改为预测屏幕上能找到依据的简化结构。

<div id="mechanism" class="reading-point"></div>

## 方法分析

### 从两张商品卡片生成训练题

{% include paper-figure.html id="pix2struct-fig-3" %}

先去掉既不可见、又没有可见后代的节点，压缩无内容的单子节点链，保留文字、图片文件名和替代文本。再挑能放进输出长度限制的最大子树，把覆盖区域框在截图上。若只框中右侧卡片，模型就要给出右侧名称、图片说明和价格的嵌套关系。

接下来随机遮住目标子树中约一半的文字，但仍要求生成整棵简化子树。未遮挡的文字需要照读，被遮挡的位置要借助上下文，图片还可能提供名称的线索。这个商品例子是对图 3 的演绎。训练中没有要求模型为每个问题先输出一份表格。

### 当问题本身也占像素

{% include paper-figure.html id="pix2struct-fig-2" %}

第 2.2 节让输入尽量保持长宽比，在给定的图块数上限内缩放，给每块加上二维绝对位置。微调问答时，问题作为标题画到图顶端，和原图共享同一份预算。

用一个理想化的例子估算。1024 × 1024 的方图恰好是 4,096 个 16 × 16 图块。若加上 128 像素高的标题而总预算不变，原图区约占面积的 8/9，折合约 3,641 个图块。等比缩放后，原来 12 像素高的字只剩约 11.3 像素。这里按连续面积估算，实际还要取整到图块网格。这个例子说明如何构造对照，论文没有报告长问题一定使准确率下降。

### 先会读，再恢复结构

正式模型先用随机字体和颜色渲染 BooksCorpus 文本，做三万步转写预热。之后 Base 继续做 27 万步截图解析，Large 做 17 万步。两者在截图阶段的最大输入都是 2,048 个图块。到了 ChartQA 微调，附录表 5 给出的上限分别为 4,096 和 3,072，Large 受到显存限制。比较模型大小时，输入预算也变了。

<div id="comparison" class="reading-point"></div>

## 实验分析

第 5 节另训了一组 Base，把总步数固定在十万。表 2 报告的是验证集，DocVQA 用归一化编辑相似度 ANLS，后两列用图像描述指标 CIDEr。分数都越大越好，只在同一列内比较。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · Base 固定十万步时的三项验证集结果">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.mlr.press/v202/lee23g/lee23g.pdf#page=7">表 2 · Base 固定十万步时的三项验证集结果 ↗</a></caption>
    <thead><tr><th scope="col">十万步怎样分配</th><th scope="col">DocVQA</th><th scope="col">控件描述</th><th scope="col">TextCaps</th></tr></thead>
    <tbody>
      <tr><th scope="row">三万步读字，七万步遮挡解析</th><td>67.8</td><td>137.5</td><td>84.2</td></tr>
      <tr><th scope="row">十万步直接做截图解析</th><td>56.2</td><td>128.0</td><td>71.7</td></tr>
      <tr><th scope="row">保留预热，解析时不遮字</th><td>55.7</td><td>129.4</td><td>77.4</td></tr>
      <tr><th scope="row">十万步只读字</th><td>12.2</td><td>35.1</td><td>24.2</td></tr>
    </tbody>
  </table>
</div>

去掉预热，DocVQA 少 11.6 分。保留预热只去掉遮挡，少 12.1 分。把整个截图阶段换成线性文本转写，少 55.6 分。最后一组同时换掉了图像来源、版面分布和预测目标，不能把 55.6 分全部归给 HTML 嵌套关系。若要单独测结构，应当保留同一批网页和遮挡位置，只把输出换成按顺序排列的纯文字。

### 读取图表与抄录文档需要相同的预训练吗？

回到表 1 的完整系统，用 Donut 同时参照两类任务。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1，ChartQA 宽松准确率与 DocVQA 的 ANLS，均按论文百分制 ↑">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.mlr.press/v202/lee23g/lee23g.pdf#page=6">表 1，ChartQA 宽松准确率与 DocVQA 的 ANLS，均按论文百分制 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">ChartQA</th><th scope="col">DocVQA</th></tr></thead>
    <tbody>
      <tr><th scope="row">Donut</th><td>41.8</td><td>67.5</td></tr>
      <tr><th scope="row">Pix2Struct Large</th><td>58.6</td><td>76.6</td></tr>
    </tbody>
  </table>
</div>

ChartQA 对数值允许一定相对误差，DocVQA 用归一化编辑相似度给部分匹配计分。Large 相对 Donut 分别提高 16.8 和 9.1 分。两个量尺不同，大分差还包含预训练语料与规模变化。要判断遮挡的作用，正文的同步数消融更合适。

Pix2Struct Base 在 ChartQA 上为 56.0。DocVQA 上，使用外部处理流程的 UDOP 仍以 84.7 超过 Large。上面的消融表没有 ChartQA 一列，不能用 DocVQA 的 12.1 分解释 ChartQA 的差距。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保持图块总量不变，把同义问题渲染成一行和三行，记录图内最小字高和数值误差，分辨题目难度与标题占用空间的影响。</p>

我会用两组等义问题测试图表系统。一组把短问题和长问题分别画到图上，另一组固定图表在最终输入中的大小，为标题单独预留同样高度。先测刻度能否读对，再测曲线交点。只有前一组随问题变长而明显退化时，才有理由优先检查缩放。还可以与[先还原表格再问答的流程](/technical-reports/deepseek-ocr/)对照，定位关系在哪一步丢失。本文做了面积和分数复算，未重训模型。
