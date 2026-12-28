---
layout: post
title: "技术报告 Vision-Language|Ideogram 4.0 Technical Details: Open model at the forefront of design"
description: "检查 y 在前的位置框、字段顺序与 13 层隐藏状态的拼接，区分输入错误与生成偏差。"
archive_title: "Ideogram 条件编码｜右上角的字为什么跑到左下角？"
topic: Vision-Language
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /blogs/vision-language/ideogram-conditioning/
---

Ideogram AI · [arXiv v1](https://arxiv.org/abs/2612.32393v1) · [报告原文](https://arxiv.org/pdf/2612.32393v1)

## Summary

希望标题出现在画面的右上角。位置框写成 `[600,100,900,300]`，四个整数都在范围内，最小值也都小于最大值。交给 Ideogram 4.0，这个框却在左下方。原因藏在第一个数里，模型先读纵坐标。

## 领域问题

图文生成里有两种很像的失败。第一种是输入已经指错地方，第二种是模型没遵守正确的位置。只检查成图，很难判断该改提示生成器还是改模型。还要防止另一种更隐蔽的错误，移植文本编码器时把多个层的特征接错了顺序，形状检查却照样通过。

<div id="study" class="reading-point"></div>

## 研究动机

报告第 4 节使用同一套结构化描述训练和推理。文字项将 `text` 与 `desc` 分开，前者写字面内容，后者写外观。画面级调色板最多 16 色，元素级最多 5 色。这样可以逐项核对约束。在自然语言里，“蓝色的字放在白色卡片上”只要丢一个修饰关系，模型就可能把整张卡片染蓝。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="ideogram-4-fig-2" caption="从左到右追踪坐标如何作为结构化文本进入冻结编码器，再经投影送往图像生成主干。框的合法性与最终像素的位置要分开检验。" %}

[官方校验器](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/caption_verifier.py#L278-L294)按 `[ymin, xmin, ymax, xmax]` 解析，左上为原点，两轴都归一化到 0 至 1000。以 1600 × 400 横幅为例，下面按连续画布边界换算。

| 输入 | 水平范围 | 垂直范围 |
| --- | ---: | ---: |
| 先填 600、100，再填 900、300 | 160–480 | 240–360 |
| 先填 100、600，再填 300、900 | 960–1440 | 40–120 |
{: style="overflow-wrap: normal; font-size: clamp(.875rem, 3.6vw, 1rem); line-height: 1.6" }

两行都符合数值检查。给定“右上角”的意图，只有第二行符合要求。更稳妥的做法是在调用生成器之前，先把框叠到一张空白画布上。校验器还检查元素的键顺序。带框且无调色板的文字项按 `type, bbox, text, desc` 排列，按字母重排 JSON 可能触发校验问题。

再看[取层索引](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/constants.py#L10-L11)和[编码实现](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/pipeline_ideogram4.py#L437-L480)。语言模型从编号 0、3、6 一直到 33 的层，再加第 35 层，取出 13 个块的输出。序列长度保持不变。设每层张量形状为 B × L × H，先堆成 13 × B × L × H，再移轴变成 B × L × H × 13，最后两维合并。每个特征坐标的 13 层值彼此相邻。

<div id="comparison" class="reading-point"></div>

## 实验分析

我用 NumPy 将两个虚拟层、三个词元、每个词元两维的张量按 0 至 11 顺序填入。第一个词元在两层上分别是 `[0,1]` 和 `[6,7]`。按官方顺序移轴并展平，得到 `[0,6,1,7]`。直接沿末维把两层接起来，得到 `[0,1,6,7]`。两个结果的形状完全一样。

这会影响后续投影，因为同一列权重现在乘到了不同输入。移植实现时应在投影前逐元素对齐。若确实要改变排列，投影权重的对应列也要同步置换。

### 框的位置没错，为什么生成结果仍会越界？

[报告的布局评测](/technical-reports/ideogram-4/)和读字评测可以分别观察空间位置与字形。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Ideogram 表 2，两种可观察结果，均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.32393v1#page=6">Ideogram 表 2，两种可观察结果，均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">目标</th><th scope="col">评测</th><th scope="col">系统得分</th></tr></thead>
    <tbody>
      <tr><th scope="row">位置</th><td>7Bench，启用提示扩写</td><td>0.69</td></tr>
      <tr><th scope="row">文字</th><td>X-Omni 英文 OCR</td><td>0.97</td></tr>
    </tbody>
  </table>
</div>

7Bench 对照目标框和生成框，X-Omni 则检查英文能否读对。高 OCR 成绩与框偏移完全可能并存。两列来自不同任务，不能相乘估算同一个元素文字、位置都正确的概率，也没有测到哪一层贡献最大。

上面的数值测试验证了排列差异。若要比较末层、13 层和可学习加权三种编码方式，还得固定标注与训练预算，分别训练匹配各自输入的投影层。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　用不对称画布和四角互不相同的词做单元测试，先核对还原框，再逐元素同时打分文本和框重叠度，找出同词异位的样本。</p>
