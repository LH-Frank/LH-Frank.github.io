---
layout: page
title: "Qwen2.5-VL｜窗口注意力如何兼顾小字、布局和视频时间？"
permalink: /technical-reports/qwen2-5-vl/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2502.13923v1](https://arxiv.org/pdf/2502.13923v1)

<div id="study" class="reading-point"></div>

高分辨率页面的难点有两个尺度。识别负号需要保留局部细节，把该数字对应到页面另一端的图例需要跨区域通信。若每层都让全部补丁两两交互，页面宽高各翻倍会带来约四倍补丁和十六倍注意力分数。

<div id="mechanism" class="reading-point"></div>

## 大多数层看局部，四层交换全局信息

{% include paper-figure.html id="qwen2-5-vl-fig-1" %}

视觉编码器以 14×14 像素为基本补丁，多数层使用最大 112×112 像素窗口，即 8×8 个补丁。边界不足一个窗口时不强填充。固定窗口下，每个查询最多与窗口内 64 个位置交互。仍有四层使用全注意力，让远距离图例与柱体直接交换信息。局部层的计算随补丁数近似线性增长，整座编码器仍有全局层的二次项。

定位训练使用实际图像坐标。把截图缩放后，正确框的数值也要相应更新。评测系统如果在缩放图上预测、在原图上算重叠率，中间必须保存坐标变换，尤其要检查补边和裁剪。

## 时间间隔为什么不能只用帧数

同一段十秒视频，一帧每秒时第六帧和两帧每秒时第六帧代表不同时间。动态帧率训练让模型接触不同采样密度，时间维位置则与实际经过的时间对齐。这样才能让「过了几秒」具有跨采样率的一致含义。长视频里时间坐标可能变得稀疏，后续 Qwen3-VL 改用显式时间文本来处理这个问题。

<div id="comparison" class="reading-point"></div>

## 训练与评测要看任务边界

预训练从视觉对齐过渡到全参数混合学习，再提高序列长度和视频、智能体数据比例。后训练的 SFT 和 DPO 都冻结视觉编码器。SFT 包含视频，DPO 集中在图文和纯文本。视频任务成绩不能直接解释成视频偏好样本带来的收益。

表 5 比较同系列三个规模。DocVQA 要从文档定位答案，ChartQA 要在图例、数轴和图形间建立对应，InfoVQA 常将文字和图形线索散布在页面不同位置。把三个数字看成同一种正确率，会掩盖读数和拼写的区别。[DocVQA 与 InfoVQA 的 ANLS](https://arxiv.org/pdf/2104.12756#page=10) 会给接近正确答案的字符串部分分数，归一化编辑距离达到 0.5 时归零。[ChartQA 的原始协议](https://aclanthology.org/2022.findings-acl.177.pdf#page=7) 允许数值误差在 5% 以内，非数值答案要求精确匹配。按这个口径，把 100 看成 104 可以过关，把 10 看成 14 就不行。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 测试集，末列按 72B 减 3B 计算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.13923v1#page=13">表 5 · 测试集，末列按 72B 减 3B 计算 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">3B</th><th scope="col">7B</th><th scope="col">72B</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">DocVQA</th><td>93.9</td><td>95.7</td><td>96.4</td><td>+2.5</td></tr>
      <tr><th scope="row">ChartQA 平均</th><td>84.0</td><td>87.3</td><td>89.5</td><td>+5.5</td></tr>
      <tr><th scope="row">InfoVQA</th><td>77.1</td><td>82.6</td><td>87.3</td><td>+10.2</td></tr>
    </tbody>
  </table>
</div>

InfoVQA 增加 10.2 分。DocVQA 起点已达 93.9，剩余提升空间更小。三款模型都用了窗口注意力，跨规模差值能帮助选型，无法量出四层全局交互的贡献。

### 找到文字、框到目标、数清对象是同一个瓶颈吗

RefCOCO 让模型根据指代表达输出一个框，按定位是否命中统计准确率。ODinW 汇总跨场景检测的平均精度，还受误报、漏报和置信排序影响。CountBench 检查给出的数量是否正确。InternVL2.5-78B 提供规模相近的通用模型参照。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6、7 · 同列模型横向比较，各行分别计分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.13923v1#page=14">表 6、7 · 同列模型横向比较，各行分别计分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">InternVL2.5-78B</th><th scope="col">Qwen2.5-VL-72B</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">RefCOCO 验证</th><td>93.7</td><td>92.7</td><td>−1.0</td></tr>
      <tr><th scope="row">RefCOCO test B</th><td>92.5</td><td>89.7</td><td>−2.8</td></tr>
      <tr><th scope="row">ODinW-13 mAP</th><td>31.7</td><td>43.1</td><td>+11.4</td></tr>
      <tr><th scope="row">CountBench</th><td>72.1</td><td>93.6</td><td>+21.5</td></tr>
    </tbody>
  </table>
</div>

单目标指代上较低的模型，在检测和计数上反而领先。报告在计数时用了先定位再计数的提示，任务和提示都与指代实验不同。检验定位步骤的作用，可以只改这个提示，再统计漏计和重复计数。

### 什么时候发生，比发生了什么更难吗

Video-MME 比答对多少题，Charades-STA 则比较预测片段和标注片段的时间交集与并集之比，最后对样本取平均。预测区间若为第 4 至 10 秒，标注为第 2 至 8 秒，交集 4 秒、并集 8 秒，这一题只能得 0.5 的 IoU。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · 视频问答准确率与时间定位 mIoU，按原表计分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.13923v1#page=14">表 8 · 视频问答准确率与时间定位 mIoU，按原表计分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">无字幕</th><th scope="col">有字幕</th><th scope="col">Charades-STA</th></tr></thead>
    <tbody>
      <tr><th scope="row">GPT-4o</th><td>71.9</td><td>77.2</td><td>35.7</td></tr>
      <tr><th scope="row">Qwen2.5-VL-3B</th><td>61.5</td><td>67.6</td><td>38.8</td></tr>
      <tr><th scope="row">Qwen2.5-VL-7B</th><td>65.1</td><td>71.6</td><td>43.6</td></tr>
      <tr><th scope="row">Qwen2.5-VL-72B</th><td>73.3</td><td>79.1</td><td>50.9</td></tr>
    </tbody>
  </table>
</div>

7B 在无字幕问答上落后 GPT-4o 6.8 分，时间定位却高 7.9 分。报告给出 768 帧和 24,576 个视频词元的上限。在更长输入中，先要检查目标事件是否被采到，然后才能检验时间编码。固定采样帧，只替换它们携带的时间坐标，可以把这两个来源分开。

<div id="open-question" class="reading-point"></div>

## 窗口边界留下什么错误

要定位窗口边界的影响，可以将同一行文字平移，让数字与负号分别落在同窗和跨窗位置，匹配字体、输出格式及总补丁数，并按距边界的像素数报告错误率。

固定字号与总面积，逐步拉远图例和数据点，分别记录读数错与配对错。在同一检查点上改变全局交互位置，看哪类错误先变。

## 相关论文笔记

[NaViT]({{ '/blogs/vision-language/navit/' | relative_url }}) · [RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }})

同系列阅读 · [Qwen2-VL]({{ '/technical-reports/qwen2-vl/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }})

</div>
