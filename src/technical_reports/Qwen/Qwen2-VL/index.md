---
layout: page
title: "Qwen2-VL｜同一张图多给像素，何时反而读得更差？"
permalink: /technical-reports/qwen2-vl/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2409.12191v2](https://arxiv.org/pdf/2409.12191v2)

<div id="study" class="reading-point"></div>

把一张细长的财报截图裁成正方形，可能丢掉右侧单位。等比缩小可以保住单位的位置，刻度却可能糊成一团。Qwen2-VL 让图像占用的 token 数随分辨率改变，使不同长宽比的材料能在同一个模型中处理。

<div id="mechanism" class="reading-point"></div>

## 从图像到语言序列，要过两道位置编码

{% include paper-figure.html id="qwen2-vl-fig-2" %}

视觉编码器使用二维旋转位置编码。不同尺寸的图可以打包，编码完成后用 MLP 将相邻 2×2 个视觉位置合为一个。这一步减少送入语言模型的序列长度，前面视觉编码的计算已经发生。

假设某张图被切成 32×48 个补丁，视觉编码器先处理 1,536 个位置。相邻四个合并后，语言模型只读 16×24，共 384 个位置。把这张图的宽高同时放大一倍，末端又回到 1,536 个位置。即使合并比例不变，选择分辨率仍然决定了大部分开销。

{% include paper-figure.html id="qwen2-vl-fig-3" %}

语言侧的 M-RoPE 再把位置拆为时间、高度和宽度。文本的三个坐标同步增长，静态图像的时间坐标固定，视频沿时间推进。这样同一列两个相邻单元格的空间关系不必完全由展平后的序号差来表达。

<div id="comparison" class="reading-point"></div>

## 为什么固定 token 数是有用的对照

表 7 将同一款 7B 模型放在多种输入预算下。下列数值选取了三个设置。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · Qwen2-VL-7B 不同输入预算下的三项得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2409.12191v2#page=14">表 7 · Qwen2-VL-7B 不同输入预算下的三项得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">视觉 token</th><th scope="col">InfoVQA 验证集</th><th scope="col">OCRBench</th><th scope="col">MMMU</th></tr></thead>
    <tbody>
      <tr><th scope="row">固定 1,600</th><td>74.99</td><td>824</td><td>52.89</td></tr>
      <tr><th scope="row">固定 3,136</th><td>77.27</td><td>786</td><td>53.44</td></tr>
      <tr><th scope="row">动态，平均 1,924</th><td>75.89</td><td>866</td><td>53.44</td></tr>
    </tbody>
  </table>
</div>

动态策略比固定 3,136 平均少用 1,212 个位置，约省 38.6%。多学科问答 MMMU 持平，OCRBench 多 80 分，InfoVQA 信息图问答少 1.38 分。OCRBench 是多类文字任务的累计得分，不能把 80 当成准确率增加了 80 个百分点。若只优化文档小字，还要看这类图单独的得分和长度分布。

## 把位置收益与训练量分开

训练先集中更新视觉编码器，随后全参数学习图文、视频和纯文本，指令阶段冻结视觉编码器。报告第 2 节给出的累计预训练量为 1.4T，图像 token 计入输入量，监督只落在文本 token 上。

表 8 换一个变量，只替换位置编码。图表的行列关系和视频的时间顺序都可以用多轴坐标表达，是否同样受益要分开看。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · 单轴和多轴旋转位置编码，分差按原表复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2409.12191v2#page=15">表 8 · 单轴和多轴旋转位置编码，分差按原表复算 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">1D-RoPE</th><th scope="col">M-RoPE</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">ChartQA 图表问答</th><td>68.0</td><td>68.4</td><td>+0.4</td></tr>
      <tr><th scope="row">STAR 视频推理</th><td>55.5</td><td>57.9</td><td>+2.4</td></tr>
      <tr><th scope="row">InfoVQA 信息图问答</th><td>50.8</td><td>50.3</td><td>−0.5</td></tr>
      <tr><th scope="row">DocVQA 文档问答</th><td>82.5</td><td>82.8</td><td>+0.3</td></tr>
    </tbody>
  </table>
</div>

在这几项任务里，视频变化最大。InfoVQA 方向相反。若想检验行列定位，可以保持数字和问题不变，只把表格转置，再分开统计横向与纵向查找错误。

### 小字读对了，所有语种都会受益吗

表 3 把 72B 模型与 GPT-4o 放在同一内部 OCR 测试上。下面保留作者的得分刻度，用最高正差、负差以及几种中间情形检查总体印象。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 内部多语种 OCR，节选 5 种语言，分差为 Qwen2-VL 减 GPT-4o ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2409.12191v2#page=9">表 3 · 内部多语种 OCR，节选 5 种语言，分差为 Qwen2-VL 减 GPT-4o ↑ ↗</a></caption>
    <thead><tr><th scope="col">语言</th><th scope="col">GPT-4o</th><th scope="col">Qwen2-VL-72B</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">意大利语</th><td>74.1</td><td>89.8</td><td>+15.7</td></tr>
      <tr><th scope="row">韩语</th><td>87.8</td><td>94.5</td><td>+6.7</td></tr>
      <tr><th scope="row">日语</th><td>88.3</td><td>93.4</td><td>+5.1</td></tr>
      <tr><th scope="row">俄语</th><td>96.8</td><td>97.2</td><td>+0.4</td></tr>
      <tr><th scope="row">阿拉伯语</th><td>75.9</td><td>70.7</td><td>−5.2</td></tr>
    </tbody>
  </table>
</div>

原表八种语言有七种提高，阿拉伯语低了 5.2 分。这里是两套完整系统的比较，语料覆盖、文字方向与切图策略都可能影响结果。报告没有按字号和原图尺寸分层，无法用这张表把语种差距归因于动态分辨率。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　用相同总补丁数对比按面积和按最小字号分配预算。若密集小字页受益，面积可能只是可读性的间接信号。</p>

## 相关论文笔记

[NaViT]({{ '/blogs/vision-language/navit/' | relative_url }}) · [RoFormer]({{ '/blogs/base-model/roformer/' | relative_url }})

同系列阅读 · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }})

</div>
