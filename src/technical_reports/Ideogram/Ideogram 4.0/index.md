---
layout: page
title: "技术报告 Ideogram|Ideogram 4.0 Technical Details: Open model at the forefront of design"
description: "核对结构化标注、双分支采样和四项评测，追查横幅尺寸在论文与参考实现间的差异。"
model: Ideogram
lang: zh-CN
date: 2026-12-23 00:00:00 +0800
permalink: /technical-reports/ideogram-4/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

Ideogram AI · [arXiv v1](https://arxiv.org/abs/2612.32393v1) · [报告原文](https://arxiv.org/pdf/2612.32393v1)

<div id="study" class="reading-point"></div>

设计师想在横幅右上角放一行字。生成结果把字写对了，却把它摆在正中间。换个随机种子，标题到了指定位置，又少了一个字。Ideogram 4.0 的报告把文字与布局分开测，**0.97 的英文 OCR 准确率和 0.69 的布局 mIoU，无法相乘得到一次交稿成功率**。

这份报告于 2026 年 12 月 16 日提交，出现在 22 日的 arXiv 公告。下文同时核对了[官方实现](https://github.com/ideogram-oss/ideogram4)的 990fe1c 版本。它使用了 Qwen3-VL 编码器，发布方是 Ideogram AI。

<div id="mechanism" class="reading-point"></div>

## 一张横幅如何进入模型

{% include paper-figure.html id="ideogram-4-fig-2" %}

一条普通提示经过 Magic Prompt 扩写后，会变成包含总体描述、视觉风格和逐项元素的 JSON。对象可以有位置框，文字元素还把要印出来的字符串和字体风格分开。训练集也使用结构化描述，让“画什么、写什么、放哪儿”能够分别指定。第 4 节给出样例，未披露同数据量下改用自由文本训练的对照。

冻结的 [Qwen3-VL](/technical-reports/qwen3-vl/) 只读文本，取 13 层中间特征，在每个词元内部拼接。图像由冻结的自编码器压到八分之一边长，再把相邻 2 × 2 个潜位置合并，每个位置 32 通道，得到 128 维图像块。进入主干后，文本与图像共享同一条序列，34 层 Transformer 利用多模态旋转位置编码组织位置，时间步通过 AdaLN 调节残差分支。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 发布模型规格，结合正文说明各项约束">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.32393v1#page=3">表 1 · 发布模型规格，结合正文说明各项约束 ↗</a></caption>
    <thead><tr><th scope="col">部件</th><th scope="col">配置</th><th scope="col">直接影响</th></tr></thead>
    <tbody>
      <tr><th scope="row">主干</th><td>9.3B，34 层</td><td>每步去噪都要经过主干</td></tr>
      <tr><th scope="row">注意力</th><td>宽度 4,608，18 头</td><td>每头 256 维</td></tr>
      <tr><th scope="row">前馈</th><td>SwiGLU，中间宽度 12,288</td><td>对每个序列位置做通道变换</td></tr>
      <tr><th scope="row">潜图块</th><td>32 通道 × 2 × 2</td><td>每个图像位置 128 个值</td></tr>
      <tr><th scope="row">文字</th><td>上限 2,048 词元</td><td>限制扩写后可保留的描述长度</td></tr>
    </tbody>
  </table>
</div>

表 1 的 9.3B 是接受训练的 DiT 主干参数规模。估算部署内存还要考虑文本编码器、自编码器、两条采样分支及运行时张量。具体的数据排列见[从边界框到 13 层文本特征](/blogs/vision-language/ideogram-conditioning/)。

## 为什么采样末尾换一个引导强度

训练用流匹配学习潜变量随时间的速度。推理时，Euler 采样器每一步都参考带文字的速度和去掉文字的速度。两者差距越大，提高引导权重的影响越明显。48 步预设先用 45 步权重 7，再用 3 步权重 3。后段保留文字条件，同时减小沿两支差异方向的外推。

第 3 节把末段设计与细节表现联系起来，但表 2 没有列出恒定权重对照。要区分“步数更多”和“末段权重更低”的收益，应该在相同步数下更换调度，保存相同初始噪声。[非对称引导的算例](/blogs/base-model/asymmetric-cfg/)还解释了少算多少注意力位置对。

<div id="comparison" class="reading-point"></div>

## 四个数字分别能证明什么

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 四项生成任务的得分与测量条件">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.32393v1#page=6">表 2 · 四项生成任务的得分与测量条件 ↗</a></caption>
    <thead><tr><th scope="col">报告表 2</th><th scope="col">得分</th><th scope="col">先核对的条件</th></tr></thead>
    <tbody>
      <tr><th scope="row">7Bench</th><td>0.69</td><td>布局框平均交并比，启用 Magic Prompt</td></tr>
      <tr><th scope="row">X-Omni</th><td>0.97</td><td>图中文字的英文 OCR 准确率</td></tr>
      <tr><th scope="row">SpatialGenEval</th><td>0.76</td><td>合并空间关系和基础对象两组问题</td></tr>
      <tr><th scope="row">PRISM-Bench</th><td>0.89</td><td>长提示的对齐分项</td></tr>
    </tbody>
  </table>
</div>

{% include paper-figure.html id="ideogram-4-fig-3" %}

图 3 把空间关系和对象保真度拆成两根轴。表 2 的 0.76 合并了两组题，不能填回任一单轴。作者还把 SpatialGenEval 的裁判从 Qwen2.5-VL-72B 换为 Gemini 2.5 Flash，适合看本次同裁判下的相对结果，和公开榜的绝对分数要分开。

### 排版控制好，设计师就更喜欢吗？

图 5 将同一需求下的候选图交给设计师成对盲评。两条流程在这里比的是相对偏好，票数也不能换算成独立设计师人数。

{% include paper-figure.html id="ideogram-4-fig-5" %}

7Bench 的框重叠度 0.69 测位置，图 5 的 Elo 则汇总九条流程的 4,366 票。榜首高出 79 分，无法据此说它的布局准确率高 79%。盲评对象是完整流程，提示扩写和候选选择都可能影响偏好。

若交付要求是“指定文字全部正确且落入对应框”，就需要在同一批样本上统计联合通过率，尤其要另测中文和混排。

## 表 3 有一个尺寸需要先改

报告把社交横幅列为 1584 × 396。[命令行入口](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/run_inference.py#L181-L190)把宽高直接传给管线。[输入构造代码](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/pipeline_ideogram4.py#L344-L361)要求两边都能被 2 × 8 整除。1584 可以整除，396 除以 16 余 12。沿这个版本的默认路径，原尺寸过不了这道检查。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 报告示例尺寸，末两列按上述代码复算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.32393v1#page=8">表 3 · 报告示例尺寸，末两列按上述代码复算 ↗</a></caption>
    <thead><tr><th scope="col">用途</th><th scope="col">宽 × 高</th><th scope="col">宽高各除以 16 的余数</th><th scope="col">图像序列位置数</th></tr></thead>
    <tbody>
      <tr><th scope="row">方图</th><td>1,024 × 1,024</td><td>0 / 0</td><td>4,096</td></tr>
      <tr><th scope="row">宽屏</th><td>1,920 × 1,088</td><td>0 / 0</td><td>8,160</td></tr>
      <tr><th scope="row">超宽屏</th><td>2,048 × 768</td><td>0 / 0</td><td>6,144</td></tr>
      <tr><th scope="row">手机壁纸</th><td>1,024 × 1,792</td><td>0 / 0</td><td>7,168</td></tr>
      <tr><th scope="row">社交横幅</th><td>1,584 × 396</td><td>0 / 12</td><td>无法整齐分块</td></tr>
    </tbody>
  </table>
</div>

宽屏版包含 120 × 68 个位置，与方图相比，图像位置几乎翻倍。对主干的全注意力层，只考虑图像之间的两两打分，工作量会接近四倍。文字长度、缓存和核实现还会影响实际耗时。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　对同一提示固定扩写文本与候选数，把框达标但设计师拒绝的作品单列，检查拒绝理由集中在文字可读性、遮挡还是视觉层级。</p>

如果必须交付 4∶1 横幅，可以先用 1600 × 400 生成，再等比缩到目标大小，最后在成品上重新检查小字。这里复核了源码和整数运算，未下载模型权重或实际生成横幅。

</div>
