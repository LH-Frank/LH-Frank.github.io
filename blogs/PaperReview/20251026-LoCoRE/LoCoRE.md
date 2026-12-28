---
layout: post
date: 2025-10-26 00:00:00 +0800
lang: zh-CN
topic: Paper Review
module: Image Retrieval
description: 通过长上下文序列建模，让候选图像之间的关系参与图像检索重排序。
permalink: /blogs/PaperReview/20251026-LoCoRE/LoCoRE/index.html
title: "LoCoRE: Image Re-ranking with Long-Context Sequence Modeling"
---

在地标检索中，一张查询照片可能只拍到塔顶。候选甲有相似的窗户，乙拍到了同一座塔的背面，丙则是另一座外观相似的建筑。逐对打分时，模型在比较查询和乙的那一刻看不到甲。LoCoRE 让一组候选同时参与判断，同时带来了一个新的风险。模型会不会直接照抄初排的名次？

<div id="study" class="reading-point"></div>

## 初排提供线索，也可能泄露答案

{% include paper-figure.html id="locore-fig-1" %}

全局描述符擅长在大图库里快速找出一小批候选。压成一个向量后，局部遮挡、视角漂移和重复纹理可能让相关对象排到后面。逐对重排能够重新核对局部特征，代价是每张候选都要与查询独立比较。

列表式重排把多张候选放在一起。一个难辨认的视角有机会借助其他照片中的细节，同时也会接触到原本由全局检索器决定的顺序。若正例常出现在最前面，模型仅凭位置就能得到较低训练损失。表 4 专门检查这条捷径。

<div id="mechanism" class="reading-point"></div>

## 从一组局部描述符到一组分数

{% include paper-figure.html id="locore-fig-2" %}

### 序列构造与身份标记

查询和每张候选各保留 L 个局部描述符，每张图后再跟一个可学习的 [SEP] 向量。K 张候选连同一张查询共有 **(L + 1) × (K + 1)** 个位置。论文常用 L = 50、K = 100，合计 5,151 个位置。每个描述符同时得到序列位置和所属图片的编码，让模型知道哪些局部证据来自同一张图。

### Longformer 如何连接远处的候选

{% include paper-figure.html id="locore-fig-3" %}

普通描述符在滑动窗口内相互读取。查询描述符和分隔符使用全局连接，远处的候选因此有机会通过查询或图片摘要交换信息。若全部连接，每个头仅位置对就有 5,151² = 26,532,801 个。局部窗口缩小了普通描述符的读取范围，全局连接仍有独立开销。

### 训练打乱位置，推理聚合分数

训练时先从图库检索出前 K 个候选，每一步随机打乱候选次序，保留单张图内部的描述符归属。二分类头为候选的每个位置判断该图是否与查询匹配，同一张图的 L + 1 个位置共享监督标签。模型需要在局部证据参差不齐时估计整张图的相关性。

推理时可以取一张图全部位置的平均分，也可以只用第一个位置或 [SEP] 的分数。这里改变的是从同一段序列里怎样取分。训练时取消打乱会改变模型学到的策略，两项实验需要分开。

### 候选池超过单次容量时怎么办

{% include paper-figure.html id="locore-fig-4" %}

图 4 用 N = 8、窗口 K = 4、步长 S = 2 演示。先排第 5 至 8 名，再排第 3 至 6 名，最后排第 1 至 4 名。后部候选如果在窗口内升到重叠区，就有机会继续前移。若一次跨过整窗，窗口之间就没有传递机会。这里的窗口以图像为单位，与图 3 在一次前向内限制描述符连接的窗口不同。

<div id="comparison" class="reading-point"></div>

## 哪些实验能证明模型在看内容

### 消融时，把不重排的结果也保留下来

Stanford Online Products（SOP）需要找出同一商品的其他照片。R@1 看排名第一的结果是否命中，R@10 看前十名中能否找到至少一个正例。mAP@R 先对每个查询取图库中相关图片的数量 R，再按前 R 名计算平均精度，最后汇总查询。找到一张正确图片和把多张相关图片排到前面，可以得到不同结论。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · SOP，重排前 100 张图，单位为 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Xiao_LOCORE_Image_Re-ranking_with_Long-Context_Sequence_Modeling_CVPR_2025_paper.pdf#page=7">表 4 · SOP，重排前 100 张图，单位为 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">设置</th><th scope="col">R@1</th><th scope="col">R@10</th><th scope="col">mAP@R</th></tr></thead>
    <tbody>
      <tr><th scope="row">仅全局初排</th><td>80.8</td><td>92.1</td><td>65.1</td></tr>
      <tr><th scope="row">逐对 RRT</th><td>81.9</td><td>92.4</td><td>67.2</td></tr>
      <tr><th scope="row">LoCoRE-tiny</th><td>82.4</td><td>93.1</td><td>68.0</td></tr>
      <tr><th scope="row">训练不打乱</th><td>80.7</td><td>91.9</td><td>65.1</td></tr>
      <tr><th scope="row">取消查询全局注意力</th><td>60.7</td><td>90.0</td><td>53.0</td></tr>
      <tr><th scope="row">评测时打乱</th><td>81.8 ± 0.1</td><td>92.8 ± 0.1</td><td>67.5 ± 0.0</td></tr>
    </tbody>
  </table>
</div>

以 tiny 为基线，取消训练打乱，mAP@R 下降 2.9 分，正好回到初排水平。这个结果与模型利用名次捷径的解释相符，得分相等还不能说明每张照片都保留了原位置。取消查询全局注意力损失 15.0 分，甚至低于初排 12.1 分。候选之间的交流需要查询提供参照。

已经做过打乱训练的模型，在评测时再打乱仍损失 0.5 分。原顺序含有有用的相关性线索，模型并未完全对输入排列保持不变。换到 base，把平均分改成首位置或 [SEP]，mAP@R 都从 71.0 变为 70.9，读出方式在这个设置下影响较小。

### 加入一百万个干扰项后还能提升吗

表 1 的 Revisited Oxford 与 Paris 分别考查两地地标检索。下面固定 SuperGlobal 全局描述符与 DINOv2 局部特征，取 Hard 方案。mAP 对每个查询的相关结果排序计分。+1M 在库中增加一百万个干扰项，仍只重排前 100 张。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · Hard，地标检索 mAP（%）↑，AMES* 的隐藏维为 768">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Xiao_LOCORE_Image_Re-ranking_with_Long-Context_Sequence_Modeling_CVPR_2025_paper.pdf#page=6">表 1 · Hard，地标检索 mAP（%）↑，AMES* 的隐藏维为 768 ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">ROxf</th><th scope="col">ROxf+1M</th><th scope="col">RPar</th><th scope="col">RPar+1M</th></tr></thead>
    <tbody>
      <tr><th scope="row">仅全局检索</th><td>72.1</td><td>61.9</td><td>83.5</td><td>69.1</td></tr>
      <tr><th scope="row">AMES*</th><td>74.4</td><td>65.7</td><td>83.7</td><td>71.3</td></tr>
      <tr><th scope="row">LoCoRE-small</th><td>77.6</td><td>68.9</td><td>84.9</td><td>72.3</td></tr>
      <tr><th scope="row">LoCoRE-base</th><td>79.5</td><td>71.2</td><td>85.2</td><td>72.7</td></tr>
    </tbody>
  </table>
</div>

ROxf+1M 上 base 比初排多 9.3 分，比 AMES* 多 5.5 分。RPar+1M 上相应差值为 3.6 和 1.4 分。前者检验重排有没有价值，后者比较同样使用局部描述符时不同重排办法的效果。相关图若从未进入候选池，重排仍无法把它找回来。

### 在鸟类、商品和服装之间，增大模型一定划算吗

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 固定每个数据集的初始描述符，单元格为 R@1 / mAP@R（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Xiao_LOCORE_Image_Re-ranking_with_Long-Context_Sequence_Modeling_CVPR_2025_paper.pdf#page=7">表 2 · 固定每个数据集的初始描述符，单元格为 R@1 / mAP@R（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">CUB-200</th><th scope="col">SOP</th><th scope="col">In-Shop</th></tr></thead>
    <tbody>
      <tr><th scope="row">仅全局初排</th><td>68.9 / 49.8</td><td>80.8 / 65.1</td><td>88.5 / 74.8</td></tr>
      <tr><th scope="row">RRT</th><td>68.7 / 55.6</td><td>81.9 / 67.2</td><td>88.3 / 77.6</td></tr>
      <tr><th scope="row">LoCoRE-tiny</th><td>71.4 / 58.1</td><td>82.4 / 68.0</td><td>89.1 / 78.4</td></tr>
      <tr><th scope="row">LoCoRE-small</th><td>74.6 / 61.0</td><td>83.3 / 69.4</td><td>89.4 / 78.8</td></tr>
      <tr><th scope="row">LoCoRE-base</th><td>78.3 / 64.8</td><td>83.8 / 71.0</td><td>87.9 / 77.0</td></tr>
    </tbody>
  </table>
</div>

CUB-200 上 base 相对初排的首位命中率提高 9.4 个百分点，SOP 提高 3.0，In-Shop 反而下降 0.6。服装检索里 small 的两项结果都好于 base。若界面只展示一张图，以 mAP@R 选模型可能错过首位退步。

### 重排更多图片，收益来自覆盖还是窗口重叠

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · LoCoRE-small，K 固定为 100，Hard mAP（%）↑。前向次数按窗口位置复算">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Xiao_LOCORE_Image_Re-ranking_with_Long-Context_Sequence_Modeling_CVPR_2025_paper.pdf#page=7">表 3 · LoCoRE-small，K 固定为 100，Hard mAP（%）↑。前向次数按窗口位置复算 ↗</a></caption>
    <thead><tr><th scope="col">候选 N</th><th scope="col">步长 S</th><th scope="col">前向次数</th><th scope="col">ROxf+1M</th><th scope="col">RPar+1M</th></tr></thead>
    <tbody>
      <tr><th scope="row">100</th><td>—</td><td>1</td><td>68.9</td><td>72.3</td></tr>
      <tr><th scope="row">200</th><td>50</td><td>3</td><td>70.4</td><td>74.3</td></tr>
      <tr><th scope="row">400</th><td>25</td><td>13</td><td>70.8</td><td>75.9</td></tr>
      <tr><th scope="row">400</th><td>50</td><td>7</td><td>70.9</td><td>75.8</td></tr>
      <tr><th scope="row">400</th><td>75</td><td>5</td><td>70.7</td><td>75.7</td></tr>
      <tr><th scope="row">400</th><td>100</td><td>4</td><td>69.1</td><td>73.1</td></tr>
    </tbody>
  </table>
</div>

固定 400 张，步长从 100 减到 50，Oxford 提高 1.8 分，Paris 提高 2.7 分。再减到 25，前向从 7 次增加到 13 次，两地的分数却只各移动了 0.1。窗口重叠有价值，继续增加重叠的收益很小。

### 每次查询重排 100 张图的开销

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 单次查询，100 张候选，原表延迟与显存">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Xiao_LOCORE_Image_Re-ranking_with_Long-Context_Sequence_Modeling_CVPR_2025_paper.pdf#page=8">表 5 · 单次查询，100 张候选，原表延迟与显存 ↗</a></caption>
    <thead><tr><th scope="col">方法</th><th scope="col">计算量（G FLOPs）</th><th scope="col">延迟（ms）↓</th><th scope="col">峰值显存 ↓</th></tr></thead>
    <tbody>
      <tr><th scope="row">RRT</th><td>518.5</td><td>74.4 ± 4.5</td><td>29.0 GB</td></tr>
      <tr><th scope="row">AMES*</th><td>679.2</td><td>61.1 ± 0.5</td><td>6.0 GB</td></tr>
      <tr><th scope="row">LoCoRE-tiny</th><td>200.0</td><td>18.5 ± 0.2</td><td>3.2 GB</td></tr>
      <tr><th scope="row">LoCoRE-small</th><td>517.5</td><td>24.7 ± 0.3</td><td>4.5 GB</td></tr>
      <tr><th scope="row">LoCoRE-base</th><td>1,035.1</td><td>140.1 ± 4.2</td><td>8.9 GB</td></tr>
    </tbody>
  </table>
</div>

small 和 RRT 的计算量相差约 0.2%，实测耗时却相差约三倍。并行程度和访存会影响从 FLOPs 到延迟的换算。base 的延迟超过 small 五倍，不能把 small 的速度与 base 的精度拼成一个运行点。表 5 也没有直接计时 400 张候选的多轮过程。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定查询和一张已知相关的目标照片，分两步干预。先只换排列，再保持目标名次不动、换掉一半无关候选。记录目标得分的方差、首位翻转率和最终 mAP@R。换顺序就变说明仍依赖位置，换内容才变则要检查候选之间的影响是否合理。</p>

---

论文与图表来源见 [Xiao 等，LoCoRE，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Xiao_LOCORE_Image_Re-ranking_with_Long-Context_Sequence_Modeling_CVPR_2025_paper.pdf)。
