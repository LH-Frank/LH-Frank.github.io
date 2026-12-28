---
layout: post
date: 2025-10-26 00:00:00 +0800
lang: zh-CN
topic: Paper Review
module: Vision-Language
math: true
description: 从一对一图文匹配到列表式学习，理解排名一致性如何帮助模型分辨语义相似程度。
permalink: /blogs/PaperReview/20251026-RankCLIP/RankCLIP/index.html
title: "RankCLIP: Ranking-Consistent Language-Image Pretraining"
---

一张狗的照片配一条狗的描述，另外两条文字分别写猫和飞机。CLIP 可以把正确描述排第一，却没有直接的标签规定猫和飞机谁该排第二。RankCLIP 想利用的，正是这两个未配对候选之间还保留的关系。

<div id="study" class="reading-point"></div>

## 一对一的标注漏掉了什么

{% include paper-figure.html id="rankclip-fig-1" %}

同一批训练对里，两张照片可能属于相近类别，也可能共享颜色、场景和动作。对比损失会用相似度区分负例难度，但训练标签只标出各自的配对项。把所有近邻一概拉近又会伤害精确检索，尤其是两个商品只差一个型号时。

作者提出的假设是，图像一侧已经学到的相对顺序，可以给文本一侧提供额外监督，反方向也一样。这个假设最容易在配文省略关键差异时失败。若两张照片共享一句宽泛的标题，文字分支并不知道型号应该如何排序。

<div id="mechanism" class="reading-point"></div>

## 四张相似度矩阵怎样给彼此提供监督

{% include paper-figure.html id="rankclip-fig-2" %}

### 编码和候选对齐

图像塔与文本塔分别输出单位向量。按配对顺序把它们排成矩阵 V、T，第 i 张图对应第 i 段文字。因此两个方向的第 j 列虽然一个是图、一个是句子，却都指向第 j 个样本对。这个索引对应关系让排序可以跨模态比较。

| 比较范围 | 一侧的相似度 | 另一侧的相似度 | 用同一行检查什么 |
| --- | --- | --- | --- |
| 跨模态 | 图找文 VTᵀ | 文找图 TVᵀ | 交换查询模态后，哪一对仍排得靠前 |
| 模态内 | 图找图 VVᵀ | 文找文 TTᵀ | 图像近邻能否在文字中保持接近 |

### Plackett–Luce 损失怎样惩罚一次排错

对一行候选，用一侧排序得到参考顺序，另一侧给出分数。按式（1）至（3），每一步只在未被选走的候选中做 softmax，取参考项的概率。把各步概率相乘，取负对数就是这条次序的损失。

以下是一个三项演算。参考顺序为 A、B、C，表中是模型分数取指数后的非负权重。两行都把 A 排在第一位。

| A、B、C 权重 | 第一步选 A | 第二步选 B | 目标顺序概率 | 负对数损失 ↓ |
| --- | ---: | ---: | ---: | ---: |
| 6、3、1 | 6/10 | 3/4 | 0.45 | 0.799 |
| 6、1、3 | 6/10 | 1/4 | 0.15 | 1.897 |

普通首位配对损失在两行都只看到 0.6。列表损失还会追问选掉 A 后能不能把 B 放在 C 前面，多出的惩罚约为 ln 3。原论文以批内样本构造候选，批中有没有相近样本会改变这部分监督的价值。

### 什么时候信任参考排名

式（8）保留原始 CLIP 损失，再加上带权重的模态内与跨模态排序损失。训练早期两个塔的邻域都不稳定，直接让它们相互监督，错误次序也可能被放大。作者先让配对目标形成基本结构，再逐渐提高两项排序权重。

<div id="comparison" class="reading-point"></div>

## 分类、双向检索和迁移分开看

### 同样的 ViT-B/32，改目标后谁真正受益

表 1 使用 CC3M 训练。ImageNet-1K 零样本 Top-1 看正确类别能否排第一。MSCOCO 的 Recall@K 看前 K 个位置里有没有有效配对，两个检索方向允许的正确答案集合不同。CLIP 是基础对照，CyCLIP 检查其他一致性约束，ALIP 则提供另一种处理图文监督的参照。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 分类和 MSCOCO 检索，单位为 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.09387v3#page=4">表 1 · 分类和 MSCOCO 检索，单位为 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">分类 Top-1</th><th scope="col">图搜文 R@1</th><th scope="col">文搜图 R@1</th><th scope="col">文搜图 R@10</th></tr></thead>
    <tbody>
      <tr><th scope="row">CLIP</th><td>9.06</td><td>6.68</td><td>3.70</td><td>14.04</td></tr>
      <tr><th scope="row">CyCLIP</th><td>9.40</td><td>6.50</td><td>3.72</td><td>16.06</td></tr>
      <tr><th scope="row">ALIP</th><td>9.71</td><td>6.04</td><td>3.70</td><td>14.38</td></tr>
      <tr><th scope="row">RankCLIP</th><td>10.16</td><td>7.18</td><td>3.74</td><td>14.18</td></tr>
    </tbody>
  </table>
</div>

相对 CLIP，分类多 1.10 个百分点，图搜文首位多 0.50，文搜图首位只多 0.04。若应用展示十张图片，文搜图反而是 CyCLIP 最好。正文对检索的总体评价需要结合方向与 K 来读，0.04 个百分点也缺少重复训练区间来判断稳定性。

### 换测试分布和换读出方式，是两个问题

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 不重新训练的零样本 Top-1（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.09387v3#page=5">表 2 · 不重新训练的零样本 Top-1（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">V2-Matched</th><th scope="col">V2-Threshold</th><th scope="col">V2-Top</th><th scope="col">ImageNet-R</th></tr></thead>
    <tbody>
      <tr><th scope="row">CLIP</th><td>7.53</td><td>8.89</td><td>10.76</td><td>9.36</td></tr>
      <tr><th scope="row">CyCLIP</th><td>7.68</td><td>9.10</td><td>11.20</td><td>9.23</td></tr>
      <tr><th scope="row">ALIP</th><td>7.82</td><td>9.65</td><td>11.43</td><td>10.92</td></tr>
      <tr><th scope="row">RankCLIP</th><td>9.01</td><td>10.32</td><td>12.31</td><td>11.34</td></tr>
    </tbody>
  </table>
</div>

ImageNetV2 改变测试图片的选择，ImageNet-R 还引入绘画等不同表达方式。在后者上，对 CLIP 的差距有 1.98 个百分点，换成 ALIP 只剩 0.42。较强对照能减少把所有改善都算给排名一致性的风险。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 冻结编码器，线性分类准确率（%）↑，末列为原表十项均值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.09387v3#page=5">表 3 · 冻结编码器，线性分类准确率（%）↑，末列为原表十项均值 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">CIFAR-10</th><th scope="col">DTD</th><th scope="col">SST2</th><th scope="col">SVHN</th><th scope="col">十项均值</th></tr></thead>
    <tbody>
      <tr><th scope="row">CLIP</th><td>77.6</td><td>43.2</td><td>51.0</td><td>50.5</td><td>52.0</td></tr>
      <tr><th scope="row">CyCLIP</th><td>76.8</td><td>45.8</td><td>51.5</td><td>41.3</td><td>51.2</td></tr>
      <tr><th scope="row">ALIP</th><td>71.1</td><td>47.1</td><td>53.3</td><td>38.3</td><td>48.7</td></tr>
      <tr><th scope="row">RankCLIP</th><td>78.4</td><td>42.4</td><td>53.4</td><td>47.7</td><td>52.3</td></tr>
    </tbody>
  </table>
</div>

线性探测给下游分类头提供标签，检验冻结特征中是否有可以直接读出的信息。十项均分只高于 CLIP 0.3 个百分点，纹理 DTD 和数字 SVHN 还分别低 0.8 和 2.8 个百分点。分类词表与图像对齐得更好，并不保证任意下游分类器都能获益。

### 固定权重、扩大数据和更换视觉骨干

{% include paper-figure.html id="rankclip-fig-3" %}

图 3 检验增益能否在多组固定权重下出现。单独扫描一个权重可以看敏感性，却没有覆盖两者的所有组合。若想证明渐进调度本身有效，需要在相同计算量下与充分调过的固定权重比较。

{% include paper-figure.html id="rankclip-fig-4" %}

图 4 左边在相同数据量下比较两条曲线，更接近数据效率问题。500K 至 3M 从 CC3M 取样，15M 点来自 YFCC15M。最右一段同时改变了数据来源，不能解释成仅增加样本量的效果。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 同骨干内配对，箭头为 CLIP → RankCLIP，单位为 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2404.09387v3#page=6">表 4 · 同骨干内配对，箭头为 CLIP → RankCLIP，单位为 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">骨干</th><th scope="col">ImageNet Top-1</th><th scope="col">图搜文 R@1</th><th scope="col">文搜图 R@1</th><th scope="col">线性均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">RN50</th><td>21.6 → 30.9</td><td>15.6 → 19.5</td><td>6.7 → 7.5</td><td>64.2 → 68.9</td></tr>
      <tr><th scope="row">ViT-B/32</th><td>20.7 → 26.2</td><td>11.9 → 13.8</td><td>5.1 → 6.0</td><td>60.7 → 61.3</td></tr>
    </tbody>
  </table>
</div>

分类上两种骨干分别提高 9.3 和 5.5 个百分点，线性探测分别提高 4.7 和 0.6 个百分点。两种骨干上的改善方向一致，幅度相差很大。同为 ViT-B/32，表 1 和表 4 的 CLIP 起点已不同，应在各表内部配对。

### 从特征和热图能读到哪一步

{% include paper-figure.html id="rankclip-fig-6" %}

图 6 用降维投影和距离分布观察两种模态的间隙。若所有向量都挤在狭小区域，模态也会显得接近。第 6.2 节进一步考察配对对齐与表示均匀性，正是为了区分对齐和整体收缩。

{% include paper-figure.html id="rankclip-fig-7" %}

图 7 中可以换一个名词，检查响应是否从人移到摩托车或帽子。要上升到定位质量，需要在同一批有框标注的图上比较目标覆盖率与背景响应。个别热图无法回答最初的问题，即未匹配的近邻到底排对了多少。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在同一批量内逐步加入近义描述，同时保留外观相近但型号不同的困难负例。请标注者给出多重正例与相对次序，分开测首位命中、近邻排序相关性和错型号率。如果近义描述靠前的同时错型号率升高，排序损失可能过度平滑了边界。</p>

---

论文与图表来源见 [Zhang 等，RankCLIP，arXiv v3](https://arxiv.org/pdf/2404.09387v3)。
