---
layout: post
title: "技术报告 Pre-training|The Polar Express: Optimal Matrix Sign Methods and their Application to the Muon Algorithm"
archive_title: "Polar Express｜Muon 的矩阵迭代要做几轮"
description: "ICLR 2026 Honorable Mention。用三阶对角矩阵重算五次多项式迭代，核对近似误差、验证损失与单步时间的关系。"
topic: Pre-training
lang: zh-CN
date: 2026-12-17 00:00:00 +0800
permalink: /blogs/pre-training/polar-express/
---

Noah Amsel、David Persson、Christopher Musco、Robert M. Gower · [ICLR 2026 Honorable Mention](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/) · [会议定稿 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf)

## Summary

如果能精确算出 [Muon](/blogs/pre-training/muon/) 需要的矩阵方向，训练结果会更好吗？Amsel 等人把近似迭代换成精确奇异值分解。在 GPT-2-Small 的这组实验里，验证损失和迭代六轮时接近，每个训练步的耗时却约翻了一倍。

Polar Express 解决的是预算有限时的另一个问题。只给五六轮矩阵运算，怎样让最难处理的奇异值也尽快靠近 1？作者让每轮使用不同的多项式，下一轮的系数取决于上一轮留下的误差范围。

## 领域问题

设动量矩阵 M 的薄奇异值分解为 UΣVᵀ。以满秩情形为例，Muon 需要的极因子是 UVᵀ。想象一个对角矩阵，三个对角元分别是 1、0.1 和 0.001。直接除以矩阵范数，三个方向之间仍差一千倍。极分解把三个正对角元都变成 1。

GPU 擅长矩阵乘法。对矩阵 X 先算 A = XXᵀ，再算 aX + (bA + cA²)X。在奇异向量坐标里，这相当于对每个奇异值 x 应用同一个五次奇多项式 ax + bx³ + cx⁵。整个过程无需显式求出奇异向量。

<div id="study" class="reading-point"></div>

## 研究动机

最小的奇异值离 1 很远，靠近 1 的值又不宜被推得太远。若在区间中间表现很好，两端误差很大，最坏方向仍会决定矩阵的谱范数误差。反过来，第一轮把区间压窄后，下一轮继续照顾原区间内早已消失的取值，也浪费了有限的次数。

这里还要分清 Muon 的两个调节位置。[M4 的多教师蒸馏](/blogs/alignment/multi-teacher-on-policy-distillation/)改变动量系数，决定哪些历史梯度进入矩阵。Polar Express 拿到这个矩阵之后，才处理怎样逼近极因子。M4 的实验没有检验替换成 Polar Express 的效果。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="polar-express-fig-2" %}

定理 3.1 固定迭代轮数、每轮允许的奇数次数和初始正区间。先找让区间内最大绝对误差 `∣1 − p(x)∣` 最小的多项式，再把这个多项式在区间上的最小值和最大值交给下一轮。作者证明，在允许的这类多项式复合中，逐轮选取能达到整体的最小最坏误差。这个最优性针对谱近似，目标里没有验证损失。

运行时无需每步重新拟合。第 3.3 至 3.5 节估计归一化后的下界为 0.001，上界为 1，离线求出系数。为避免低精度舍入把值推到区间外，实际实现加入 1.01 的安全系数，前几轮也减弱了多项式的振荡。这些调整使实际迭代与理想定理有所区别。

### 同一块矩阵，最小的方向何时追上来

我按会议版附录 A 的 Implementation 1 读取系数和归一化方式，在 NumPy 中用双精度计算上述对角矩阵。下表按原坐标排列，最后一列是相对目标单位阵的谱范数误差。论文训练时用 bfloat16，这里只检查迭代的数值行为。

| 轮次 | 第一项 | 第二项 | 第三项 | 最大误差 |
| ---: | ---: | ---: | ---: | ---: |
| 归一化后 | 0.9852 | 0.0985 | 0.0010 | 0.9990 |
| 1 | 1.4615 | 0.7866 | 0.0081 | 0.9919 |
| 3 | 1.5518 | 1.6137 | 0.1284 | 0.8716 |
| 5 | 0.8707 | 0.9021 | 0.8371 | 0.1629 |
| 6 | 0.9975 | 1.0000 | 0.9930 | 0.0070 |

第一项刚开始已经很接近 1，第一轮却去了 1.46。允许一部分方向暂时越过 1，给了小方向更快增长的空间。盯着一个元素看，容易错过最坏误差的下降。

<div id="comparison" class="reading-point"></div>

## 实验分析

**什么时候可以停？** 图 5 固定 GPT-2-Small、FineWeb 的 10 亿个 token、学习率 0.05 和权重衰减 0.1。两三轮近似的验证损失偏高，五六轮以后趋平。继续增加到 30 轮，乃至直接求 SVD，也看不到相应收益。前向和反向计算占了大部分时间，少做几轮多项式带来的整步节省很小。

**小方向究竟有多重要？** 附录图 9 固定大奇异值方向，把小于最大值约千分之一的方向分别保留、清零或反向。在这组小模型实验里，三者的验证损失相近。把分界提高到百分之一，反向处理的损失明显上升。这个对照解释了为何继续压低最小方向的误差可能不再划算。

**换大模型后差多少？** 图 6 使用 GPT-2-Large（774M）、FineWeb 的 100 亿个词元和 0.1 权重衰减。三种迭代方案在各自的学习率扫描中都以 0.002 取得最低验证损失。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6，验证损失越低越好">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=10">图 6，验证损失越低越好 ↗</a></caption>
    <thead><tr><th scope="col">迭代方案</th><th scope="col">损失</th></tr></thead>
    <tbody>
      <tr><th scope="row">Jordan</th><td>2.921</td></tr>
      <tr><th scope="row">You</th><td>2.919</td></tr>
      <tr><th scope="row">Polar Express</th><td>2.913</td></tr>
    </tbody>
  </table>
</div>

对照最接近的 You，绝对差为 0.006。图 5 中增加迭代轮数也很快饱和。即便正交误差缩小几十倍，也不意味着语言损失按比例下降，独立重复次数还不足以估计换种子的波动。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　把固定迭代次数改成按层停止，对照相同训练时间内的验证损失。哪些矩阵值得花最后一轮计算？</p>

迁移到新模型时，我会先固定数据顺序与训练预算，对照四、五、六轮的验证损失和单步时间，再抽查真实动量矩阵的谱。如果损失已经持平，单独展示数值误差更小，还不足以支持增加迭代次数。

[作者实现](https://github.com/NoahAmsel/PolarExpress)
