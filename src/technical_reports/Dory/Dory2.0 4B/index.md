---
layout: page
title: "技术报告 Dory|Dory2.0 4B: A Looped Language Model That Teaches Itself"
description: "核对 52 层如何执行 124 次层运算，重算 13 项均分、两种缓存和每解出一题的成本。"
model: Dory
lang: zh-CN
date: 2027-01-02 00:00:00 +0800
permalink: /technical-reports/dory-2-4b/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape | replace: '|', '|<wbr>' }}

Faisal Ladhak、Shantanu Acharya 等，NVIDIA · 2026 年 12 月 29 日提交，31 日列入 arXiv 新稿 · [论文 v1](https://arxiv.org/abs/2612.47240v1) · [PDF](https://arxiv.org/pdf/2612.47240v1) · [BF16 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)

<div id="study" class="reading-point"></div>

把同一个 4B 模型的中间部分多算一遍，SciCode 上每成功解出一题的估算成本降到原来的 30%。换成长文推理，成本却升到 103%。两组数字都来自 Dory2.0 图 9。区别在于，一道题没解出来，也消耗了输入和输出词元。

这里有三个可以分开验证的问题。重复的层怎样拿到新的信息？同一套参数能否同时胜任快答和深算？如果要为一类请求选择循环次数，应该优化平均分、每次成功的成本，还是等待时间？

<div id="mechanism" class="reading-point"></div>

## 先跟一个词元走过整座网络

{% include paper-figure.html id="dory2-fig-2" %}

**入口。** 词元嵌入经过 14 层得到固定表示 h。循环状态从 h 开始，每次进入共享块前再加一次 h。第一轮实际接收 2h。第二轮起，入口会重新归一化，并按当前进度调整输入的注入量。这样，即使上一轮的状态已经变化，原始表示仍有一条直接通路。

**共享的 24 层。** 论文表 1 给出 4.12B 参数和 3,072 维隐藏状态。下面按[发布配置的固定版本](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/ce8aed8438f7c3a6987c39e6fe1f75744dbc2d36/config.json)顺序切分层类型，与图 2c 对照。这里作者把每个混合器单独算一层。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 与图 2c · 按配置逐段计数。末列是四轮请求每个词元经过的层数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=6">表 1 与图 2c · 按配置逐段计数。末列是四轮请求每个词元经过的层数 ↗</a></caption>
    <thead><tr><th scope="col">位置</th><th scope="col">GDP</th><th scope="col">全注意力</th><th scope="col">MLP</th><th scope="col">单份层数</th><th scope="col">四轮执行数</th></tr></thead>
    <tbody>
      <tr><th scope="row">输入</th><td>6</td><td>2</td><td>6</td><td>14</td><td>14</td></tr>
      <tr><th scope="row">共享</th><td>11</td><td>3</td><td>10</td><td>24</td><td>96</td></tr>
      <tr><th scope="row">输出</th><td>6</td><td>1</td><td>7</td><td>14</td><td>14</td></tr>
      <tr><th scope="row">合计</th><td>23</td><td>6</td><td>23</td><td>52</td><td>124</td></tr>
    </tbody>
  </table>
</div>

{% include paper-figure.html id="dory2-fig-3" %}

**三种运算分工。** Gated DeltaProduct（GDP）沿词元方向维护定长矩阵。每个词元到来，先衰减旧状态，再连续做三次受门控的写入，最后用查询读出。全注意力保留逐个回看的能力，24 个查询头共享 8 组键值，头宽 128，不额外加入位置编码。MLP 把通道扩到 12,288，做平方 ReLU 后投回。循环内只有三层全注意力，长历史的逐位置读取集中在这三层。

**状态写回。** 共享块返回候选 r，外层更新为「旧状态 + 步长 ×（r − 旧状态）」。步长看词元、通道和循环进度。总预算两轮时的第二轮要交卷，四轮时的第二轮只走了一半。模型用两个数区分它们，分别是已用比例和总预算相对上限的比例。[循环状态详解](/blogs/base-model/dory-loop-state/)给出了同一个门在两种预算下的计算。

**输出。** 14 层输出块只读最后的状态和末轮条件，再经独立语言模型头产生词表分数。请求开始时就指定 k。一轮走 52 层，之后每轮只加 24 层。没有哪一步根据置信度自动提前停止。

## 为什么浅层模型也能从深层计算中获益

{% include paper-figure.html id="dory2-fig-4" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3 节及附录表 6 · 训练顺序与深度分配，T、B 分别为万亿和十亿词元">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=7">第 3 节及附录表 6 · 训练顺序与深度分配，T、B 分别为万亿和十亿词元 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">规模</th><th scope="col">循环策略</th><th scope="col">实际监督</th></tr></thead>
    <tbody>
      <tr><th scope="row">预训练前半</th><td>3.5T</td><td>一轮</td><td>预测下一词元</td></tr>
      <tr><th scope="row">预训练后半</th><td>3.5T</td><td>一至四轮，部分并行进程固定一轮</td><td>反传穿过所有已执行的轮次</td></tr>
      <tr><th scope="row">扩展上下文</th><td>50B</td><td>沿用混合深度</td><td>8,192 扩到 262,144</td></tr>
      <tr><th scope="row">监督微调</th><td>4 遍</td><td>沿用混合深度</td><td>只对助手输出计算交叉熵</td></tr>
      <tr><th scope="row">可验证奖励强化学习</th><td>200 步</td><td>题目配额 4∶1∶1∶1</td><td>同题 16 条轨迹的相对奖励</td></tr>
      <tr><th scope="row">深度蒸馏</th><td>128 步，选第 94 步</td><td>学生一至三轮，教师多一轮</td><td>逐词元对数概率差</td></tr>
    </tbody>
  </table>
</div>

预训练到 3.1T 左右先改变数据配比，到 3.5T 才切换深度。两次改动各有自己的时间点。[训练课程](/blogs/pre-training/dory-loop-curriculum/)把每步的层数和题目分配分开计算。到最后一阶段，浅层先写出自己的解法，深一轮的模型沿同一段解法打分。[深度蒸馏](/blogs/alignment/dory-depth-distillation/)展示了为什么换成外部大教师可能让答案变长。

<div id="comparison" class="reading-point"></div>

## 实验一　同一模型多算几轮，能换来哪些能力

[表 7](https://arxiv.org/pdf/2612.47240v1#page=25)列出各任务的评分和重复次数。所有模型按任务共用同一套评测程序，窗口为 262,144，温度 1.0，除 AA-LCR 外 top-p 为 0.95。每种设置运行一次。对同题重复采样是为了估计单次表现，和训练多次取平均有区别。下表保留同规模的稠密 Qwen 与总参数较多的稀疏 Qwen，便于分别看同规模和高分基线。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 节选 · 除 Elo 与综合分外均为 %，越高越好。括号为每题采样次数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=16">表 4 节选 · 除 Elo 与综合分外均为 %，越高越好。括号为每题采样次数 ↗</a></caption>
    <thead><tr><th scope="col">基准与指标</th><th scope="col">一轮</th><th scope="col">两轮</th><th scope="col">三轮</th><th scope="col">四轮</th><th scope="col">Qwen3.5 4B</th><th scope="col">Qwen3.6 35B-A3B</th></tr></thead>
    <tbody>
      <tr><th scope="row">GDPval-AA v2 工作产物 Elo（1）</th><td>651</td><td>878</td><td>941</td><td>943</td><td>424</td><td>987</td></tr>
      <tr><th scope="row">τ³-Bench Banking 任务成功率（8）</th><td>10.7</td><td>18.4</td><td>20.0</td><td>19.7</td><td>5.0</td><td>9.5</td></tr>
      <tr><th scope="row">Terminal-Bench 2.1 pass@1（8）</th><td>14.5</td><td>25.8</td><td>30.8</td><td>30.1</td><td>14.9</td><td>43.4</td></tr>
      <tr><th scope="row">HLE 无工具准确率（1）</th><td>8.5</td><td>13.7</td><td>15.7</td><td>15.8</td><td>11.3</td><td>19.2</td></tr>
      <tr><th scope="row">GPQA Diamond 无工具准确率（8）</th><td>65.7</td><td>72.5</td><td>74.6</td><td>75.6</td><td>77.7</td><td>85.4</td></tr>
      <tr><th scope="row">AIME 2025 pass@1（64）</th><td>74.8</td><td>91.4</td><td>93.2</td><td>94.6</td><td>78.3</td><td>92.0</td></tr>
      <tr><th scope="row">AIME 2026 pass@1（64）</th><td>72.8</td><td>89.6</td><td>91.4</td><td>93.4</td><td>80.9</td><td>92.1</td></tr>
      <tr><th scope="row">IMO-AnswerBench 答案准确率（8）</th><td>59.2</td><td>76.6</td><td>81.4</td><td>82.8</td><td>65.5</td><td>80.4</td></tr>
      <tr><th scope="row">SciCode 子任务准确率（8）</th><td>20.3</td><td>32.4</td><td>35.2</td><td>35.2</td><td>25.8</td><td>37.2</td></tr>
      <tr><th scope="row">LiveCodeBench v6 pass@1（3）</th><td>57.8</td><td>72.8</td><td>76.0</td><td>77.4</td><td>56.7</td><td>79.3</td></tr>
      <tr><th scope="row">SWE-bench Verified 解决率（3）</th><td>47.1</td><td>61.5</td><td>64.1</td><td>65.5</td><td>54.7</td><td>69.9</td></tr>
      <tr><th scope="row">IFBench 逐条指令严格准确率（8）</th><td>67.0</td><td>72.7</td><td>75.3</td><td>76.0</td><td>53.8</td><td>57.4</td></tr>
      <tr><th scope="row">AA-LCR 裁判判对率（16）</th><td>57.0</td><td>69.2</td><td>72.2</td><td>73.0</td><td>64.7</td><td>68.5</td></tr>
      <tr><th scope="row">原表综合分</th><td>43.3</td><td>55.0</td><td>57.8</td><td>58.6</td><td>45.0</td><td>58.4</td></tr>
    </tbody>
  </table>
</div>

**深度的边际收益。** 第二轮拿到 11.7 分，约占一到四轮总增量的 76%。第三轮再加 2.8，第四轮只加 0.8。四轮相对一轮每项都高，但终端任务在第三轮达到 30.8%，第四轮回到 30.1%。四轮 GPQA 仍低于同规模 Qwen3.5 的 77.7%。增加计算能补到什么程度，取决于任务。

**总分对权重有多敏感？** 按作者公式先把 GDPval 换成（Elo − 500）÷ 20，再将 13 项等权平均。四轮 Dory 在 6 项上高于 Qwen3.6，在 7 项上落后。IFBench 单项差 18.6 个百分点，已足以改变总分排序。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="本文按表 4 已显示的数值复算 · 综合分 ↑，最后一列为两者之差">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=16">本文按表 4 已显示的数值复算 · 综合分 ↑，最后一列为两者之差 ↗</a></caption>
    <thead><tr><th scope="col">汇总规则</th><th scope="col">四轮 Dory</th><th scope="col">Qwen3.6 35B-A3B</th><th scope="col">差</th></tr></thead>
    <tbody>
      <tr><th scope="row">原协议 13 项等权</th><td>58.56</td><td>58.36</td><td>+0.20</td></tr>
      <tr><th scope="row">敏感性检查，去掉 IFBench 后 12 项等权</th><td>57.10</td><td>58.44</td><td>−1.33</td></tr>
    </tbody>
  </table>
</div>

第二行只检验排序是否依赖某一项。差值取自舍入前的均分。若主要做终端执行或软件修复，表里的 30.1 对 43.4、65.5 对 69.9 更有参考价值。模型的总参数倍率也不能当作推理成本倍率。

## 实验二　每解出一题，到底要付多少计算量

{% include paper-figure.html id="dory2-fig-9" %}

[附录 B.2](https://arxiv.org/pdf/2612.47240v1#page=24)先测 64 路并发的输出单价和一条 64K 提示的输入单价。对每种深度，把所有尝试的输入、输出词元分别乘单价再相加，最后除以完整成功的尝试次数。失败同样计入成本。这里的单价按处理时间估计，没有加入外部工具账单或排队耗时。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 9 · 本任务一轮解题成本设为 1，越低越好。末列给出成功条件">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=18">图 9 · 本任务一轮解题成本设为 1，越低越好。末列给出成功条件 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">两轮</th><th scope="col">四轮</th><th scope="col">成本分母</th></tr></thead>
    <tbody>
      <tr><th scope="row">SciCode</th><td>0.30×</td><td>0.40×</td><td>整题通过</td></tr>
      <tr><th scope="row">Terminal-Bench 2.1</th><td>0.49×</td><td>0.39×</td><td>终端任务完成</td></tr>
      <tr><th scope="row">AIME 2026</th><td>0.64×</td><td>0.86×</td><td>答案正确</td></tr>
      <tr><th scope="row">SWE-bench Verified</th><td>0.75×</td><td>1.01×</td><td>问题解决</td></tr>
      <tr><th scope="row">AA-LCR</th><td>1.03×</td><td>1.58×</td><td>长文问题判对</td></tr>
      <tr><th scope="row">IFBench</th><td>1.09×</td><td>1.47×</td><td>所有要求都满足</td></tr>
      <tr><th scope="row">GPQA Diamond</th><td>1.11×</td><td>1.61×</td><td>科学题答对</td></tr>
    </tbody>
  </table>
</div>

二轮有 10 项比一轮省，四轮只剩 6 项。SciCode 的得分给子任务部分信用，成本只数整题通过。因此不能用上表的 32.4% 除以 20.3% 来推回成本。AA-LCR 还有一项不易省掉的长输入成本。[图 1](https://arxiv.org/pdf/2612.47240v1#page=2)所说四轮少写 44%，取的是各任务相对输出长度的几何平均，不能据此断言耗时降低 44%。

## 实验三　算到四轮，历史状态应该留几份

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 同一权重在十项子集的结果，分数 ↑。末轮覆盖只改注意力历史">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.47240v1#page=19">表 5 · 同一权重在十项子集的结果，分数 ↑。末轮覆盖只改注意力历史 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">一轮</th><th scope="col">四轮各存一份</th><th scope="col">四轮只留末轮</th><th scope="col">四轮变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">AA-LCR</th><td>57.0</td><td>73.0</td><td>67.3</td><td>−5.7</td></tr>
      <tr><th scope="row">LiveCodeBench v6</th><td>57.8</td><td>77.4</td><td>74.3</td><td>−3.1</td></tr>
      <tr><th scope="row">τ³-Bench Banking</th><td>10.7</td><td>19.7</td><td>21.0</td><td>+1.3</td></tr>
      <tr><th scope="row">十项均分</th><td>42.1</td><td>56.2</td><td>54.8</td><td>−1.4</td></tr>
    </tbody>
  </table>
</div>

只留末轮后，历史键值回到一轮大小。十项平均还保留约 90% 的深度收益，长文任务却只保留约 64%。另一项优化由同一模型先写四个候选词元再并行验证，单请求最高 1.78 倍。两项优化各自测试，不能把一项的节省与另一项的吞吐合成一条实测结果。[缓存和解码实验](/blogs/long-context/dory-last-loop/)列出具体批量与计时区间。

<div id="open-question" class="reading-point"></div>

## 用哪一轮作为起点

同样使用共享参数，[Piccolo-1.5](/technical-reports/piccolo-1-5/) 把额外计算分给两个局部块，第二遍只写回部分改变量。Dory 则让整个共享块重复执行，用进度和词元状态共同控制写回。

在原报告的分布上，若关心每次成功消耗多少计算，可以先试两轮。若四轮能满足时延要求且任务偏竞赛数学，四轮提供更高单次正确率。对长文服务，建议再单列缓存策略。

**待验证实验。** 在同一张卡上预先按输入长度分桶，对每道题固定采样种子和工具额度，交叉测试深度、缓存策略和是否启用投机解码。记录整题成功、峰值显存、首词元和第 95 百分位完工时间。本文核对了公开模型配置、图表与汇总计算，尚未运行该服务实验。

</div>
