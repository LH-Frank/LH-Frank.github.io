---
layout: page
title: "Qwen3.8-Next｜从混合注意力到稀疏检索，哪些改动经得起消融？"
permalink: /technical-reports/qwen3-8-next/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2608.30320v1](https://arxiv.org/pdf/2608.30320v1)

<div id="study" class="reading-point"></div>

Qwen3.8-Flash-Next 把三层 Gated DeltaNet 与一层全局读取交替使用，继续预训练时在全局层引入 QSA。报告列出 125B 主体、每 token 激活约 6B，另有约 51B 的 N-gram 表放在加速器外。理解这个方案要分别考虑检索质量、内存访问和训练稳定性。

## 先对齐检查点，避免混用家族名称

| 官方资料 | 四层一组的组成 | 路由设置 |
| --- | --- | --- |
| [Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | 三层 GDN 加一层门控注意力，共 12 组 | 512 选 10，另加一个共享专家 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 相同交替方式，共 10 组 | 256 选 8，另加一个共享专家 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 相同交替方式，共 10 组 | 256 选 8，另加一个共享专家 |

前三份是模型卡。层布局相同不代表数据和训练方法相同。下面的实验来自 3.8-Next 技术报告，不能反推上述检查点的性能。

<div id="mechanism" class="reading-point"></div>

## 为什么留下全局读取，又把它稀疏化

{% include paper-figure.html id="qwen3-8-next-fig-1" %}

**连续更新。** 固定大小的状态适合连续汇总，精确找回一个早期数字仍需要直接访问旧位置。GDN 在状态更新时调节旧信息的保留量，再根据当前键下的预测误差写入新值。

{% include paper-figure.html id="qwen3-8-next-fig-2" %}

**全局读取。** 每四层给一次按位置取数的机会。用全注意力分布教索引器挑块，再切换到稀疏训练，使模型适应只能读到候选的条件。

{% include paper-figure.html id="qwen3-8-next-fig-3" %}

**跨层传递和查表。** 门控残差扩宽残差流，在读入子层时逐元素控制信息。第二层根据短串查主存中的嵌入表，利用预取重叠传输和计算。查表按短串寻址，QSA 则按当前查询寻找历史，两者发生错误时需要查不同的位置。

<div id="comparison" class="reading-point"></div>

### 先看递推层，再看稀疏层

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 九项任务等权平均，另列数学与代码两项得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2608.30320v1#page=5">表 1 · 九项任务等权平均，另列数学与代码两项得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">结构</th><th scope="col">MATH</th><th scope="col">EvalPlus</th><th scope="col">九项均值</th></tr></thead>
    <tbody>
      <tr><th scope="row">全注意力</th><td>49.40</td><td>51.01</td><td>49.87</td></tr>
      <tr><th scope="row">滑动窗口混合</th><td>45.48</td><td>52.12</td><td>51.15</td></tr>
      <tr><th scope="row">GDN 混合</th><td>53.98</td><td>49.71</td><td>53.81</td></tr>
    </tbody>
  </table>
</div>

GDN 混合方案在九项中八项超过全注意力，EvalPlus 却低 1.30 分。滑动窗口也是局部替代方案，均分上升却伴随数学分下降。接下来表 3 再比较全局位置的读取方式。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 八线索 MRCR，固定测试长度比较全注意力与 QSA">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2608.30320v1#page=8">表 3 · 八线索 MRCR，固定测试长度比较全注意力与 QSA ↗</a></caption>
    <thead><tr><th scope="col">长度</th><th scope="col">全注意力</th><th scope="col">QSA</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">128K</th><td>97.14</td><td>95.98</td><td>−1.16</td></tr>
      <tr><th scope="row">256K</th><td>94.20</td><td>93.00</td><td>−1.20</td></tr>
      <tr><th scope="row">512K</th><td>30.66</td><td>40.53</td><td>+9.87</td></tr>
      <tr><th scope="row">1M</th><td>20.71</td><td>26.44</td><td>+5.73</td></tr>
    </tbody>
  </table>
</div>

八条相似线索散落在长输入里，模型要找出指定的那一条。QSA 到 512K 才在表中领先，1M 的绝对成绩依然偏低。表 4 另测四步推测解码，全注意力与 QSA 的平均接受长度为 4.06 和 4.07。它检验复用索引是否伤害草稿接受，单靠它算不出端到端加速。

## 更低的损失为什么没换来更高的分数

表 8 固定总参数量，给 N-gram 查表更多空间就要相应减少专家。损失看词元预测，MMLU 和 GSM8K 看整道知识题或数学题是否答对。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · 固定参数预算，N-gram 容量挤占专家容量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2608.30320v1#page=15">表 8 · 固定参数预算，N-gram 容量挤占专家容量 ↗</a></caption>
    <thead><tr><th scope="col">查表占比</th><th scope="col">损失 ↓</th><th scope="col">MMLU ↑</th><th scope="col">GSM8K ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">0</th><td>1.202</td><td>68.25</td><td>74.79</td></tr>
      <tr><th scope="row">10%</th><td>1.200</td><td>68.15</td><td>72.86</td></tr>
      <tr><th scope="row">25%</th><td>1.197</td><td>67.71</td><td>73.65</td></tr>
      <tr><th scope="row">50%</th><td>1.201</td><td>67.75</td><td>74.45</td></tr>
    </tbody>
  </table>
</div>

0 到 25% 时，损失改善 0.005，MMLU 和 GSM8K 却分别低 0.54 和 1.14 个百分点。一种可能是高频短串在逐词损失里占很大权重，整题得分更依赖少数关键步骤。拿走专家容量也是另一种解释。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9 · 允许新增参数，词表倍数以基础词表为单位">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2608.30320v1#page=15">表 9 · 允许新增参数，词表倍数以基础词表为单位 ↗</a></caption>
    <thead><tr><th scope="col">N-gram 词表</th><th scope="col">损失 ↓</th><th scope="col">MMLU ↑</th><th scope="col">GSM8K ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">无</th><td>1.585</td><td>62.78</td><td>59.21</td></tr>
      <tr><th scope="row">20 倍</th><td>1.553</td><td>64.14</td><td>65.09</td></tr>
      <tr><th scope="row">50 倍</th><td>1.541</td><td>64.71</td><td>64.00</td></tr>
      <tr><th scope="row">100 倍</th><td>1.534</td><td>64.70</td><td>63.08</td></tr>
      <tr><th scope="row">200 倍</th><td>1.526</td><td>64.85</td><td>62.96</td></tr>
    </tbody>
  </table>
</div>

改成额外加表，GSM8K 在 20 倍时最高，继续加表损失仍降，数学成绩却回落。表 9 的无表起点也和表 8 不同，两张表只能各自做组内比较。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按短串在训练中的频度给验证损失分桶。若收益集中在高频段，继续比较相同设备内存和访问带宽下的专家容量。</p>

## 用更苛刻的学习率检查稳定性

第 3 节把确实承担线性映射的矩阵交给 Muon，词嵌入和输出头保留 AdamW，路由器也因早期波动被单独处理。团队在中等规模模型上把学习率推至最优值的四倍，保持恒定以放大尖峰，再通过单变量对照检查残差门控的贡献。压力测试用于暴露不稳定性，不是建议把正式训练学习率提高四倍。

延伸阅读可按信息流顺序看 [Gated DeltaNet]({{ '/blogs/base-model/gated-deltanet/' | relative_url }})、[QSA]({{ '/blogs/base-model/qwen-sparse-attention/' | relative_url }})、[门控残差]({{ '/blogs/base-model/hyper-connections/' | relative_url }}) 和 [条件记忆]({{ '/blogs/base-model/engram/' | relative_url }})，再对照 [Qwen 4]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }}) 的实际配置。

## 相关论文笔记

[Gated Attention]({{ '/blogs/base-model/gated-attention/' | relative_url }}) · [Muon]({{ '/blogs/pre-training/muon/' | relative_url }}) · [Demons in the Detail]({{ '/blogs/base-model/demons-in-the-detail/' | relative_url }}) · [MInference]({{ '/blogs/long-context/minference/' | relative_url }})

同系列阅读 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }})

</div>
