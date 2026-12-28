---
layout: post
title: "Qwen Sparse Attention 怎样学会挑出关键片段？"
date: 2026-12-13 00:00:00 +0800
topic: Base Model
lang: zh-CN
description: "从索引蒸馏到百万长度检索，解读 Qwen3.8-Next 报告中的 QSA 对照实验。"
permalink: /blogs/base-model/qwen-sparse-attention/
---

<div id="study" class="reading-point"></div>

## 选择器如何知道自己漏了什么

假设一整页只有一个负号能改变答案。稀疏注意力若一开始就跳过它，主模型只能根据可见片段预测。即便最后答错，损失也很难直接告诉选择器究竟漏掉了哪一块。选择器在训练初期需要一个能看到完整历史的参照。

[Qwen3.8-Next 技术报告](https://arxiv.org/abs/2608.30320) 描述了在 256K 继续预训练阶段引入 QSA 的过程。先从全注意力分布蒸馏出块级选择器，再切到稀疏训练。前者让选择器在真正删减上下文之前学习排序，后者让主干适应受限的读取范围。

<div id="mechanism" class="reading-point"></div>

## 对键取平均，对教师信号取最大值

{% include paper-figure.html id="qwen3-8-next-fig-3" %}

索引端需要把一块里的多个键压成一个便于比较的向量。报告先求均值再施加位置编码，避免直接混合不同旋转相位。监督端则从教师对单个位置分配的注意力中取块内最大值。两个操作的对象和目的不同。

举例说，某块内四个位置的教师权重为 0、0、0、0.16，另一块全是 0.05。均值会把第二块排在前面，最大值则保住第一块的突出位置。代价是分散在多处的弱证据可能被低估。教师注意力本身也只是代理目标，最终还要靠任务表现检验。

{% include paper-figure.html id="qwen3-8-next-fig-5" %}

图 5 左侧把微块从 16 缩到 4，RULER 得分回到全注意力基线附近。右侧同样的索引头数在稀疏训练后得分更高。单靠教师权重拟合，还没检验主干能否适应实际丢掉的上下文。

**训练和推理分别知道什么。** 有完整教师分布时，可以检查某个块中是否有一个特别重要的位置。部署时索引器先看压缩后的键，尚未读到每个位置的真实注意力。即便教师的块排序完美，低成本索引仍要学会预测它。应把教师排序、索引命中和最终答案三处误差分开记录。

<div id="comparison" class="reading-point"></div>

## 为什么要把检索成绩按长度拆开

[原报告表 3](https://arxiv.org/html/2608.30320v1) 在 8-needle MRCR 上给出以下结果。实验模型为 Qwen3.8-Flash-Next。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 按相同检索长度比较全注意力和 QSA">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2608.30320v1#page=8">表 3 · 按相同检索长度比较全注意力和 QSA ↗</a></caption>
    <thead><tr><th scope="col">长度</th><th scope="col">全注意力</th><th scope="col">QSA</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">128K</th><td>97.14</td><td>95.98</td><td>−1.16</td></tr>
      <tr><th scope="row">256K</th><td>94.20</td><td>93.00</td><td>−1.20</td></tr>
      <tr><th scope="row">512K</th><td>30.66</td><td>40.53</td><td>+9.87</td></tr>
      <tr><th scope="row">1M</th><td>20.71</td><td>26.44</td><td>+5.73</td></tr>
    </tbody>
  </table>
</div>

256K 延长至 512K，全注意力下降 63.54 分，QSA 下降 52.47 分。相对差距从 −1.20 变为 +9.87，改变了 11.07 分。两套模型都在丢失证据，只是退化速度不同。

仅报均值会掩盖短端下降和长端提升。即使在 1M 上超过全注意力，26.44 的绝对成绩也提示多条相似线索仍然很难区分。同表中 RULER 在 512K 至 1M 区间的 QSA 得分为 93.00，任务和长度汇总方式都不同，不能拿这个数字替代 1M 的多线索检索成绩。

### 索引加速能否换成完整请求的加速

{% include paper-figure.html id="qwen3-8-next-fig-6" %}

图 6 在 1M 位置报告索引器预填充和解码分别加速 3.8 倍、4.4 倍，比较的是压缩比 4 与 1。下排用 GQA 作参照，注意力核对应 7.6 倍和 4.9 倍。输入块大小与解码批量都给定，还未计入前馈和调度，服务延迟要另测。

### 长上下文获益是否牺牲了常规任务

同一份报告表 2 比较全注意力和 QSA 在八项常规能力测试上的表现。MATH、GSM8K 考不同难度的数学推理，MMMLU 侧重多语种知识，EvalPlus 用额外测试检查代码。下面摘取四项，平均值仍沿用全部八项。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Qwen3.8-Flash-Next 表 2 · 任务分数 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2608.30320v1#page=8">Qwen3.8-Flash-Next 表 2 · 任务分数 ↑ ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">MATH</th><th scope="col">GSM8K</th><th scope="col">MMMLU</th><th scope="col">EvalPlus</th><th scope="col">均分</th></tr></thead>
    <tbody>
      <tr><th scope="row">全注意力</th><td>69.8</td><td>91.0</td><td>81.8</td><td>70.8</td><td>75.9</td></tr>
      <tr><th scope="row">QSA</th><td>71.6</td><td>92.2</td><td>81.1</td><td>72.3</td><td>76.8</td></tr>
    </tbody>
  </table>
</div>

八项平均高 0.9 分，MMMLU 低 0.7 分。平均没有显示整体性退化，不能保证每个语种都不受影响。若要把这 0.7 分归因于压缩索引，应按语种与输入长度配对，并检验恢复密集注意力后同一道题能否改对。

<div id="open-question" class="reading-point"></div>

## 如何检验 Qwen 4 上的证据遗漏（未执行）

[Qwen 4 的 QSA](https://huggingface.co/blog/qwen4) 每组四个位置，最多选 512 组。保持文本与答案不变，用等长的前后填充调整关键短语相对分组边界的位置。记录逐层入选率，再强制纳入遗漏的证据块并移除等量低分块。若答案恢复，就比单看注意力热图更能支持选块错误的解释。

保留相同的八段目标，分别追加无关填充与近似重复请求。只有后者使稀疏优势扩大，才更支持抗干扰解释。

---

[论文原文](https://arxiv.org/pdf/2608.30320) · [Qwen 4 技术解读]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }})

延伸阅读 · [Native Sparse Attention 为什么要成块读取？]({{ '/blogs/base-model/native-sparse-attention/' | relative_url }})
