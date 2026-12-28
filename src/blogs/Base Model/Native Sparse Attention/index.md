---
layout: post
title: "Native Sparse Attention 为什么要成块读取？"
date: 2026-12-13 00:00:00 +0800
topic: Base Model
lang: zh-CN
description: "稀疏率相同，访存成本可能相差很大。理解压缩、选择与局部窗口各自保留了什么。"
permalink: /blogs/base-model/native-sparse-attention/
---

<div id="study" class="reading-point"></div>

## 算得少，为什么还可能跑得慢

从十万个位置取一千个 token，连续读取若干块和随机读取一千个地址，参与点积的 token 数可以一样。后者需要更多离散寻址。若不同查询头还要分别搬运相同的键值，节省的计算很容易被内存访问抵消。

另一个问题出现在训练阶段。若模型训练时能看完整历史，部署时突然只让它看选中的片段，它从未练习过在遗漏信息时做判断。选择器本身也缺少随主任务优化的机会。

<div id="mechanism" class="reading-point"></div>

## NSA 的三种读取方式

{% include paper-figure.html id="native-sparse-attention-fig-2" %}

[Native Sparse Attention](https://arxiv.org/abs/2502.11089) 把读取分成三条路径。压缩路径用较少的表示覆盖远处历史，选择路径依据粗粒度信号取回重要块内的原始细节，滑动窗口保留最近的连续上下文。门控让当前查询决定各路径的贡献。

以代码补全为例，压缩表示可以提示前文定义了一个函数，精确的参数顺序要回到函数签名，而光标前尚未闭合的括号更适合就近读取。按块选择也让一组共享 KV 的查询头复用读取的数据。

若一个压缩块中有 64 个位置，只有一个位置承载关键数值，其余位置几乎无关，按均值汇总的粗筛分数可能比另一块 64 个弱相关词还低。查询预算只够精读一块时，第二步再精确也读不到被漏掉的数值。要诊断这种失败，先检查包含答案的块有没有被选中，再在强制放回该块的条件下测一次答题质量。

<div id="comparison" class="reading-point"></div>

## 为什么需要两套实验

论文一方面比较预训练后的通用能力、长上下文和推理任务，另一方面分开测前向、反向和解码。前一组检验稀疏化是否丢失了任务需要的信息。后一组回答训练时算梯度、推理时逐步读缓存是否真的更快。只看解码吞吐，无法证明从头训练也能省下时间。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 原表比例，数学看准确率，两项代码看 pass@1，均越高越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.11089v2#page=10">表 1 · 原表比例，数学看准确率，两项代码看 pass@1，均越高越好 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">全注意力</th><th scope="col">NSA</th><th scope="col">差值</th></tr></thead>
    <tbody>
      <tr><th scope="row">GSM8K</th><td>0.486</td><td>0.520</td><td>+0.034</td></tr>
      <tr><th scope="row">MBPP</th><td>0.482</td><td>0.466</td><td>−0.016</td></tr>
      <tr><th scope="row">HumanEval</th><td>0.335</td><td>0.348</td><td>+0.013</td></tr>
      <tr><th scope="row">九项均分</th><td>0.443</td><td>0.456</td><td>+0.013</td></tr>
    </tbody>
  </table>
</div>

全注意力允许访问所有历史，可作为密集读取的参照。两项代码测试同样用单元测试判定一次生成能否通过，变化却一负一正。均分提高 0.013，仍无法说明精读分支能覆盖所有必要细节。

### 解码时少读多少，能省多少时间

表 4 固定一次解码注意力操作，把实际需要读取的内容折算成等价词元数。全注意力按完整历史计，稀疏版本合并各路径的读取量。最后一列是原文在访存受限时估计的加速比。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 每次解码注意力的等价读取量，末列为预期值">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2502.11089v2#page=14">表 4 · 每次解码注意力的等价读取量，末列为预期值 ↗</a></caption>
    <thead><tr><th scope="col">历史长度</th><th scope="col">全注意力</th><th scope="col">NSA</th><th scope="col">预计加速</th></tr></thead>
    <tbody>
      <tr><th scope="row">8,192</th><td>8,192</td><td>2,048</td><td>4.0×</td></tr>
      <tr><th scope="row">16,384</th><td>16,384</td><td>2,560</td><td>6.4×</td></tr>
      <tr><th scope="row">32,768</th><td>32,768</td><td>3,584</td><td>9.1×</td></tr>
      <tr><th scope="row">65,536</th><td>65,536</td><td>5,632</td><td>11.6×</td></tr>
    </tbody>
  </table>
</div>

历史长度扩大八倍，NSA 读取量扩大 2.75 倍。即便最后一档真的把注意力耗时缩到 1/11.6，若它只占请求耗时的一半，其余部分不变，整次请求也只快约 1 ÷ (0.5 + 0.5/11.6) = 1.84 倍。这里的占比是假设，用来说明为什么要测完整请求。

[Qwen 4 的 QSA](https://huggingface.co/blog/qwen4) 同样先选块再读取细节，但其索引器对四个位置的键求均值。NSA 的三条路径不能直接画进 QSA 的结构图。两者值得比较的是如何让廉价的粗筛保住昂贵的精读机会。

<div id="open-question" class="reading-point"></div>

## 可追加的实验（未执行）

固定文档长度和精读 token 总数，把块长从 4 提到 16，同时把可选块数减为四分之一。分别放入一处连续证据和多处相距很远的短证据。同步记录证据覆盖率、实际读取字节和延迟。大块若只在连续证据上占优，就能解释为什么单看吞吐会选错块长。

单独屏蔽相邻窗口，再把相同预算补给选块路径。如果短依赖语法错误增加，局部窗口提供的可能是可靠性。

---

[论文原文](https://arxiv.org/pdf/2502.11089) · [Qwen 4 技术解读]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }})

延伸阅读 · [Qwen Sparse Attention 怎样学会挑出关键片段？]({{ '/blogs/base-model/qwen-sparse-attention/' | relative_url }})
