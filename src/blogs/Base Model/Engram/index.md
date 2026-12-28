---
layout: post
title: "Engram 与 N-gram 嵌入，哪些知识值得查表？"
date: 2026-12-13 00:00:00 +0800
topic: Base Model
lang: zh-CN
description: "从固定参数预算和插入层位置两组实验，理解局部记忆能替主干省下什么。"
permalink: /blogs/base-model/engram/
---

<div id="study" class="reading-point"></div>

## 识别术语与判断口径

读到「归属于母公司股东的净利润」，模型需要识别这个反复出现的术语，也要判断本题究竟问本期值还是上年同期值。前者有稳定的局部模式，后者依赖文档上下文。如果两件事都靠多层网络逐步合成，早期层可能反复花费计算重建熟悉的短语。

<div id="mechanism" class="reading-point"></div>

## 从短串地址到上下文门控

{% include paper-figure.html id="engram-fig-1" %}

[Engram](https://arxiv.org/abs/2601.07372) 尝试用近期 token 的组合生成地址，从表中读出向量，再由上下文控制注入强度。哈希可以压低存储开销，也会产生冲突。门控让模型有机会压低不适用的候选。查到的是训练得到的向量，无法据此追溯一条事实的出处。

**寻址。** 长度不同的短串分别映射到多张表，拼接得到记忆向量。同一术语被切成不同 token 时，地址也会变。

**读取。** 检索向量提供键和值，当前隐藏状态与键的匹配程度控制写入强度。两次出现相同文字，门值可以不同。

**与主干合并。** 局部因果卷积在邻近位置之间传递检索结果，再通过残差写回。即使查表命中，年份和口径仍要由上下文判断。

**把查表移到主机。** 地址只取决于已经可见的词元，早于深层表示就能计算。论文因此在第一块计算时异步预取后面会用到的向量。要隐藏通信时间，关键是向量能否在需要注入前到达。刚开始处理一段短输入时，留给预取的计算时间可能与长批量不同。

<div id="comparison" class="reading-point"></div>

## 固定总预算，才能问该把参数放在哪里

直接给 MoE 增加一张大表，即使分数上升，仍然无法判断同样数量的参数放进专家会不会更好。Engram 作者在固定预算下调整计算与查表的分配，观察到损失随分配比例呈 U 形。记忆太少，主干仍需承担局部模式重建。记忆太多，留给上下文变换的容量又会收缩。曲线支持在所测条件下寻找中间点，具体比例还依赖模型和语料。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 26.7B 总参数、3.8B 激活参数，部分专家换成查表容量">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.07372v2#page=9">表 1 · 26.7B 总参数、3.8B 激活参数，部分专家换成查表容量 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">指标</th><th scope="col">MoE 27B</th><th scope="col">Engram 27B</th></tr></thead>
    <tbody>
      <tr><th scope="row">Pile</th><td>预测损失 ↓</td><td>1.960</td><td>1.950</td></tr>
      <tr><th scope="row">MMLU</th><td>5-shot 准确率 ↑</td><td>57.4%</td><td>60.4%</td></tr>
      <tr><th scope="row">TriviaQA</th><td>5-shot 完全匹配 ↑</td><td>48.8%</td><td>50.7%</td></tr>
      <tr><th scope="row">PopQA</th><td>15-shot 完全匹配 ↑</td><td>19.2%</td><td>19.4%</td></tr>
    </tbody>
  </table>
</div>

TriviaQA 完全匹配率多 1.9 个百分点，PopQA 只多 0.2。多学科选择题 MMLU 的增益反而达到 3.0 个百分点。题型、示例数和评分规则不同，单凭这组结果很难把查表的作用概括成记住了更多事实。

### 100B 个参数放进主存，等待数据会损失多少吞吐

表 4 在 H800 上处理 512 条序列，长度从 100 到 1,024 均匀采样。对同一底座比较不带 Engram 与把 100B 参数表完全放在 CPU 侧的配置，按每秒处理词元数衡量吞吐。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · 端到端吞吐，降幅按各自基线计算">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2601.07372v2#page=18">表 4 · 端到端吞吐，降幅按各自基线计算 ↗</a></caption>
    <thead><tr><th scope="col">稠密基座</th><th scope="col">原模型（词元/秒）↑</th><th scope="col">主存查表（词元/秒）↑</th><th scope="col">降幅</th></tr></thead>
    <tbody>
      <tr><th scope="row">4B</th><td>9,031.62</td><td>8,858.28</td><td>1.92%</td></tr>
      <tr><th scope="row">8B</th><td>6,315.52</td><td>6,140.02</td><td>2.78%</td></tr>
    </tbody>
  </table>
</div>

两种底座都少了约 175 词元/秒，基数较小的 8B 相对降幅更大。对照同时引入了记忆模块和传输，若要量出异步预取隐藏了多少时间，还需要同一带表模型的同步读取版本。这里的平均吞吐也没有给出单请求首词延迟。

## 为什么 Qwen 关注第二层

[Qwen3.8-Next 报告](https://arxiv.org/html/2608.30320v1) 表 7 固定各候选位置的 N-gram 参数量，比较插入层。第一层与第二层的训练损失同为 1.541，任务均分分别为 47.30 和 47.94。第二层的 GSM8K 分数却从第一层的 65.73 降至 64.00。选择第二层有平均成绩依据，逐项任务仍有取舍。

[Qwen 4 的 PLE](https://huggingface.co/blog/qwen4) 在第二层分别用二元组和三元组各查八行。把 Engram 作为理解条件记忆的参照很有用，但两篇资料没有证明它们共享全部哈希和融合细节。

<div id="open-question" class="reading-point"></div>

## 可追加的实验（未执行）

成对保留原术语与语义等价的改写，另设术语相同而年份或口径发生变化的样本。比较有无查表模块时两类样本的差值。若收益只集中在固定措辞上，便需谨慎解释通用推理分数的提升。

再将改写分成常用短语、罕见同义词和跨句指代，分别记录检索地址碰撞、门值和最终答案。地址变了但门控和结果不变时，主干可能已补上丢失的信息。

---

[论文原文](https://arxiv.org/pdf/2601.07372) · [Qwen 4 技术解读]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }})

延伸阅读 · [DeepSeekMoE 为什么要让部分专家始终工作？]({{ '/blogs/base-model/deepseek-moe/' | relative_url }})
