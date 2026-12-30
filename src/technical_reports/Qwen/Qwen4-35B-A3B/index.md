---
layout: page
title: "Qwen4-35B-A3B 如何在百万 token 中寻找证据？"
permalink: /technical-reports/qwen4-35b-a3b/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · 技术解读

<div id="study" class="reading-point"></div>

假设一份年报在第 8 页定义了「调整后收入」，第 80 页给出了季度柱状图，附录又列出一组未经调整的数据。问第二季度环比增长多少，模型即使读对每根柱子的高度，也可能因选错统计口径而算错。**百万 token 窗口解决了材料能否一起输入的问题，跨页问答还要看模型能否同时取回定义和数值。**

本文聚焦开放权重的 Qwen4-35B-A3B。依据是 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 和 [Hugging Face 架构解析](https://huggingface.co/blog/qwen4)。截至撰写日，未查到可核验的独立官方技术报告。下文的成本估算和实验设计是本文分析，结论仅适用于这个检查点。

<div id="mechanism" class="reading-point"></div>

## 一次查询怎样回看历史

40 层解码器重复十次相同的四层结构。前三层用 Gated DeltaNet 更新固定大小的状态，第四层用 Qwen Sparse Attention（QSA）回看具体位置。每层的注意力模块后都接一个混合专家模块。两条信息路径的区别在于，前者可以沿序列传递摘要，后者保留了直接读取早期细节的机会。

{% include paper-figure.html id="qwen3-8-next-fig-2" caption="图取自模型卡引用的 Qwen3.8-Flash-Next 报告。用它看 Gated DeltaNet 内部的状态更新，Qwen4 的层数和参数按本代模型卡单独读取。" %}

按 [Hugging Face 对索引器的说明](https://huggingface.co/blog/qwen4)，QSA 先把相邻的四个 token 分成一组，用平均键向量代表整组。每次查询最多选中 512 组，再对组内各个 token 做注意力计算。末尾尚未成组的最多三个 token 另计。

{% include paper-figure.html id="qwen3-8-next-fig-3" caption="这是前代技术报告中 QSA 的索引与掩码示意。分组后的粗筛和组内读取有两种粒度，Qwen4 的具体预算以下文列出的四个一组、最多 512 组为准。" %}

在完整的 1,048,576 token 窗口里，共有 262,144 组。一次查询最多选出其中的 1/512，精读 2,048 个位置，约占历史的 **0.195%**。这个比例描述单层单次查询。不同层可以选中不同位置，之前的计算也已经把部分信息写进了状态，因此不能用它推算整篇文档的信息保留率。

分组带来一个可以验证的风险。假如决定口径的关键词只占组内一个位置，另外三个位置都是无关内容，平均后的键可能削弱匹配信号。后续层能否补回这条线索，取决于其他信息路径。仅凭架构图无法判断这种情况出现的频率。

## 精读 2,048 个位置，要存多少历史？

可以用[模型卡中的注意力配置](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)做一笔估算。假设单条序列、十层 QSA 都完整保留历史 K 和 V，每层有两个 KV 头，每头 256 维，按 BF16 每个元素两字节计算。

| 序列长度 | 十层 QSA 的 K/V 合计 |
| ---: | ---: |
| 32,768 | 640 MiB |
| 131,072 | 2.5 GiB |
| 1,048,576 | 20 GiB |

每增加一个 token，缓存增加 10 × 2（K 和 V）× 2（头）× 256 × 2 字节，即 20 KiB。表中只计算这部分数据，未计索引键、线性注意力状态、模型权重和运行时工作区。量化、卸载及缓存布局都会改变实际显存占用。

这个估算解释了为什么不能把 1/512 换算成 512 倍加速。选组之前仍要处理索引，选组之后还要从分散的位置读取数据。评估部署收益时，应该分别测量长文档预填充耗时、逐 token 解码延迟和峰值显存。

## 35B、A3B 和额外的查找表

官方模型卡按约 35B 主体、3B 激活参数、另加 20B N-gram 嵌入和 2B 多 token 预测模块列示。Hugging Face 给出的激活量约为 3.8B，嵌入表约为 20.5B。两份资料的激活量口径存在差异，未见逐项对账。估算部署容量时应以实际加载的权重为准。

这里有两种不同的稀疏访问方式。

* **专家路由**根据当前表示从 256 个路由专家中选八个，另有一个共享专家参与计算。每步只执行部分专家，下一步仍可能用到其他专家，因此设备容量规划要考虑未激活的权重。
* **N-gram 查表**在第二层用相邻两个或三个 token 的组合分别查八行，共取十六行，再通过门控融入残差流。以 BF16 存储，20.5B 参数约占 41 GB。若将表放在主存，设备端节省的容量需要结合实际传输延迟来评估。

查表适合表达局部组合，例如反复出现的短语。即便模型熟悉「调整后收入」的写法，也仍需根据当前文档确定调整项。要证明查表改善了跨页推理，还需要控制训练数据和计算预算的消融实验。

<div id="comparison" class="reading-point"></div>

## 如何把找错证据和算错答案分开

[官方评测说明](https://huggingface.co/Qwen/Qwen4-35B-A3B#benchmark-results)披露，ChartoGraphy 使用了 min_pixels = 4096 × 32 × 32，即 4,194,304 像素。比较图表成绩时，图像预处理会影响小字和刻度的可辨性。单个总分很难区分视觉识别、证据选择和算术各自的贡献。

{% include paper-figure.html id="qwen4-35b-a3b-scores" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="Qwen4 官方模型卡 · 图表与视频两项按原图标值摘录">
  <table>
    <caption class="evidence-note"><a href="https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png">Qwen4 官方模型卡 · 图表与视频两项按原图标值摘录 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">3.8 Flash-Next</th><th scope="col">3.8 27B</th><th scope="col">4 35B-A3B</th></tr></thead>
    <tbody>
      <tr><th scope="row">Chartography</th><td>24.6</td><td>27.8</td><td>27.8</td></tr>
      <tr><th scope="row">VideoIndex</th><td>51.4</td><td>51.9</td><td>52.9</td></tr>
    </tbody>
  </table>
</div>

以同系 Flash-Next 和 27B 分别为基线。图表理解比前者高 3.2 分，与后者持平。视频索引则各多 1.5 和 1.0 分。三列是完整模型，无法凭差值归因于 QSA。图上不同纵轴的柱高也不能跨任务比较。

<div id="open-question" class="reading-point"></div>

以上述年报为例，构造一道可核验的题。调整后收入从 80 增至 100，未经调整收入从 100 增至 110。正确答案为 25%，若回答 10%，优先检查模型引用了哪张图。要求模型同时输出页码、系列名、两个原始值和增长率，避免只凭最终数字猜测错误原因。

| 配对实验 | 只改变的条件 | 重点观察 |
| --- | --- | --- |
| 原图与人工转录表 | 数值的呈现方式 | 转录后原始值准确率是否提高 |
| 定义紧邻图表与相隔多页 | 定义所在位置，总长度固定 | 两处证据同时命中的比例 |
| 无关附录与同名异口径附录 | 等长干扰材料的内容 | 误选另一口径的比例 |
| 自行取数与直接给定正确数值 | 是否提供计算所需的两个数 | 取数正确后仍算错的比例 |

每组使用同一批问题，固定推理档位、生成上限与图像处理配置，按文档汇总配对差异，避免把同一张图衍生的多个问题当成独立样本。若拉远定义后证据命中率下降，而给定数值时计算仍然稳定，就有理由优先检查跨页证据选择。要进一步归因到 QSA，还需记录各层选中的位置，并测试强制纳入证据组能否恢复答案。

这是一套待执行的实验。对于长文档图表问答，我会优先报告**两处证据同时命中率随距离变化的曲线**，再把它与相同长度下的延迟和显存曲线放在一起。这样才能判断，为一份年报保留更多上下文，究竟在什么范围内能换来更可靠的答案。

固定视频时长与目标帧数，把唯一证据换成分散在多个镜头的线索。若差距只在多镜头出现，需进一步检查跨块读取。

## 架构论文导读

2026 年 12 月 30 日核对了[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)和 [Qwen4 仓库内的技术报告原件](https://github.com/QwenLM/Qwen4/blob/4f58f4ddd855bedaf7eadcd53bbbb1b3362cecff/tech_report.pdf)。文件名是 `tech_report.pdf`，首页日期为 2026 年 8 月 26 日，题名为 *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*。它给出的消融属于前代。本次仍未查到独立的 Qwen4-35B-A3B 技术报告。

关于这个检查点怎样使用视觉示例，NAVER 在 [HyperCLOVA X Omni 报告表 18](https://arxiv.org/pdf/2612.43893v1#page=57)中把同样两例的 VL-ICL 输入从一条消息改为多轮问答，Qwen4 得分从 45.1 到 69.2。运行图表问答对照时，除了固定图片，还要[固定示例如何分轮](/blogs/pre-training/in-context-bundles/)。这是外部评测，无法据此推断 Qwen4 的训练配方。

另有 Valendra Tech 团队的 [SherryOmni 语音接口实验](/blogs/multimodal/sherryomni/)，用此前适配过的 Qwen4 接收连续语音。该实验能说明帧配对、投影与输入顺序的作用，不能据此推断官方基座原生采用了相同的语音模块。

跨代对照可从 [Qwen2 的 KV 缓存]({{ '/technical-reports/qwen2/' | relative_url }})、[Qwen2.5-1M 的稀疏预填充]({{ '/technical-reports/qwen2-5-1m/' | relative_url }}) 和 [Qwen3.8-Next 的注意力消融]({{ '/technical-reports/qwen3-8-next/' | relative_url }}) 读起。图表问答的视觉侧证据见 [Qwen3-VL 的 DeepStack 实验]({{ '/technical-reports/qwen3-vl/' | relative_url }})。

模型卡引用的 [Qwen3.8-Next 技术报告](https://arxiv.org/abs/2608.30320) 提供了 QSA、门控残差和 N-gram 嵌入的消融实验。以下文章将前代实验与相关论文放在一起阅读。NSA、Engram、Hyper-Connections 等用于比较设计思路，不能据此认定 Qwen 4 直接复用了这些实现。

- [Gated DeltaNet 如何改写一条记忆，又保留其他线索？]({{ '/blogs/base-model/gated-deltanet/' | relative_url }})
- [Qwen Sparse Attention 怎样学会挑出关键片段？]({{ '/blogs/base-model/qwen-sparse-attention/' | relative_url }})
- [Native Sparse Attention 为什么要成块读取？]({{ '/blogs/base-model/native-sparse-attention/' | relative_url }})
- [DeepSeekMoE 为什么要让部分专家始终工作？]({{ '/blogs/base-model/deepseek-moe/' | relative_url }})
- [Engram 与 N-gram 嵌入，哪些知识值得查表？]({{ '/blogs/base-model/engram/' | relative_url }})
- [从 Hyper-Connections 到门控残差，四条流如何共享一次计算？]({{ '/blogs/base-model/hyper-connections/' | relative_url }})
- [多 token 预测为什么可能学得更好，却未必生成得更快？]({{ '/blogs/base-model/multi-token-prediction/' | relative_url }})

</div>
