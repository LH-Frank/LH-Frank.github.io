---
layout: page
title: "Qwen3｜推理、直接回答和小模型蒸馏如何共存"
permalink: /technical-reports/qwen3/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2505.09388v1](https://arxiv.org/pdf/2505.09388v1)

<div id="study" class="reading-point"></div>

如果把一条指令从「只给结论」改成「请仔细核算」，模型除了算对，还应决定花多少 token。Qwen3 把这两个要求拆进不同训练阶段。原报告的表 21 和表 22 分别回答两个问题：学生模型该从谁的错误中学习，旗舰模型获得模式控制后保住了多少推理能力。

<div id="mechanism" class="reading-point"></div>

## 改动发生在注意力和专家路由的不同位置

{% include paper-figure.html id="gqa-fig-2" caption="这张图来自 GQA 原论文，展示的是共享键值的通用机制。Qwen3 在点积前还对查询和键做了归一化。" %}

稠密主干延续 GQA、RoPE、SwiGLU 与前置 RMSNorm，去掉 QKV 偏置，并在点积之前归一化 Q 和 K，以抑制注意力分数的尺度漂移。原版 Qwen3 的两款 MoE 每层从 128 个专家选 8 个，没有常驻共享专家。路由均衡损失按全局批量统计，单个样本可以集中使用一组专家。后来的 Next 系列重新引入共享路径，不能把这组数字当成整个家族的固定配置。

## 36T 语料从哪里来

第 3.1 节给出了一条跨代协作路径。Qwen2.5-VL 先把文档识别成文字，Qwen2.5 再修订识别结果。通用、数学和代码模型另行合成教材、问答与代码。多语言标注系统为超过 30T token 标注教育价值和所属领域等属性，再用小型代理模型比较不同配比。相比 DoReMi 等按领域调权的方法，这些标注让同一来源内的两篇文档也能获得不同处理。

这里存在一个值得审计的误差来源。文档中的数字一旦在识别阶段读错，文字润色可能让错误更难被察觉。评估这条生产链时，应额外抽查表格数值、单位和脚注在原图、识别文本、修订文本之间的对应关系。

## 推理能力从预训练中段就开始塑造

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 3.2 节 · 三阶段的训练量、序列长度和重点任务">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2505.09388v1#page=4">第 3.2 节 · 三阶段的训练量、序列长度和重点任务 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">训练量与长度</th><th scope="col">数据变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">通用</th><td>超过 30T，4K</td><td>覆盖 119 种语言及方言</td></tr>
      <tr><th scope="row">推理</th><td>约 5T，4K</td><td>提高 STEM、代码、推理和合成数据比例，加快学习率衰减</td></tr>
      <tr><th scope="row">长上下文</th><td>数千亿 token，32K</td><td>长文本中 75% 在 16K 到 32K，余下在 4K 到 16K</td></tr>
    </tbody>
  </table>
</div>

推理阶段仍是预训练。真正用验证器给回答判分的是后续强化学习。把最终数学成绩都归给 GRPO，会漏掉课程和数据选择的变化。

## 旗舰路线的四步各修什么

{% include paper-figure.html id="qwen3-fig-1" %}

1. **长推理冷启动**。先筛掉难以验证和无需推理就能答对的题，再筛示范回答。目的是让模型先有可继续改进的解题行为。
2. **推理强化学习**。另选 3,995 个题目与验证器组合，用 GRPO 更新。235B-A22B 在报告记录的 170 步中，AIME 2024 从 70.1 到 85.1。这是同一训练过程的变化。
3. **模式融合**。把第二阶段生成并筛选的推理示范与直接回答样本混合做 SFT。用模板区分两种行为，避免短回答的要求被误解为放弃求解。
4. **通用强化学习**。可精确判断的格式交给规则，有参考答案的开放表述交给带参考的评分模型，偏好问题使用学习到的奖励。

<div id="comparison" class="reading-point"></div>

表 22 的 Qwen3-32B 刚完成模式融合时，模型已经可以切换回答方式。再用通用强化学习训练，看看更稳定的切换是否伴随推理分数变化。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 22 · ThinkFollow 检查切换，其他三行取思考模式">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2505.09388v1#page=21">表 22 · ThinkFollow 检查切换，其他三行取思考模式 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">模式融合后</th><th scope="col">通用强化学习后</th><th scope="col">变化</th></tr></thead>
    <tbody>
      <tr><th scope="row">ThinkFollow（内部）</th><td>88.7</td><td>98.9</td><td>+10.2</td></tr>
      <tr><th scope="row">IFEval 严格指令遵循</th><td>78.4</td><td>85.0</td><td>+6.6</td></tr>
      <tr><th scope="row">AIME 2024</th><td>81.9</td><td>81.4</td><td>−0.5</td></tr>
      <tr><th scope="row">LiveCodeBench v5</th><td>67.2</td><td>65.7</td><td>−1.5</td></tr>
    </tbody>
  </table>
</div>

模式遵循改善与部分推理分数回落可以同时发生。没有重复试验区间时，小幅差异不宜解释成稳定退化。

### 模式开关和思考预算有什么区别

第 4.3 节用多轮对话中最后一次出现的模式指令监督切换。直接回答样本保留空的思考区段。预算控制是另一个操作，生成达到阈值时插入结束思考的指令，给模型留下完成最终回答的机会。普通的输出长度上限可能把答案本身也截掉。图 2 展示了 235B-A22B 在四个任务上的预算曲线，超过 32K 后是否继续改善被列为后续研究。

{% include paper-figure.html id="qwen3-fig-2" %}

## 学生路线为什么让学生先写

离线蒸馏让学生学习两种模式的教师回答。在线蒸馏则让学生生成，再让教师在相同前缀下给出下一步分布。学生走到一个教师通常不会写出的中间步骤时，仍然可以获得纠错信号。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 21 · 对照离线与在线蒸馏，取各任务主分数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2505.09388v1#page=21">表 21 · 对照离线与在线蒸馏，取各任务主分数 ↗</a></caption>
    <thead><tr><th scope="col">表 21，Qwen3-8B</th><th scope="col">AIME 2025</th><th scope="col">LiveCodeBench v5</th><th scope="col">表列 GPU 小时</th></tr></thead>
    <tbody>
      <tr><th scope="row">离线蒸馏</th><td>42.8</td><td>42.0</td><td>未列</td></tr>
      <tr><th scope="row">同起点加 RL</th><td>55.5</td><td>52.9</td><td>17,920</td></tr>
      <tr><th scope="row">同起点加在线蒸馏</th><td>65.5</td><td>60.3</td><td>1,800</td></tr>
    </tbody>
  </table>
</div>

这里使用主分数，未把括号内的 pass@64 混入比较。以离线蒸馏为起点，RL 让数学和编程分别多 12.7 和 10.9 分，在线蒸馏分别多 22.7 和 18.3 分。两条追加路线相差 10.0 和 7.4 分，在线蒸馏的表列 GPU 小时约为 RL 的十分之一。共同的离线阶段和强教师已存在，不能据此估算从零训练整个模型家族的成本。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按教师每次打分的成本做盈亏平衡分析。学生数量增多后，教师训练支出的摊销会如何改变两条路线的选择？</p>

对图表问答，我会把测试拆为同一张图上的「只报数」「列出证据再计算」和「中途切换要求」三组。分别记录数字、证据和模式遵循率，才能区分答得简洁与漏算步骤。

## 相关论文笔记

[ViT-22B]({{ '/blogs/base-model/vit-22b/' | relative_url }}) · [Demons in the Detail]({{ '/blogs/base-model/demons-in-the-detail/' | relative_url }}) · [DeepSeekMath]({{ '/blogs/alignment/deepseekmath/' | relative_url }}) · [Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [DeepSeek-R1]({{ '/blogs/alignment/deepseek-r1/' | relative_url }}) · [GQA]({{ '/blogs/base-model/gqa/' | relative_url }}) · [Chinchilla]({{ '/blogs/pre-training/chinchilla/' | relative_url }}) · [GLU Variants]({{ '/blogs/base-model/glu-variants/' | relative_url }}) · [RMSNorm]({{ '/blogs/base-model/rmsnorm/' | relative_url }}) · [DoReMi]({{ '/blogs/pre-training/doremi/' | relative_url }})

同系列阅读 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen3-VL]({{ '/technical-reports/qwen3-vl/' | relative_url }}) · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }}) · [Qwen3-Embedding]({{ '/technical-reports/qwen3-embedding/' | relative_url }})

</div>
