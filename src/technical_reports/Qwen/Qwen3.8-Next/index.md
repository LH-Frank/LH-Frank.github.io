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

Qwen3.8-Flash-Next 把三层 Gated DeltaNet 与一层全局读取交替使用，继续预训练时在全局层引入 QSA。报告列出 125B 主体、每 token 激活约 6B，另有约 51B 的 N-gram 表放在加速器外。理解这个方案要分别考虑检索质量、内存访问和训练稳定性。

## 先对齐检查点，避免混用家族名称

| 官方资料 | 四层一组的组成 | 路由设置 |
| --- | --- | --- |
| [Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | 三层 GDN 加一层门控注意力，共 12 组 | 512 选 10，另加一个共享专家 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 相同交替方式，共 10 组 | 256 选 8，另加一个共享专家 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 相同交替方式，共 10 组 | 256 选 8，另加一个共享专家 |

前三份是模型卡。层布局相同不代表数据和训练方法相同。下面的实验来自 3.8-Next 技术报告，不能反推上述检查点的性能。

## 为什么留下全局读取，又把它稀疏化

固定大小的状态适合连续汇总，精确找回一个早期数字仍需要直接访问旧位置。表 1 中 GDN 混合方案在九项中八项超过全注意力基线。下一步用全注意力分布教索引器挑块，再切换到稀疏训练，使模型适应只读候选的条件。

表 3 的八线索 MRCR 在 128K 从 97.14 降到 95.98，在 1M 从 20.71 升到 26.44。长端相对改进与绝对准确率偏低同时成立。表 4 另测四步推测解码，平均接受长度为 4.06 和 4.07。这个对照检验复用索引是否伤害草稿接受，单靠它算不出端到端加速。

## 更低的损失为什么没换来更高的分数

表 8 固定总参数量，增加查表容量时相应减少专家。N-gram 占比从零到 25%，损失由 1.202 降至 1.197，MMLU 从 68.25 到 67.71，GSM8K 从 74.79 到 73.65。这组对照在问有限容量应该放在哪里。表 9 允许总参数增长，回答的是额外加表值不值得。两种预算下结论不能互换。

## 用更苛刻的学习率检查稳定性

第 3 节把确实承担线性映射的矩阵交给 Muon，词嵌入和输出头保留 AdamW，路由器也因早期波动被单独处理。团队在中等规模模型上把学习率推至最优值的四倍，保持恒定以放大尖峰，再通过单变量对照检查残差门控的贡献。压力测试用于暴露不稳定性，不是建议把正式训练学习率提高四倍。

延伸阅读可按信息流顺序看 [Gated DeltaNet]({{ '/blogs/base-model/gated-deltanet/' | relative_url }})、[QSA]({{ '/blogs/base-model/qwen-sparse-attention/' | relative_url }})、[门控残差]({{ '/blogs/base-model/hyper-connections/' | relative_url }}) 和 [条件记忆]({{ '/blogs/base-model/engram/' | relative_url }})，再对照 [Qwen 4]({{ '/technical-reports/qwen4-35b-a3b/' | relative_url }}) 的实际配置。

## 相关论文笔记

[Gated Attention]({{ '/blogs/base-model/gated-attention/' | relative_url }}) · [Muon]({{ '/blogs/pre-training/muon/' | relative_url }}) · [Demons in the Detail]({{ '/blogs/base-model/demons-in-the-detail/' | relative_url }}) · [MInference]({{ '/blogs/long-context/minference/' | relative_url }})

同系列阅读 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }})

</div>
