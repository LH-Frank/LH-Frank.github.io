---
layout: post
title: "DPO｜不用单独训练奖励模型，偏好信号从哪里来？"
description: "将一个最小回答对代入目标函数，比较 Qwen2 的在线配对与 Qwen2.5 的离线验证。"
topic: Alignment
lang: zh-CN
date: 2026-12-13 00:00:00 +0800
permalink: /blogs/alignment/direct-preference-optimization/
---

## 同一句话的两个版本

问题要求只输出数字，回答甲为「25%」，乙为「根据计算结果可以得知，答案为 25%」。两者都算对了，甲更符合格式。只拿甲做监督，模型不知道乙输在什么地方。偏好对至少告诉模型，这两份候选之间应该拉开方向明确的差距。

DPO 为每个回答计算当前策略相对参考策略的对数概率变化，再比较甲乙的变化。设甲的相对概率变成参考策略的两倍，乙降为一半，偏好间隔就是 log 4。乘上温度系数后送入 sigmoid，用二分类损失鼓励正例领先。这个目标允许甲乙的绝对概率都下降，只要相对间隔改善，因此审查训练时还要看正例本身的概率。

## 为什么原论文比较奖励与偏离程度

从带 KL 约束的奖励最大化可以得到策略概率比与隐式奖励的关系。对同一问题比较两份回答时，与回答无关的归一化项抵消。原文图 2 在可测奖励的设置下绘制奖励与相对参考策略 KL 的关系。若允许一种方法离起点更远，单比奖励无法说明哪一种更新更有效。摘要任务再用偏好胜率检验开放表达。

## 在线采样与 DPO 可以共存

Qwen2 先用固定偏好对，再用当前模型生成候选，让奖励模型排序后继续做 DPO。Qwen2.5 离线阶段用执行结果和答案匹配构造偏好对。Qwen2.5-Omni 则把候选换成语音，用词错误率和停顿辅助排序。DPO 省去了在目标函数内部单独拟合显式奖励的必要，外部创建标签仍可能需要模型或人工判断。

---

论文原文 · [arXiv 2305.18290v3](https://arxiv.org/pdf/2305.18290v3)

相关报告 · [Qwen2]({{ '/technical-reports/qwen2/' | relative_url }}) · [Qwen2.5]({{ '/technical-reports/qwen2-5/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }}) · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen2.5-1M]({{ '/technical-reports/qwen2-5-1m/' | relative_url }}) · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }})
