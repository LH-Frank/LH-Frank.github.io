---
layout: post
title: "技术报告 Agents|Behind MiniMax M4’s RL and MOPD: Simple but Effective Algorithms at 3T Scale"
archive_title: "M4 的轮次惩罚｜每轮多写，为什么总量反而下降"
description: "用同一请求下的两条成功轨迹推算奖励，再对照 DeepSWE 上两个工具环境的长度与通过率。"
topic: Agents
lang: zh-CN
date: 2026-12-17 00:00:00 +0800
permalink: /blogs/agents/joint-length-turn-penalties/
---

MiniMax · 2026-12-16 · [官方后训练补充文章](https://www.minimax.io/blog/m4-rl-mopd) · [M4 技术报告解读](/technical-reports/minimax-m4/) · Joint Reasoning-Length and Turn Penalties

## Summary

一次修复，智能体可以先读完错误信息再一起改完，也可以每改一行就跑一次测试。只对思考长度收费，第二种做法可能占便宜。MiniMax 给推理 token 和交互轮次分别计费以后，训练末段每轮回答变长，整条轨迹的回复 token 反而比只限制推理长度少了约 20%。

## 领域问题

一次工具调用会让程序运行、环境返回结果，模型再读入增长的历史。假设两条轨迹都生成了三千个 token，其中一条多跑六次测试。即使每次测试只等五秒，它也多了半分钟的串行等待。单看生成长度，预算完全相同。

M4 提供五档推理强度，从 low 到 max。若让不同档位共用同一条固定的字数线，高档位用来检查边界条件的推理也会受罚。另一方面，同一档位中，改一处文案和定位跨文件错误需要的步骤也不同。

<div id="study" class="reading-point"></div>

## 研究动机

作者先试过只惩罚推理长度。观察到的变化主要发生在每轮内部，模型少想一些就尝试一个动作，交互次数变化很小。这个结果给出了一个可检验的预测。若把轮次也纳入奖励，模型可能愿意在一次操作前多算几步，从而减少整段交互。

要验证这个预测，至少要一起记录思考长度、全部回复长度、轮数和任务通过率。思考只是回复的一部分，工具调用参数与提交的修改也需要生成。把思考缩短一半，账单未必减少一半。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="minimax-m4-eq-28-29" %}

M4 把同一个请求、同一个推理档位下的轨迹分为一组，分别取推理长度和轮数的低分位数作为基线。超过基线的部分才会被扣分。先用各自的参考尺度归一化，再给轮数设一个相对权重。两项相加后，乘以随推理档位升高而降低的系数，最后限制最大扣分。

举个演算例子。假定两条轨迹都修好了同一个问题。设组内长度基线为 2,000，轮次基线为 5，分别每多 1,000 个推理 token、每多 3 轮扣 0.1 分，总扣分上限为 0.3。这里的基线来自假想的完整组，表中只列两条，参数也只为说明计算。

| 成功轨迹 | 推理 token | 轮数 | 只扣长度 | 两项合计扣分 |
| --- | ---: | ---: | ---: | ---: |
| 逐个试改 | 2,400 | 12 | 0.040 | 0.273 |
| 集中修改 | 3,600 | 6 | 0.160 | 0.193 |

第一条长度只超出 400，却多出 7 轮。加上轮次后，两条轨迹的奖励顺序发生翻转。上限还有一个作用。若基础奖励只有成功 1 分、失败 0 分，只有这项额外扣分时，最慢的成功仍至少有 0.7 分。换成分差只有 0.1 的连续质量评分，同样的上限就可能改变质量排序。

<div id="comparison" class="reading-point"></div>

## 实验分析

作者从同一检查点分出两条训练路径。官方文章第一组图的 (b) 至 (d) 可以交叉核对。接近第 240 步，只限制长度的一支约 100 轮，每轮约 850 个回复 token。联合惩罚一支约 55 轮，每轮约 1,250 个。两组粗乘约为 85K 和 69K，与图 (c) 的量级相符。这里只是读图估算，两个均值相乘通常不等于逐条相乘后的均值。

{% include paper-figure.html id="minimax-m4-turns" %}

图 (e)、(f) 在 DeepSWE v1.1 上分别换用 mini-SWE-agent 和 OpenCode。下表仅取 max 档的端点，横轴为每条轨迹输出 token 数，纵轴为 Pass@1，按坐标取近似值。

Pass@1 按每道程序修复题第一次尝试是否通过测试计分。固定推理档位能排除把 max 直接换成 low 带来的节省，仍然无法让两组消耗相同。若想知道在同样的 token 预算内哪组成功更多，还得沿横轴取同一点，比较两条曲线的高度。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="DeepSWE · 图（e）、（f）同档估读，单元格为输出量与通过率，差值为联合惩罚减仅限长度">
  <table>
    <caption class="evidence-note"><a href="https://www.minimax.io/blog/m4-rl-mopd">DeepSWE · 图（e）、（f）同档估读，单元格为输出量与通过率，差值为联合惩罚减仅限长度 ↗</a></caption>
    <thead><tr><th scope="col">工具环境</th><th scope="col">只限制长度</th><th scope="col">联合惩罚</th><th scope="col">输出差</th><th scope="col">通过率差</th></tr></thead>
    <tbody>
      <tr><th scope="row">mini-SWE-agent</th><td>约 83K，66%</td><td>约 67K，74%</td><td>−16K</td><td>+8 个点</td></tr>
      <tr><th scope="row">OpenCode</th><td>约 103K，61%</td><td>约 83K，70%</td><td>−20K</td><td>+9 个点</td></tr>
    </tbody>
  </table>
</div>

两种环境的五个同档对照里，联合惩罚都让输出更短、通过率更高。图中没有端到端延迟分布，不能把约 20% 的训练回复节省直接换算成用户节省的秒数。要做部署判断，还应把等待工具、模型生成、重读上下文分开计时，特别看慢任务的第 95 百分位。

两个执行器都约少生成五分之一，降低了收益仅来自单个接口的可能性。工具自身耗时和失败重试仍然要在端到端测试中另计。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　人为改变同一种工具的等待时间，观察最优扣分比例是否移动。若只对慢工具适用，惩罚每一轮可能太粗。</p>

有一种失败模式尤其值得检查。若模型省下的是最后一轮回归测试，轮数和输出量都很好看，交付风险却会上升。可以再按是否完成最终验证拆开通过率，并给所有轨迹使用同一套外部测试。这个补充对照尚未执行。

相关方法见 [CISPO 的权重裁剪](/blogs/alignment/cispo/)。本页讨论任务奖励，CISPO 处理的是有了优势以后如何更新策略。
