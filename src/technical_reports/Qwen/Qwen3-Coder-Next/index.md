---
layout: page
title: "Qwen3-Coder-Next｜为什么训练修复代码要重建一个能运行的仓库？"
permalink: /technical-reports/qwen3-coder-next/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2603.00729v1](https://arxiv.org/pdf/2603.00729v1)

<div id="study" class="reading-point"></div>

函数补全通常给定了编辑位置。仓库修复还要判断改哪个文件、如何复现、现有测试是否覆盖问题。Qwen3-Coder-Next 是 80B 总参数、每步约 3B 激活的模型。它最有启发性的部分是训练任务怎么从一份静态补丁变成能验证的过程。

<div id="mechanism" class="reading-point"></div>

## 把补丁还原成任务

报告第 2 节区分了从真实 PR 恢复任务与主动构造错误两条路线。前者从关联的 Issue 或 PR 说明取出问题，撤回补丁以恢复修改前的状态，再检索相关文件作为上下文。引入部分无关材料，让模型学习定位。最终编辑可以表示为查找替换或 diff。

{% include paper-figure.html id="qwen3-coder-next-fig-2" %}

图 2 的合成路线先筛选仓库，再构造能触发已有测试失败的改动，回退改动应能恢复测试。随后生成自然语言问题，排除直接暴露错误的测试文件。报告给出的约 80 万条可验证软件工程任务来自这条路线。还要过滤与评测重叠的样本，避免把见过答案当成修复能力。

代码能通过测试，说明它满足了测试覆盖的行为。如果数据构建只保留容易运行的仓库，也可能偏向环境简单的任务。应同时记录环境构建成功率和进入训练的任务分布。

## 中期训练先处理数据表示

<div id="comparison" class="reading-point"></div>

中间补全改写为对话与查找替换两种格式，让模型同时看到待改位置两侧的约束。表 1 单独比较网页材料重排前后的训练结果，看看收益是否也能延伸到程序执行推断。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 1 · 网页材料重排，末列为原表分差">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2603.00729v1#page=4">表 1 · 网页材料重排，末列为原表分差 ↗</a></caption>
    <thead><tr><th scope="col">基准</th><th scope="col">基线</th><th scope="col">重排后</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">EvalPlus</th><td>54.38</td><td>63.09</td><td>+8.71</td></tr>
      <tr><th scope="row">MultiPL-E</th><td>36.02</td><td>48.35</td><td>+12.33</td></tr>
      <tr><th scope="row">CRUX-Eval</th><td>57.13</td><td>58.94</td><td>+1.81</td></tr>
    </tbody>
  </table>
</div>

两项代码生成评测提高更多。CRUX-Eval 需要根据代码推断输入或输出，增幅小得多。生成可运行代码与推断已有程序行为可能依赖不同信息。

监督微调后，团队分别训练网页开发、用户体验、单轮问答和软件工程方向的专门模型，再向一个模型蒸馏。这里的专家是训练阶段的教师，与每层 MoE 路由的前馈模块分属两个层次。

## 打包时切断文档会损失多少信息

中期训练将序列扩展至 262,144 个位置。附录 A.3 在相同的 73B token 下比较装箱方法。模型自行定位、提供正确位置与给整份目标文件这三种输入，可以帮助区分找错位置和改错内容。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="附录表 13 · 前两列为策略与碎片率，其余为补丁相似度（%）↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2603.00729v1#page=21">附录表 13 · 前两列为策略与碎片率，其余为补丁相似度（%）↑ ↗</a></caption>
    <thead><tr><th scope="col">策略</th><th scope="col">碎片率 ↓</th><th scope="col">自行定位</th><th scope="col">正确位置</th><th scope="col">正确文件</th><th scope="col">平均</th></tr></thead>
    <tbody>
      <tr><th scope="row">拼接后切分</th><td>30.2%</td><td>16.61</td><td>24.02</td><td>9.41</td><td>16.68</td></tr>
      <tr><th scope="row">重启末篇</th><td>17.8%</td><td>17.92</td><td>23.51</td><td>10.28</td><td>17.24</td></tr>
      <tr><th scope="row">最适装箱</th><td>0.0%</td><td>17.22</td><td>25.76</td><td>10.47</td><td>17.82</td></tr>
    </tbody>
  </table>
</div>

相对拼接切分，尽量完整装入文档让平均相似度提高 1.14 个百分点。若只看自行定位，重启末篇反而更高。相似度衡量补丁接近程度，与测试是否通过仍有距离。

## 比较模型前先固定工具环境

{% include paper-figure.html id="qwen3-coder-next-fig-3" %}

交叉改变训练和测试时的框架，图 3 可以观察工具接口不匹配的代价。表 4 再固定 Qwen3-Coder-Next，把多语言仓库修复任务交给三个执行框架，最多允许 300 轮。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 4 · SWE-Bench Multilingual，任务解决得分 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2603.00729v1#page=11">表 4 · SWE-Bench Multilingual，任务解决得分 ↑ ↗</a></caption>
    <thead><tr><th scope="col">执行框架</th><th scope="col">得分</th></tr></thead>
    <tbody>
      <tr><th scope="row">MiniSWE-Agent</th><td>56.2</td></tr>
      <tr><th scope="row">SWE-Agent</th><td>62.8</td></tr>
      <tr><th scope="row">OpenHands</th><td>64.3</td></tr>
    </tbody>
  </table>
</div>

同一模型的跨度达 8.1 分。比较训练方案时要统一工具接口、回合预算、测试版本和失败计入规则。否则分差可能来自工具允许模型看到的反馈。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　给各框架相同的正确文件路径，再统一可见测试和预算。若差距消失，优先改检索与工具接口。</p>

## 相关论文笔记

[Fill-in-the-Middle]({{ '/blogs/pre-training/fill-in-the-middle/' | relative_url }}) · [Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [Fewer Truncations]({{ '/blogs/pre-training/fewer-truncations/' | relative_url }})

同系列阅读 · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }}) · [Qwen3.8-Next]({{ '/technical-reports/qwen3-8-next/' | relative_url }})

</div>
