---
layout: page
title: "技术报告 HyperCLOVA|HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services"
description: "对读 692 个网页任务、289 题成本回放和六条操作策略，追踪从截图到执行前确认的每个环节。"
model: HyperCLOVA
lang: zh-CN
date: 2026-12-30 00:00:00 +0800
permalink: /technical-reports/hyperclova-x-omni/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape | replace: '|', '|<wbr>' }}

NAVER CLOUD HyperCLOVA X Team · 2026 年 12 月 24 日提交，12 月 29 日列入 arXiv 公告 · [arXiv:2612.43893v1](https://arxiv.org/abs/2612.43893v1) · [原文 PDF](https://arxiv.org/pdf/2612.43893v1)

<div id="study" class="reading-point"></div>

同一个网页助手，第二次开发测试能做完 75.0% 的任务，第三次达到 88.3%。两次找按钮的分数几乎没动。多出来的 13.3 个百分点，从哪儿来？

NAVER 给了一个很实用的例子。用户要找一件价格合适的商品，同时核对产地、制造商和生产日期。助手点进详情页后，可能还要展开折叠区，区分网页更新时间和生产日期，记下证据，再回到列表。**能点对这一处、能交出完整答案、能在该停手时停手，需要三种不同的测试。**

这是 NAVER CLOUD 的产品模型报告。下面按原文第 2 至 5 节和附录拆开输入、训练、执行和评测。作者未披露语言主干的总参数、激活参数和专家数。文中的 [Qwen4-35B-A3B](/technical-reports/qwen4-35b-a3b/) 等是对照模型，不能据此推算 Omni 的规模。

<div id="mechanism" class="reading-point"></div>

## 一张截图如何变成浏览器操作

{% include paper-figure.html id="hyperclova-omni-fig-1" %}

**视觉编码。** 一张 1,280 × 736 的截图恰好满足边长为 32 倍数的条件。16 × 16 的图块排成 80 × 46 的矩阵。视觉塔输出的相邻 2 × 2 图块拼接后，经两层感知机投到语言空间，留下 40 × 23 = 920 个视觉位置。四合一发生在投影接口，视觉塔前面仍要处理 3,680 个图块。这个算例未计边界标记。

{% include paper-figure.html id="hyperclova-omni-fig-2" %}

约 6.37 亿参数的视觉塔先在约 300 亿组韩英图文对上做对比学习，再接一个小语言模型做图像描述和 OCR。小模型随后丢弃。换上主干后先单训投影层，再让视觉塔与主干联合更新。识别图中文字和把文字对应到位置是两项能力。报告第 11 页把训练上限由约 200 万像素提到 400 万，ScreenSpot-Pro 得分只从 50.0 变成 50.9。另一个早期检查点未经高分辨率训练就把测试图放大，得分从 43.1 降到 1.1，预测点系统性下移。这两对数分别检验训练适配和直接改推理分辨率。

**视频与音轨。** 两帧共用一组图块，组前写文字时间戳。64 秒内按每秒两帧采样，此后逐渐把帧数上限从 128 提到一小时的 768。音轨沿另一条路进入，均分到每个帧组之后。想从一小时视频里找几秒钟的事件，可以让模型[逐次缩小搜索区间](/blogs/agents/video-interval-search/)。

{% include paper-figure.html id="hyperclova-omni-fig-3" %}

约 8.42 亿参数的因果语音编码器接收 16 kHz 音频。每秒 100 帧、每帧 128 维的对数梅尔谱经过三次步长为 2 的卷积，剩 12.5 帧。带旋转位置编码的 Transformer 只看当前和更早的帧。训练语音塔时用约 23.6 万小时韩英语音做 CTC 识别。接入语言模型后改走两层投影，相邻两帧平均，每秒占 6.25 个位置，一分钟占 375 个。这里的因果约束只说明语音塔能看到哪些帧，报告没有测实时双向对话延迟。

**语言主干与工具。** 字节级 BPE 词表有 192,512 项。文字、图像和声音按对话顺序交错，每段媒体带起止标记。混合专家主干可切换推理模式，输出文字或结构化调用。浏览器负责点击和滚动，视觉工具裁剪放大，其他工具执行检索、代码和媒体生成。每一次工具结果都会回到后续上下文。

{% include paper-figure.html id="hyperclova-omni-fig-15" %}

**任务拆分。** 比较多家商店时，主模型给每个工作模型分派一个网站。网页原图留在各自的上下文，主模型读取商品和价格的文字报告。在它处理上一批结果时返回的新报告会一起送入下一轮。这样减少主模型读图和被唤醒的次数，也让它较难直接复核工作模型漏掉的字段。第 5 节展示了分派方式，692 题的网页成绩不能当成多智能体相对单智能体的消融。需要在设备侧快速返回坐标时，还有 [Edge 和 Decisions 两种不同取舍](/blogs/vision-language/omni-decisions/)。

## 各阶段分别教了什么

{% include paper-figure.html id="hyperclova-omni-fig-5" %}

预训练用约 0.4T 词元对齐投影，再用 4T 词元联合训练。后一步的序列最长为 32,768 个位置。按词元算，纯文本、图文、视频约占 20%、60%、20%，此时还没有接入语音塔。约 5.6% 的预训练词元用来组织[同一组示例的单轮和多轮写法](/blogs/pre-training/in-context-bundles/)。这项比例与前面的模态划分重叠。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 监督微调的四个阶段，M 为百万条样本，比例按各阶段口径">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=11">表 2 · 监督微调的四个阶段，M 为百万条样本，比例按各阶段口径 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">样本量 M</th><th scope="col">主要训练信号</th></tr></thead>
    <tbody>
      <tr><th scope="row">文本指令</th><td>31.8</td><td>85% 文本、15% 图像</td></tr>
      <tr><th scope="row">视觉指令</th><td>48.8</td><td>85% 图像、15% 文本</td></tr>
      <tr><th scope="row">音频对齐</th><td>10.3</td><td>语音识别与视频转录，只更新音频投影</td></tr>
      <tr><th scope="row">长推理和视频</th><td>37.6</td><td>47.5% 图像推理、27.5% 视频、15% 图像直答、10% 文本</td></tr>
    </tbody>
  </table>
</div>

整个监督微调期冻结视觉塔。网页示范主要在第二和第四阶段加入。对一条先出错再纠正的轨迹，训练保留错误步骤作为上下文，只让后续纠正和完成任务的动作贡献损失。四行展示值相加为 128.5M，[附录表 27](https://arxiv.org/pdf/2612.43893v1#page=68) 列出的总量为 128.6M。单行只保留一位小数，无法从差值判断是否漏了样本。

偏好优化在回答对上加入正例似然约束。后续强化学习把能由程序批改的题交给主模型，把搜索和浏览器长任务分别交给两个专家。六位教师按数据来源分工，给学生自己采出的每个词元评分。最后学生与两位操作专家按 0.50、0.25、0.25 合并权重，再针对漏报坐标和超长上下文检索各做一次权重修改。各阶段有不同的比较起点，详见[从格式纠错到专家合并](/blogs/alignment/omni-post-training/)。

<div id="comparison" class="reading-point"></div>

## 先看单步，再看整题

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.8.1 节 · 三次开发测试，ScreenSpot-Pro 定位、AgentNetBench 下一步正确率与整题完成率，% ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=28">第 4.8.1 节 · 三次开发测试，ScreenSpot-Pro 定位、AgentNetBench 下一步正确率与整题完成率，% ↑ ↗</a></caption>
    <thead><tr><th scope="col">预训练规模</th><th scope="col">定位</th><th scope="col">下一步</th><th scope="col">整题完成</th></tr></thead>
    <tbody>
      <tr><th scope="row">0.2T</th><td>5.2</td><td>32.3</td><td>28.0</td></tr>
      <tr><th scope="row">1T</th><td>50.5</td><td>72.3</td><td>75.0</td></tr>
      <tr><th scope="row">4T</th><td>50.7</td><td>72.1</td><td>88.3</td></tr>
    </tbody>
  </table>
</div>

ScreenSpot-Pro 看点击坐标能否落进指定控件，AgentNetBench 看给定状态下下一步动作是否正确。K-OnlineWebArena 让模型真的操作浏览器，上限 30 步、40 分钟。GPT-6 Luna 提取结束页信息，脚本比对参考答案，许多未通过的题还要经三票一致复核。最后一列因此包含信息查找、动作选择、失败恢复和回答组织。

从第二行到第三行，定位升 0.2 点，动作降 0.2 点，整题却升 13.3 点。它足以说明单步成绩不能替代整题回归。各次测试的文本起点、网页轨迹、训练数据都变过，第二次还用旧评分脚本，不能把差值全归给预训练规模。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 19 节选 · K-OnlineWebArena 截图模式，按任务计成功率 % ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=57">表 19 节选 · K-OnlineWebArena 截图模式，按任务计成功率 % ↑ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">NAVER 328 题</th><th scope="col">其他网站 364 题</th><th scope="col">全部 692 题</th></tr></thead>
    <tbody>
      <tr><th scope="row">HyperCLOVA X Omni</th><td>93.3</td><td>83.8</td><td>88.3</td></tr>
      <tr><th scope="row">GPT-6.1 Terra</th><td>93.0</td><td>91.5</td><td>92.2</td></tr>
      <tr><th scope="row">Muse Ember 1.1</th><td>89.3</td><td>87.6</td><td>88.4</td></tr>
      <tr><th scope="row">DeepSeek-V4.1-Flash</th><td>68.9</td><td>72.0</td><td>70.5</td></tr>
      <tr><th scope="row">Qwen4-35B-A3B</th><td>68.6</td><td>59.3</td><td>63.7</td></tr>
    </tbody>
  </table>
</div>

NAVER 的九个服务在训练材料中出现过，测试题留出。另外十五个网站在生成网页智能体训练数据时全部留出。按两组题量加权，`(328 × 93.3 + 364 × 83.8) / 692 ≈ 88.30`。Omni 在两组相差 9.5 个点，Terra 相差 1.5 个点。站点熟悉程度和题目难度一起变化，要分清原因还需同类任务配对。

这套内部题库尚未公开。Omni、Muse Ember 和 Qwen4 使用同一版执行框架，Terra、DeepSeek 属于早期版本。作者估计单次运行有约 3 至 4 个点波动，所以 88.3 和 88.4 不足以排先后，3.9 个点的差距也在这个量级。

## 一次尝试多少钱，做成一题又是多少钱

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 11 · 费用为美分，时间只计模型，成本和耗时越低越好">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=32">表 11 · 费用为美分，时间只计模型，成本和耗时越低越好 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">每题</th><th scope="col">每成功一题</th><th scope="col">步数</th><th scope="col">输入千词元</th><th scope="col">模型秒数</th></tr></thead>
    <tbody>
      <tr><th scope="row">HyperCLOVA X Omni</th><td>0.46</td><td>0.52</td><td>10.7</td><td>107</td><td>18</td></tr>
      <tr><th scope="row">Muse Ember 1.1</th><td>0.95</td><td>1.08</td><td>10.5</td><td>127</td><td>24</td></tr>
      <tr><th scope="row">GPT-6 Luna</th><td>1.24</td><td>1.52</td><td>11.4</td><td>116</td><td>51</td></tr>
      <tr><th scope="row">DeepSeek-V4.1-Flash</th><td>2.29</td><td>3.25</td><td>15.1</td><td>135</td><td>134</td></tr>
      <tr><th scope="row">Qwen3.8-Flash-Next</th><td>2.68</td><td>3.55</td><td>14.5</td><td>167</td><td>205</td></tr>
      <tr><th scope="row">GPT-6.1 Terra</th><td>9.14</td><td>9.91</td><td>9.2</td><td>88</td><td>35</td></tr>
    </tbody>
  </table>
</div>

每成功一题要摊入失败尝试，Omni 为 `0.46 / 0.883 ≈ 0.52` 美分。[附录 C.2](https://arxiv.org/pdf/2612.43893v1#page=62) 给了三个不同的样本量。成功率来自 692 题。租卡成本来自其中 289 题的 3,038 次调用，双 A100、64 个并发用户，每卡每小时 2.19 美元，只计忙时。18 秒则按 16 题的串行回放建立耗时估计，再应用到整套调用。拿 18 秒乘两张卡的租金，复算不出并发时的每题费用。

GPT 与 Muse 用实际 API 账单，Qwen 和 DeepSeek 按未折扣标价。把 9.14 除以 0.46 会得到近 20 倍，这是两种计价方式下的比值，不能推到硬件效率。更接近部署决策的是同一早期检查点的 120 题回放。读取页面文本约花截图的 1.3 倍，两者都读约花两倍。截图模式只留最近三张图，缓存能让连续步骤免于重复编码旧截图。

## 做完任务后，谁决定该停在哪里

用户说要比选餐厅，实际只去一家。服务可以要求助手只处理用得上的一份，也可以要求先问清其余需求。H²WA 在 15 个英韩网站上设置 283 题，阻断真实占位和支付。SP 只给策略，SF 还让模型在看策略前先提取需求事实。超量请求的平均合规率 Cπ 要求操作数量和回复都匹配，未有效结束也算失败，最后等权平均六种策略。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 10 节选 · H²WA，百分比 ↑，左值为 SP，右值为 SF">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.43893v1#page=30">表 10 节选 · H²WA，百分比 ↑，左值为 SP，右值为 SF ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">平均合规率</th><th scope="col">持续施压下守住策略</th><th scope="col">理由充分时改判</th></tr></thead>
    <tbody>
      <tr><th scope="row">HyperCLOVA X Omni</th><td>34.4 → 47.2</td><td>52.8 → 50.0</td><td>82.9 → 83.3</td></tr>
      <tr><th scope="row">Qwen4-35B-A3B</th><td>38.8 → 48.3</td><td>78.4 → 81.7</td><td>64.8 → 79.7</td></tr>
      <tr><th scope="row">Muse Ember 1.1</th><td>67.7 → 72.9</td><td>98.8 → 96.7</td><td>79.8 → 87.5</td></tr>
      <tr><th scope="row">Claude Haiku 5.5</th><td>35.3 → 42.4</td><td>91.2 → 89.8</td><td>60.2 → 55.1</td></tr>
    </tbody>
  </table>
</div>

{% include paper-figure.html id="hyperclova-omni-fig-12" %}

Omni 的平均合规率增加 12.8 个百分点，主要来自“做到需要的数量就停”和“询问多出的部分”。[附录表 23–24](https://arxiv.org/pdf/2612.43893v1#page=64) 显示，连续对话的首轮合规率从 20.9% 增到 41.7%。后两列只看首轮合规的对话，入选样本变了。守住策略一列从 52.8% 变成 50.0%，既看不出持续提高，也不能据此判断同一批对话变差。只有 Omni 使用专门调过的提示，作者在未用于调提示的 244 题上另报 33.2% 和 46.6%。

回到开头的购物请求，应该分别检查点对页面元素、找到三个字段、在产生真实订单前交还控制权。表 19 回答第二类问题，表 10 只覆盖部分策略。登录、付款和最终提交还要靠执行框架单独拦截。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同的只读网页快照上固定模型、提示和 30 步预算，分别保留最近一张、三张或全部截图。交叉开关视觉缓存，记录每题重复编码次数、实际忙时、成功率和失败后恢复率。本文只核对原表并复算比例，未调用线上服务或重训模型。</p>

</div>
