---
layout: post
title: "技术报告 Computer Vision|NitroGen: An Open Foundation Model for Generalist Gaming Agents"
archive_title: "NitroGen｜从直播手柄读动作，哪些技能能带到新游戏？"
description: "CVPR 2026 最佳论文荣誉提名。沿着手柄叠层追踪标签噪声，复算留出游戏的相对增益。"
topic: Computer Vision
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /blogs/computer-vision/nitrogen/
---

Loïc Magne、Anas Awadalla、Guanzhi Wang 等 · [CVPR 2026 Best Paper Honorable Mention](https://cvpr.thecvf.com/Conferences/2026/News/Closing) · [CVF 会议版，第 21511–21521 页](https://openaccess.thecvf.com/content/CVPR2026/papers/Magne_NitroGen_An_Open_Foundation_Model_for_Generalist_Gaming_Agents_CVPR_2026_paper.pdf)

## Summary

在一款预训练时留出的 3D 动作角色扮演游戏上，给两组模型相同的 30 小时游戏数据。战斗任务中，从零训练的完成率是 48.3%，从 NitroGen 微调是 73.3%。换成这款游戏特有的操作，差距从 25.0 个百分点缩小到 3.3 个百分点。

摘要里「最多提升 52%」说的就是第一组的相对增幅。图 7 更有用的地方在于，它能告诉准备录制示范的人，哪些操作可能仍要靠本游戏的材料来教。

## 领域问题

普通录屏只有画面。看到角色往左移动，可能是玩家推了摇杆，也可能是角色被撞开，或者镜头在往右转。要用行为克隆训练控制策略，需要给画面配上当时真正输入的动作。

有些主播会在画面角落叠加手柄状态，按下某个键，相应位置就会亮起。NitroGen 从这些叠层提取标签。与[从画面变化反推动作的 VPT](/blogs/computer-vision/video-pretraining/)相比，这条路能复用相似的手柄布局，但只能覆盖带叠层的录像。

<div id="study" class="reading-point"></div>

## 研究动机

手柄图案放在哪里、透明度多高、按键亮起来是什么颜色，各个主播的设置都不同。更麻烦的是，叠层本身把正确答案画在了训练输入里。一个只会读角落图案的策略，换到真正的游戏画面时就失去了依据。

因此同一块图像要用两次。第一次保留它，专门读取动作。第二次遮住它，要求策略从游戏场景判断下一步。第 2.1 节明确说明了这个遮挡操作。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="nitrogen-fig-2" %}

每段视频先取 25 帧，与约 300 个模板做特征匹配。定位叠层后，识别器联合读取相邻两帧，分类按钮状态，并在 11 × 11 网格上用分割掩码定位摇杆。作者可以把已知状态的手柄模板叠到游戏帧上，合成约 800 万帧有标签数据来训练识别器。到了真实视频，用六款游戏的独立录制做检查，同时记录真实控制输入。常见手柄系列的平均按钮准确率为 0.96，摇杆位置的平均决定系数为 0.84。后者衡量解释的变异比例，不能读作 84% 的动作完全正确。

原始约 7.1 万小时录像包含大量没有操作的时段。作者只保留至少一半时间步有按键或摇杆动作的片段，留下约 4 万小时、覆盖逾千款游戏。这个选择减少了模型一味不动的倾向，同时也改变了等待动作的训练分布。

{% include paper-figure.html id="nitrogen-fig-1" %}

策略接收一张 256 × 256 的 RGB 图。[SigLIP 2](/blogs/vision-language/siglip-2/) 编出 256 个视觉词元，扩散 Transformer 通过交叉注意力读取画面，用条件流匹配学习生成连续 16 步动作。读手柄的模型需要相邻两帧，真正做决定的策略使用单帧。两处输入数量很容易混淆。

<div id="comparison" class="reading-point"></div>

## 实验分析

图 5 评估同一个预训练模型，覆盖十款游戏、三十个任务，每个任务做五次尝试，由人判断完成情况。因为预训练可能见过这些游戏，只凭这张图无法断言学到了跨游戏技能。图 7 在预训练时去掉目标游戏，再让两个相同架构在相同目标数据和训练预算下比较，能更直接观察初始化的价值。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7b · 目标游戏训练数据固定为 30 小时。成功率越高越好">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Magne_NitroGen_An_Open_Foundation_Model_for_Generalist_Gaming_Agents_CVPR_2026_paper.pdf#page=8">图 7b · 目标游戏训练数据固定为 30 小时。成功率越高越好 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">从零训练</th><th scope="col">预训练后微调</th><th scope="col">绝对增幅</th><th scope="col">相对增幅</th></tr></thead>
    <tbody>
      <tr><th scope="row">战斗</th><td>48.3%</td><td>73.3%</td><td>25.0 个点</td><td>51.8%</td></tr>
      <tr><th scope="row">导航</th><td>48.0%</td><td>60.0%</td><td>12.0 个点</td><td>25.0%</td></tr>
      <tr><th scope="row">特有机制</th><td>63.3%</td><td>66.6%</td><td>3.3 个点</td><td>5.2%</td></tr>
    </tbody>
  </table>
</div>

战斗的相对增幅用 25.0 除以 48.3。特有机制从零训练的起点更高，绝对增量也更小。三行都给了目标游戏数据，衡量的是预训练能否帮助后续微调。

### 目标数据加倍后，还能省多少训练数据

图 7a 换成一款等距视角的 roguelike。读同一行，可以在数据量相同时检验预训练的收益。跨行对照则接近另一个实际问题，少收一半示范能不能赶上从头训练。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7a · 平均任务完成率 ↑，差值按图中标注复算">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Magne_NitroGen_An_Open_Foundation_Model_for_Generalist_Gaming_Agents_CVPR_2026_paper.pdf#page=8">图 7a · 平均任务完成率 ↑，差值按图中标注复算 ↗</a></caption>
    <thead><tr><th scope="col">示范时长</th><th scope="col">从零训练</th><th scope="col">预训练后微调</th><th scope="col">相差（百分点）</th></tr></thead>
    <tbody>
      <tr><th scope="row">60 小时</th><td>48.1%</td><td>53.0%</td><td>4.9</td></tr>
      <tr><th scope="row">120 小时</th><td>57.8%</td><td>65.6%</td><td>7.8</td></tr>
      <tr><th scope="row">240 小时</th><td>76.0%</td><td>81.0%</td><td>5.0</td></tr>
    </tbody>
  </table>
</div>

迁移收益没有随数据量单调增加。用 120 小时微调的 65.6% 仍比 240 小时从头训练的 76.0% 低 10.4 个百分点。三个预算点支持“同预算有提升”，还不足以给出达到某个通过率究竟能省多少小时。

### 用自己的成功录像继续训练，能否攻克同一关

{% include paper-figure.html id="nitrogen-fig-6" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 6 与同页实验说明 · 同一场首领战的成功率 ↑">
  <table>
    <caption class="evidence-note"><a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Magne_NitroGen_An_Open_Foundation_Model_for_Generalist_Gaming_Agents_CVPR_2026_paper.pdf#page=7">图 6 与同页实验说明 · 同一场首领战的成功率 ↑ ↗</a></caption>
    <thead><tr><th scope="col">训练条件</th><th scope="col">成功率</th></tr></thead>
    <tbody>
      <tr><th scope="row">基础模型</th><td>18.7%</td></tr>
      <tr><th scope="row">继续用原行为克隆数据</th><td>30.1%</td></tr>
      <tr><th scope="row">一轮自模仿</th><td>53.9%</td></tr>
      <tr><th scope="row">三轮自模仿</th><td>90.5%</td></tr>
    </tbody>
  </table>
</div>

和继续训练五万步的行为克隆基线相比，第一轮以一半人工挑选的轨迹、一半旧示范混合训练，同样五万步，多赢了 23.8 个百分点。生成和筛选这些轨迹还需要实际游玩。三轮后的数字包含额外采样与更新成本，也没有换关卡，不能据此估计图 7 的跨游戏迁移收益。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　保持画面不变，随机重映射按钮并提供相同适配量。若导航保留而特有动作退化，可能迁移的是视觉目标而非键位。</p>

如果要把这套方案放进实时环境，我会先测控制延迟。第 2.2 节的评测框架可以控制模拟时钟，给模型逐帧交互的机会。现实中画面仍会在推理期间变化。固定场景和初始化，再逐步加入一到数帧的执行延迟，才能看清长动作块在什么时候开始过时。本文没有运行游戏或重训策略。
