---
layout: post
title: "技术报告 Computer Vision|Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos"
archive_title: "VPT｜训练时看未来，为什么上线时只看过去？"
description: "NeurIPS 2022。分开看逆动力学标注、行为克隆和强化学习，追踪智能体在哪一步学会冶炼。"
topic: Computer Vision
lang: zh-CN
date: 2026-12-19 00:00:00 +0800
permalink: /blogs/computer-vision/video-pretraining/
---

Bowen Baker、Ilge Akkaya、Peter Zhokhov 等 · [NeurIPS 2022 会议版](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c7008aff45b5d8f0973b23e1a22ada0-Abstract-Conference.html) · [论文 PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/9c7008aff45b5d8f0973b23e1a22ada0-Paper-Conference.pdf) · [作者公开实现](https://github.com/openai/Video-Pre-Training)

## Summary

同样一小时带键鼠记录的视频，有两种花法。可以直接教策略下一步按什么键，也可以先教一个标注器，拿它给大量普通录像补上动作。VPT 选择第二种。录像已经发生过，标注器可以往后看。真正控制游戏的策略仍然只能看到当前和过去。

最能说明两种模型分工的地方是图 9。作者发现约 100 小时的动作标注已经能让某些下游制作指标趋于平缓。这和主实验用了约 7 万小时网络视频完全可以同时成立。

## 领域问题

屏幕中央对着一棵树。下一秒玩家会砍树，还是转身离开？两者都合理。一旦能看到后面的画面，镜头转动方向、方块破坏进度和背包变化都能帮助还原刚才的动作。

Minecraft 的原生控制以每秒 20 次接收键鼠输入。熟练玩家做出工作台的中位时间约 50 秒，论文给出约 970 个连续动作。只模仿下一个按键时，即便多数瞬间预测得很准，前面一次转向偏差也可能让后面的动作全部失去意义。

<div id="study" class="reading-point"></div>

## 研究动机

作者把这种信息不对称写进数据生产过程。逆动力学模型（IDM）回答「前后两段画面之间发生了什么操作」。行为克隆策略（BC）回答「看到这里接下来该怎么做」。标注器利用动作发生后的结果，策略通过大量重复示范学习哪些操作通常有用。

这里有一个限制。按键被障碍物挡住、鼠标小幅移动被压缩抹掉，或者两个不同操作产生相同画面时，未来也无法唯一还原输入。标签只是估计。后来的 [NitroGen](/blogs/computer-vision/nitrogen/) 把目光移到主播叠加的手柄图案，避开了其中一部分歧义，又引入了叠层延迟和识别误差。

<div id="mechanism" class="reading-point"></div>

## 方法分析

{% include paper-figure.html id="video-pretraining-fig-2" %}

1. 记录真人游戏画面与同步键鼠输入。主实验用 1,962 小时训练非因果 IDM。第 4.1 节在留出的真人标注集上报告按键准确率 90.6%，鼠标移动的决定系数为 0.97。
2. 从约 27 万小时网络录像中筛出约 7 万小时符合要求的片段。让 IDM 离线补上动作，训练只能看历史的行为克隆策略。实际运行时可以拿掉 IDM。
3. 针对出生后最初一段游戏流程，再用相应录像做行为克隆微调。最后通过强化学习奖励中间物品和目标物品，同时用 KL 项约束策略偏离起点的程度。

举个检查数据泄漏的办法。复制一段录像，让两份样本在某一帧前完全相同，后续分别砍树和离开。标注器对这一帧给出不同标签是允许的。在相同状态和随机性下，在线策略对这个相同前缀的动作分布应当相同。这个检查是根据因果约束提出的，本文没有执行模型推理。

<div id="comparison" class="reading-point"></div>

## 实验分析

先看标注预算。图 9 更换训练 IDM 的真人数据量，用各个 IDM 给同一份 earlygame_keyword 数据打标签，再分别从头训练行为克隆模型。约 10 小时标注后开始看到制作行为，达到 50 小时才观察到工作台，约 100 小时后这几项增益趋缓。作者为节省计算使用了较小的下游数据集，不能据此认定所有任务只要 100 小时。

再看真正跑起来的结果。第 4.2 节按一小时计，基础策略平均制作 0.19 个工作台，熟练参与者为 5.44 个。这是计数，不能直接读作成功率。第 4.4 节把目标改为十分钟内做出钻石镐，图 7 记录了三条训练路线分别走到了哪里。

{% include paper-figure.html id="video-pretraining-fig-7" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="图 7 · 同一强化学习任务，不同初始化能到达的步骤">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2022/file/9c7008aff45b5d8f0973b23e1a22ada0-Paper-Conference.pdf#page=8">图 7 · 同一强化学习任务，不同初始化能到达的步骤 ↗</a></caption>
    <thead><tr><th scope="col">强化学习从哪里开始</th><th scope="col">作者在图 7 观察到的结果</th></tr></thead>
    <tbody>
      <tr><th scope="row">随机初始化</th><td>偶尔通过破坏树叶获得木棍，无法稳定收集原木</td></tr>
      <tr><th scope="row">通用 VPT</th><td>能得到铁矿并做出熔炉，卡在把铁矿炼成铁锭</td></tr>
      <tr><th scope="row">先微调游戏初期行为</th><td>超过 80% 的回合做出铁镐，接近 20% 采到钻石，2.5% 做出钻石镐</td></tr>
    </tbody>
  </table>
</div>

### 同样给十分钟，人和策略在哪一步拉开差距

<div class="evidence-scroll" role="region" tabindex="0" aria-label="第 4.4 节与图 7d · 以制作钻石镐为目标，统计达成各步的回合占比 ↑">
  <table>
    <caption class="evidence-note"><a href="https://proceedings.neurips.cc/paper_files/paper/2022/file/9c7008aff45b5d8f0973b23e1a22ada0-Paper-Conference.pdf#page=8">第 4.4 节与图 7d · 以制作钻石镐为目标，统计达成各步的回合占比 ↑ ↗</a></caption>
    <thead><tr><th scope="col">取得的物品</th><th scope="col">早期微调再强化学习</th><th scope="col">真人</th></tr></thead>
    <tbody>
      <tr><th scope="row">铁镐</th><td>超过 80%</td><td>57%</td></tr>
      <tr><th scope="row">钻石</th><td>接近 20%</td><td>15%</td></tr>
      <tr><th scope="row">钻石镐</th><td>2.5%</td><td>12%</td></tr>
    </tbody>
  </table>
</div>

模型更常拿到铁镐，采到钻石的比例也略高，最终成功率却比真人少 9.5 个百分点。表里没有首次拿到钻石的时刻，也没有当时的库存，因而无法断定它没学会配方。若大部分回合到最后几秒才挖到第一颗钻石，时间预算也会造成相同现象。留出集按键准确率 90.6% 只衡量标签质量，每小时工作台数衡量前期熟练度，两者都无法定位这个瓶颈。

还有一个关键对照。去掉约束策略偏移的 KL 损失后，早期模型在约十万回合后停滞。作者推测，模型为早期奖励重新学会了砍树和做木板，却遗忘了后面的制作技能。如果只能看一条训练曲线，我会选逐个物品的到达率。它能区分「还没拿到矿石」和「已经有矿石与熔炉，却不会用」，这两种失败下一步需要的示范完全不同。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　从已持有原料、已放置熔炉和完全空手三个存档开始，固定剩余时间，定位最难跨过的步骤。</p>
