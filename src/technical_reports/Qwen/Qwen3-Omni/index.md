---
layout: page
title: "Qwen3-Omni｜234 毫秒首包延迟包含哪些步骤？"
permalink: /technical-reports/qwen3-omni/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2509.17765v1](https://arxiv.org/pdf/2509.17765v1)

<div id="study" class="reading-point"></div>

语音助手开口快和整段话播放流畅是两个要求。前者取决于第一帧要等几步，后者取决于持续生成波形的速度。报告表 2 给出的理论估算可以把它们拆开看。

<div id="mechanism" class="reading-point"></div>

## 把一帧声音分成多个码本

{% include paper-figure.html id="qwen3-omni-fig-2" %}

Thinker 接收多模态输入并生成语义内容。Talker 沿时间推进，每步产生一帧的主要编码，轻量 MTP 模块补出该帧其余残差码本，最后用因果卷积网络逐帧重建波形。相较前代需要按块组织的声学生成，首帧不必等后面一大段内容。这里的 MTP 解决同一帧内的多个编码，不能直接按文本推测解码的接受率来衡量。

### 听清输入和补齐一帧声音是两项任务

{% include paper-figure.html id="qwen3-omni-fig-3" %}

图 3 中的解码器服务于声学前端的预训练。接入 Thinker 时，取的是编码器产生的听觉表示。输出侧的 Talker 与 MTP 处理回复的语音编码。听错问题和读错回答会在这两处留下不同的误差。

## 理解与发声为什么分开训练

预训练先对齐音频和视觉编码器，再进行通用混合训练，最后将序列从 8K 扩到 32K。Thinker 在指令学习后采用教师示范、学生自己生成再对齐分布的蒸馏路线。Talker 则先学跨模态表示到语音的对应关系，用高质量数据继续训练，再用多语言偏好对做 DPO，最后做说话人微调。

<div id="comparison" class="reading-point"></div>

## 234 毫秒是怎样得到的

表 2 的冷启动测试不提供先前上下文。先固定单并发，对比纯音频与视频输入，按组件看从尾包到首段可播放声音的时间。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 单并发理论耗时，单位为毫秒 ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2509.17765v1#page=6">表 2 · 单并发理论耗时，单位为毫秒 ↓ ↗</a></caption>
    <thead><tr><th scope="col">环节</th><th scope="col">音频</th><th scope="col">视频</th></tr></thead>
    <tbody>
      <tr><th scope="row">尾包预处理</th><td>72</td><td>160</td></tr>
      <tr><th scope="row">Thinker 首词</th><td>88</td><td>160</td></tr>
      <tr><th scope="row">Talker 首词</th><td>57</td><td>210</td></tr>
      <tr><th scope="row">MTP</th><td>14</td><td>14</td></tr>
      <tr><th scope="row">语音解码</th><td>3</td><td>3</td></tr>
      <tr><th scope="row">总计</th><td>234</td><td>547</td></tr>
    </tbody>
  </table>
</div>

单并发音频里，尾包和理解占 160 毫秒。即使理想化地去掉补码和解码的全部 17 毫秒，也只会缩短约 7.3%。视频比音频多等的 313 毫秒中，单是 Talker 首词就多了 153 毫秒。再固定模型增加并发，首包和持续播放会出现不同的变化。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 并发改变时的理论首包延迟和生成实时率">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2509.17765v1#page=6">表 2 · 并发改变时的理论首包延迟和生成实时率 ↗</a></caption>
    <thead><tr><th scope="col">并发</th><th scope="col">音频首包</th><th scope="col">视频首包</th><th scope="col">生成实时率</th></tr></thead>
    <tbody>
      <tr><th scope="row">1</th><td>234 ms</td><td>547 ms</td><td>0.47</td></tr>
      <tr><th scope="row">4</th><td>728 ms</td><td>1,517 ms</td><td>0.56</td></tr>
      <tr><th scope="row">6</th><td>1,172 ms</td><td>2,284 ms</td><td>0.66</td></tr>
    </tbody>
  </table>
</div>

**复算时有一处差异。** 六并发视频的五项展示值为 200、1,330、734、18、5 毫秒，合计 2,287 毫秒。上表保留报告总计 2,284 毫秒。仅凭展示值无法确定相差 3 毫秒的原因。

实时率是生成时间除以语音播放时长。六并发仍低于 1，平均生成速度快于播放速度，首次等待却已超过一秒。均值也无法保证播放途中不会停顿。表中没有计入用户网络、产品排队和麦克风停顿判定。

## 发声与理解要分开验证

评估时可以先固定文字答案检查合成质量，再让模型从原音频独立生成答案。两者差距有助于定位错误发生在语义理解还是语音实现。

### 首包更早，发音内容有没有变差

表 13 用 SEED 的中英文测试集衡量零样本语音合成。先把合成语音转回文字，再统计相对输入文本的替换、删除和插入错误，以参考词数为分母。前代 Omni 给出系统升级前的参照，CosyVoice 3 则提供专门做语音合成的参照。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 13 · 零样本合成 WER（%）↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2509.17765v1#page=13">表 13 · 零样本合成 WER（%）↓ ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">中文</th><th scope="col">英文</th></tr></thead>
    <tbody>
      <tr><th scope="row">Qwen2.5-Omni-7B</th><td>1.42</td><td>2.33</td></tr>
      <tr><th scope="row">Qwen3-Omni-30B-A3B</th><td>1.07</td><td>1.39</td></tr>
      <tr><th scope="row">CosyVoice 3</th><td>0.71</td><td>1.45</td></tr>
    </tbody>
  </table>
</div>

与前代相比，中文错误率下降 0.35 个百分点，英文下降 0.94 个百分点。与专用系统相比，英文少 0.06 个百分点，中文多 0.36 个百分点。报告没有在同一延迟预算下做配对听测，首包更早和内容一致性提高可以同时成立，哪种解码设计改善了哪一项仍需分别消融。

### 共同训练会挤掉原有的文字和视觉能力吗

表 16 选取同时期的 30B-A3B 基座，按报告控制训练计算量、学习率日程和各模态的有效训练轮数。文字题与纯文本基座比较，图像和视频题与 VL 比较。下面把两种基线分列标出，避免把所有变化都归于视觉。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 16 · 202507 基座，末列为 Omni 减对应基线 ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2509.17765v1#page=15">表 16 · 202507 基座，末列为 Omni 减对应基线 ↑ ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">参照基座</th><th scope="col">基线分</th><th scope="col">Omni</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMLU-Pro</th><td>Qwen3</td><td>61.81</td><td>61.57</td><td>−0.24</td></tr>
      <tr><th scope="row">GSM8K</th><td>Qwen3</td><td>90.83</td><td>91.36</td><td>+0.53</td></tr>
      <tr><th scope="row">MMMU 验证</th><td>Qwen3-VL</td><td>57.22</td><td>59.33</td><td>+2.11</td></tr>
      <tr><th scope="row">RealWorldQA</th><td>Qwen3-VL</td><td>73.98</td><td>71.89</td><td>−2.09</td></tr>
      <tr><th scope="row">MVBench</th><td>Qwen3-VL</td><td>71.87</td><td>69.50</td><td>−2.37</td></tr>
      <tr><th scope="row">LVBench</th><td>Qwen3-VL</td><td>48.61</td><td>51.07</td><td>+2.46</td></tr>
    </tbody>
  </table>
</div>

这些任务分别考多学科知识、小学数学、跨学科读图、现实场景和长短视频问答。两类视频测试的变化方向相反，说明平均分会隐藏具体任务上的取舍。要判断是音频补充了事件线索，还是训练过程中学到了更好的时间表征，应在同一视频上配有声、静音与错位声三种输入。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　在相同并发下单独延长输入，让输出内容固定。观察首包高分位与播放中断次数，区分上游等待和持续供给不足。</p>

同传场景把计时起点挪到了原声开始。可以接着读 [LIVoice-Simul 的读写决策](/technical-reports/livoice-simul/)，再用 [FluentS2STBench](/blogs/evaluation/fluent-s2st-bench/) 检查第一段声音播完以后，下一段有没有及时接上。

## 相关论文笔记

[EnCodec]({{ '/blogs/multimodal/encodec/' | relative_url }}) · [Generalized Knowledge Distillation]({{ '/blogs/alignment/generalized-knowledge-distillation/' | relative_url }}) · [Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }})

同系列阅读 · [Qwen2.5-Omni]({{ '/technical-reports/qwen2-5-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }}) · [Qwen3]({{ '/technical-reports/qwen3/' | relative_url }})

</div>
