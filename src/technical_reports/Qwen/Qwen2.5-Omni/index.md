---
layout: page
title: "Qwen2.5-Omni｜如何让听觉、画面和回答共享时间线？"
permalink: /technical-reports/qwen2-5-omni/
lang: zh-CN
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title }}

2026 年 12 月 13 日 · Qwen · [arXiv 2503.20215v1](https://arxiv.org/pdf/2503.20215v1)

<div id="study" class="reading-point"></div>

一段演示视频里，讲者说「看右边这条线」，随后切换了幻灯片。先把整段录音转写在前、全部视频帧放在后，语言模型就要从两条很长的序列里重新寻找对应时刻。Qwen2.5-Omni 先在输入排列中保留局部时间关系。

<div id="mechanism" class="reading-point"></div>

## 每两秒交错一次

{% include paper-figure.html id="qwen2-5-omni-fig-3" %}

时间对齐的多模态旋转位置编码给不同模态提供共同的时间参照。带声音的视频按实际时间切成两秒片段，每段先排视觉表示、再排音频表示。这样，同一时段发生的事件在序列上也相邻。切块决定谁离谁近，位置编码负责表达时间与空间关系。

## 理解内容与生成声音分开优化

{% include paper-figure.html id="qwen2-5-omni-fig-2" %}

Thinker 处理多模态上下文并输出文字。Talker 利用上游表示生成语音编码，再通过分块的流匹配和波形生成模块合成声音。分块能提前开始合成，但每块仍需上下文。这正是下一代转向多码本逐帧生成时关注的等待成本。

{% include paper-figure.html id="qwen2-5-omni-fig-4" %}

每个声码块只看前两块、当前块和后一块。后一块给边缘处的合成提供衔接信息，也意味着即使 Thinker 当场输出文字，波形仍要等待后续语音码。这里的四块属于输出端，与输入端切分音视频的两秒片段是两套时钟。

第 4.3 节把 Talker 训练拆成语音续写、DPO 和多说话人指令微调。DPO 比较同一输入文字对应的不同语音结果，排序依据包括词错误率和标点停顿错误率。词都说对了却把小数或单位断开，听者仍可能理解错误，加入停顿信号便有了实际意义。

<div id="comparison" class="reading-point"></div>

## 多一个模态，会不会损失原来的能力

同为 7B，VL 提供只训练图文与视频时的参照。表 5 让两款模型看图后用文字作答，考察增加声音通路后原有任务保留了多少。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 图像输入、文字回答，分差为 Omni 减 VL">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2503.20215v1#page=11">表 5 · 图像输入、文字回答，分差为 Omni 减 VL ↗</a></caption>
    <thead><tr><th scope="col">基准</th><th scope="col">VL-7B</th><th scope="col">Omni-7B</th><th scope="col">分差</th></tr></thead>
    <tbody>
      <tr><th scope="row">MMMU 验证集</th><td>58.6</td><td>59.2</td><td>+0.6</td></tr>
      <tr><th scope="row">MMMU-Pro</th><td>38.3</td><td>36.6</td><td>−1.7</td></tr>
      <tr><th scope="row">DocVQA 测试集</th><td>95.7</td><td>95.2</td><td>−0.5</td></tr>
      <tr><th scope="row">ChartQA 测试集平均</th><td>87.3</td><td>85.3</td><td>−2.0</td></tr>
      <tr><th scope="row">OCRBench V2 英文</th><td>56.3</td><td>57.8</td><td>+1.5</td></tr>
    </tbody>
  </table>
</div>

多学科问答在 MMMU 与 MMMU-Pro 上的变化方向相反，文字读取与图表问答也有分歧。两者的训练数据和结构都不同，而且这几行没有给声音，无法据此检验音视频融合的效果。

### 需要同时看图和听声音时，优势来自哪一类声音

[OmniBench](https://arxiv.org/pdf/2409.15272#page=6) 把图片、声音和文字问题放在一起，要求四选一，按选项正确率计分。随机作答的期望为 25%。表 8 的 Gemini-1.5-Pro 给出通用多模态参照，video-SALMONN 则能检验总分领先的系统在音乐上是否也占优。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 8 · OmniBench，准确率 % ↑，平均列沿用报告">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2503.20215v1#page=12">表 8 · OmniBench，准确率 % ↑，平均列沿用报告 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">语音</th><th scope="col">声音事件</th><th scope="col">音乐</th><th scope="col">平均</th></tr></thead>
    <tbody>
      <tr><th scope="row">Gemini-1.5-Pro</th><td>42.67</td><td>42.26</td><td>46.23</td><td>42.91</td></tr>
      <tr><th scope="row">video-SALMONN 13B</th><td>34.11</td><td>31.70</td><td>56.60</td><td>35.64</td></tr>
      <tr><th scope="row">Qwen2.5-Omni 7B</th><td>55.25</td><td>60.00</td><td>52.83</td><td>56.13</td></tr>
    </tbody>
  </table>
</div>

对 Gemini，声音事件的差距最大，达到 17.74 个百分点。换成 video-SALMONN，音乐一列反而低 3.77 个百分点。三类得分的简单平均为 56.03%，和表中 56.13% 略有区别。这个任务有静态图像，无法单凭总分验证两秒切块对动态同步的作用。

### 读对内容和模仿音色能否同时改进

表 9 在 SEED 零样本合成上对照同一模型的上下文学习版本与强化学习版本。WER 统计合成内容转写后的词错误率，SIM 衡量发声人与参考音色的相似度。再加上专用系统 Seed-TTS，能看出一轮优化后还有多少差距。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 9 · SEED，三列各为 WER（%）↓ / SIM ↑">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2503.20215v1#page=13">表 9 · SEED，三列各为 WER（%）↓ / SIM ↑ ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">中文</th><th scope="col">英文</th><th scope="col">困难集</th></tr></thead>
    <tbody>
      <tr><th scope="row">Omni ICL</th><td>1.70 / 0.752</td><td>2.72 / 0.632</td><td>7.97 / 0.747</td></tr>
      <tr><th scope="row">Omni RL</th><td>1.42 / 0.754</td><td>2.33 / 0.641</td><td>6.54 / 0.752</td></tr>
      <tr><th scope="row">Seed-TTS RL</th><td>1.00 / 0.801</td><td>1.94 / 0.766</td><td>6.42 / 0.782</td></tr>
    </tbody>
  </table>
</div>

困难集的 WER 从 7.97% 降至 6.54%，相对减少约 17.9%，SIM 仅增加 0.005。英文上与 Seed-TTS 的相似度还差 0.125。两项指标都没有单列小数点处的停顿错误，要验证偏好信号究竟改好了哪一步，还得把断句和发音分别评分。

<div id="open-question" class="reading-point"></div>

## 两秒边界会改变理解吗

更直接的测试可以固定同一段画面，分别配正确同步的声音、延后两秒的声音和静音。只在同步版本明显改善、错位时出现可预测的指代错误，才更能说明模型利用了时间关系。

将指代词放在两秒窗口边界的左右两侧，再把整段音视频同步平移。若答案随切块边界改变，问题更接近分块而非听错词。

## 相关论文笔记

[Direct Preference Optimization]({{ '/blogs/alignment/direct-preference-optimization/' | relative_url }}) · [EnCodec]({{ '/blogs/multimodal/encodec/' | relative_url }})

同系列阅读 · [Qwen3-Omni]({{ '/technical-reports/qwen3-omni/' | relative_url }}) · [Qwen3.5-Omni]({{ '/technical-reports/qwen3-5-omni/' | relative_url }}) · [Qwen2.5-VL]({{ '/technical-reports/qwen2-5-vl/' | relative_url }})

</div>
