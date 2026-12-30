---
layout: page
title: "技术报告 dots|dots.scribe Technical Report"
description: "按 v2 补全 Mini 的人数正确率，比较 160 场远场会议、六组长短录音和 12 场超长测试。"
model: dots
lang: zh-CN
date: 2026-12-24 00:00:00 +0800
permalink: /technical-reports/dots-scribe/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape }}

dots.scribe Team · [arXiv:2612.37240v1](https://arxiv.org/abs/2612.37240v1) · [12 月 26 日修订版 v2](https://arxiv.org/abs/2612.37240v2) · [修订版 PDF](https://arxiv.org/pdf/2612.37240v2) · [12 月 23 日 Mini 补充，作者仓库 04e89be](https://github.com/studio-dots-ai/dots.scribe/tree/04e89bea7327040fbbe848d9211a088f6c117b7f)

<div id="study" class="reading-point"></div>

会议纪要写着“同意”，但这句话是在提案之后说的，还是在别人反驳时插进来的？先后顺序发生变化，即便一个字都没抄错，读者也可能把赞同算给另一个人。

在 CHiME-8 NOTSOFAR-1 单通道盲测中，GPT-6.3 Astra 按时间约束的词错率比 dots.scribe 低 **0.49 个百分点**。换成持续重叠事件召回率，dots.scribe 高 **62.33 个百分点**。要还原一场争论，值得把两个结果放在一起看。

<div id="mechanism" class="reading-point"></div>

## 用一段时间轴记录多人

{% include paper-figure.html id="dots-scribe-fig-2" %}

这份报告来自 dots.scribe 团队。他们在 [Qwen3-Omni](/technical-reports/qwen3-omni/) 的 30B-A3B-Instruct 上微调，保留 0.65B 音频塔和每个词元激活约 3B 参数的混合专家语言模型。16 kHz 单声道录音经声学前端转换成每秒约 13 个音频向量。每两秒插入一次表示秒数的普通数字，帮助模型在长序列里定位。

输出是一份 JSON。说话人按首次可辨认的顺序编号，每条记录含编号、起止秒数和原话。甲从 3.0 秒说到 5.0 秒，乙从 4.2 秒说到 5.4 秒，只需保留两条原始记录，就能表达 0.8 秒的同时发言。若后处理强行让前句在后句开始前结束，这 0.8 秒会在导出字幕时消失。

完整录音和输出共用 65,536 个位置。作者估计 30B 版单次处理的实用上限约 25–30 分钟，主要面向 2 至 8 人的中英文谈话。更长录音可以按停顿分块，再用说话人嵌入和聚类统一编号。表中十分钟左右的长会话测试没有使用这条额外流程。

## 训练时怎样制造有答案的插话

{% include paper-figure.html id="dots-scribe-fig-3" %}

第 2.3 节用两条路径解决标注困难。第一条先固定剧本，标出附和与打断，给角色绑定不同音色，再把合成语句按预定位置混合，加入房间反射和背景声。第二条从真实单人语句中筛出干净片段，用持续说话、换人、打断、附和四种状态安排它们的进入时刻。两种方法都能从混合前的轨道得到时间和身份标签。前者更容易保留上下文，后者保留真实声音的节奏。

第一阶段用隔离注意力把多条录音打包，各自从零秒开始。音频塔和语言模型一起训练，只对答案计算交叉熵。第二阶段冻结音频塔，让语言模型生成多份候选转写，利用格式、内容、身份和时间等信号更新。训练细节见[数字时间标记](/blogs/multimodal/interleaved-timestamps/)与 [GSPO-token](/blogs/alignment/gspo-token/)。作者未公布完整奖励配方。

<div id="comparison" class="reading-point"></div>

## 时间标记究竟帮了哪种录音

表 7 的小规模微调先把训练子集与日程固定。无标记组检验添入时间参照是否必要，每两秒插入一个新符号的组检验“知道这里经过了两秒”是否已经足够，十进制组则直接读已有数字。cpWER 先把预测与参考说话人作整体最优配对，再计算每人转写的词错误。DER 统计错分、漏掉和多报的时间。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 7 · AMI，短录音 602 段，长会议 56 场，错误率 % ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=19">表 7 · AMI，短录音 602 段，长会议 56 场，错误率 % ↓ ↗</a></caption>
    <thead><tr><th scope="col">输入</th><th scope="col">短 cpWER</th><th scope="col">短 DER</th><th scope="col">长 cpWER</th><th scope="col">长 DER</th></tr></thead>
    <tbody>
      <tr><th scope="row">无标记</th><td>21.85</td><td>19.64</td><td>35.11</td><td>29.72</td></tr>
      <tr><th scope="row">每两秒加专用符号</th><td>23.19</td><td>19.37</td><td>29.67</td><td>23.70</td></tr>
      <tr><th scope="row">每两秒写入秒数</th><td>21.11</td><td>19.12</td><td>26.47</td><td>21.76</td></tr>
    </tbody>
  </table>
</div>

长会议上，写秒数比无标记的 cpWER 低 8.64 个百分点，比专用符号再低 3.20 个百分点。短录音上的两项差距分别只有 0.74 和 2.08 个百分点。专用符号从随机初始化开始学习，因此差距也可能包含学习新表示的代价。

### 强化学习改变了谁在何时开口吗

表 2 把同一批会议分别切成 2,163 段短片和 196 段长录音。对 AMI、AliMeeting、AISHELL-4 三个语料等权平均，长录音上的说话人分离错误率从监督微调后的 13.36% 降到 6.03%，持续重叠召回从 53.75% 升到 84.74%。这些长短片段共享源录音，不能把它们当作两批独立会议。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 2 · 三个语料等权，分列为监督微调 → 完整系统，单位为 %">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=13">表 2 · 三个语料等权，分列为监督微调 → 完整系统，单位为 % ↗</a></caption>
    <thead><tr><th scope="col">指标</th><th scope="col">短片段</th><th scope="col">长会议</th></tr></thead>
    <tbody>
      <tr><th scope="row">逐人转写错误率 ↓</th><td>17.69 → 14.93</td><td>18.90 → 13.68</td></tr>
      <tr><th scope="row">加入时间限制的错误率 ↓</th><td>17.92 → 15.13</td><td>19.33 → 14.12</td></tr>
      <tr><th scope="row">DER ↓</th><td>10.84 → 6.53</td><td>13.36 → 6.03</td></tr>
      <tr><th scope="row">重叠 F1 ↑</th><td>59.07 → 76.08</td><td>58.34 → 75.92</td></tr>
      <tr><th scope="row">持续重叠召回 SOR ↑</th><td>56.80 → 84.39</td><td>53.75 → 84.74</td></tr>
    </tbody>
  </table>
</div>

英文按词、中文按字分别评分后再平均。长会上的 SOR 提高 30.99 个百分点，同时重叠 F1 提高 17.58 个百分点。F1 还考虑误报，因此比只看召回更能约束把所有时间都标成多人发言的取巧策略。表 7 只做到试验性微调，不能拿两张表的绝对值作连续训练曲线。

## 盲测中的三个选择

表 3 使用 160 场会议，含 9,482 个持续至少 0.6 秒的重叠事件。下表单位均为百分比。tcpWER 和 DER 越低越好，SOR 和人数完全正确率越高越好。12 月 26 日的 v2 把 Mini 纳入正式比较，补齐了初版未列的人数正确率。本文表 2、3、6、7 采用修订版页码，原架构图与数据合成图仍可对照初版。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="v2 表 3 · CHiME-8 NOTSOFAR-1 单通道盲测，各列单位为 %">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=15">v2 表 3 · CHiME-8 NOTSOFAR-1 单通道盲测，各列单位为 % ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">tcpWER ↓</th><th scope="col">DER ↓</th><th scope="col">SOR ↑</th><th scope="col">人数正确率 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">GPT-6.3 Astra</th><td>22.76</td><td>12.25</td><td>29.57</td><td>96.25</td></tr>
      <tr><th scope="row">dots.scribe 30B</th><td>23.25</td><td>5.43</td><td>91.90</td><td>83.12</td></tr>
      <tr><th scope="row">Mini</th><td>25.56</td><td>6.26</td><td>93.02</td><td>68.75</td></tr>
    </tbody>
  </table>
</div>

限时词错率 tcpWER 先做说话人配对，再允许词与参考时间区间两侧各扩展 5 秒后匹配。分离错误率 DER 对参考边界留出正负 0.25 秒，统计漏掉的发言、多出的发言和认错人的时间。持续重叠召回率 SOR 要求预测的多人发言覆盖参考事件至少一半。一个系统完全可以数对人头，却把他们的发言排成队。

NOTSOFAR-1 单通道盲测中，30B 比 Astra 少 6.82 个点的说话人分离错误，人数识别正确率却低 13.13 个点。少量时长很短的额外说话人足以改变整场人数，按时间计的代价却很小。这个解释还需要逐场验证。

{% include paper-figure.html id="dots-scribe-v2-fig-6" %}

### Mini 学到了什么

Mini 从 Qwen3-ASR-1.7B 初始化，1.7B 指语言主干，加上语音编码器合计约 2.35B。作者先让它向 30B 学习发言人归属与重叠处理，再用 GSPO-token 训练。稠密主干无需回放专家路由。盲测时同时启用 BF16、XGrammar 格式约束和 AntiRep 重复抑制，论文没有单独关掉每项的消融。

按表 3，Mini 的持续重叠召回高 1.12 个百分点，限时词错率也高 2.31 个百分点。人数正确率从 83.12% 降到 68.75%。[第 16 页](https://arxiv.org/pdf/2612.37240v2#page=16)按人数拆开后，七人会只有 16 场，30B 与 Mini 的 DER 分别为 10.22% 和 14.40%。若要自动分派纪要中的责任人，这个差距比多找回几次插话更值得核对。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="v2 表 2 · AMI、AliMeeting、AISHELL-4 等权宏平均，单位 %，长短划分共享源录音">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=13">v2 表 2 · AMI、AliMeeting、AISHELL-4 等权宏平均，单位 %，长短划分共享源录音 ↗</a></caption>
    <thead><tr><th scope="col">长度与模型</th><th scope="col">限时词或字错率 ↓</th><th scope="col">DER ↓</th><th scope="col">重叠 F1 ↑</th><th scope="col">SOR ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">短 · 30B</th><td>15.13</td><td>6.53</td><td>76.08</td><td>84.39</td></tr>
      <tr><th scope="row">短 · Mini</th><td>15.62</td><td>6.30</td><td>77.41</td><td>84.10</td></tr>
      <tr><th scope="row">长 · 30B</th><td>14.12</td><td>6.03</td><td>75.92</td><td>84.74</td></tr>
      <tr><th scope="row">长 · Mini</th><td>14.80</td><td>6.22</td><td>76.79</td><td>78.75</td></tr>
      <tr><th scope="row">六组 · 30B</th><td>14.62</td><td>6.28</td><td>76.00</td><td>84.57</td></tr>
      <tr><th scope="row">六组 · Mini</th><td>15.21</td><td>6.26</td><td>77.10</td><td>81.43</td></tr>
    </tbody>
  </table>
</div>

换到三种语料的六个划分，按印刷值相减，Mini 的 SOR 低 3.14 个百分点。短片只差 0.29 个点，约十分钟的长会差 5.99 个点。两个时长下 Mini 的重叠 F1 都略高，说明按时长比较和按事件计数会改变结论。

[第 2.6 节](https://arxiv.org/pdf/2612.37240v2#page=8)另测了 12 场 31–40 分钟会议。BF16 下全部生成完毕，11 场报对人数。这里只查截断和人数，缺少同批转写错误率，作者仍建议按 20 分钟分段。详见 [Mini 的蒸馏、解码约束与时长测试](/blogs/multimodal/dots-scribe-mini/)。

## 一个说话人会被拆成几个人

如果模型只学会尽量多报发言人，单人音频也容易被切成多个人。表 6 固定发布权重，在完全相同的单人测试集上只换提示，检查结构化输出的额外代价。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 · 共 17,735 条，前两列分数为英文 WER 或中文 CER，均为 % ↓">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.37240v2#page=18">表 6 · 共 17,735 条，前两列分数为英文 WER 或中文 CER，均为 % ↓ ↗</a></caption>
    <thead><tr><th scope="col">单人测试集</th><th scope="col">纯转写</th><th scope="col">JSON 转写</th><th scope="col">错分为多人 %</th></tr></thead>
    <tbody>
      <tr><th scope="row">LibriSpeech clean</th><td>1.54</td><td>1.56</td><td>0.61</td></tr>
      <tr><th scope="row">LibriSpeech other</th><td>3.44</td><td>3.11</td><td>1.40</td></tr>
      <tr><th scope="row">AISHELL-1</th><td>1.56</td><td>1.68</td><td>0.04</td></tr>
      <tr><th scope="row">AISHELL-2</th><td>2.61</td><td>2.73</td><td>0.04</td></tr>
    </tbody>
  </table>
</div>

四组 JSON 解析率均为 100%。LibriSpeech other 的文字错误率更低，误拆率却最高。结构有效、内容正确和说话人数量正确需要分别验收。

## 最容易漏掉的一次核验

[附录表 9](https://arxiv.org/pdf/2612.37240v2#page=27) 给出一段录音，人工标注有 1.52 秒重叠，30B 模型报了 1.60 秒。逐段求交，只有 **0.95 秒**落在相同位置。[按原始区间重算](/blogs/evaluation/overlap-recall/)还会看到，恰好被 0.6 秒门槛选中的那次长插话，只被覆盖了约 46%。挑选会议工具时，我会先查看这类片段，再决定能否接受自动生成的发言顺序。本文未运行模型或重测音频。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　按发言最少者占用的时长分组，逐场交叉统计人数错误、持续重叠漏检和分离错误，查看三项是否集中在同一个人身上。</p>

</div>
