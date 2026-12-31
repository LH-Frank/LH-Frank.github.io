---
layout: page
title: "技术报告 Baram|Baram Technical Report: Real-Time Audio-Driven Talking-Avatar Video Generation"
description: "对齐单卡去噪、视频解码和三路接收的时钟，再用 282 个动作样例与 408 次人评解释质量代价。"
model: Baram
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /technical-reports/baram/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape | replace: '|', '|<wbr>' }}

Geonsu Lee 等，Neosapience · 2026 年 12 月 29 日提交，30 日公告 · [arXiv:2612.46015v1](https://arxiv.org/abs/2612.46015v1) · [报告 PDF](https://arxiv.org/pdf/2612.46015v1)

<div id="study" class="reading-point"></div>

在一张 H100 上，Baram 的扩散网络用 92 毫秒就能生成可播放 480 毫秒的画面。换到三路同时服务，接收端热启动要等 1.64 秒才见到第一帧。这两个数字可以同时成立。前一个只量生成环节的稳态工作，后一个把缓冲和交付也算进来。

Neosapience 的技术报告追踪了这两条时间线，还留下了一组值得细读的反例。拿掉编译和缓存复用等优化后，同一学生模型虽然能更早拿到所需音频，生成整段视频反而更慢。做实时数字人时，要把**等待多少输入、生成一段花多久、观众何时看到**分开测。

<div id="mechanism" class="reading-point"></div>

## 让语音驱动脸，让历史保住动作

{% include paper-figure.html id="baram-fig-2" %}

**先找出谁在说话。** VideoSF 先做语音分段、人脸跟踪和音画同步检查，再裁人物、测运动和画面质量，最后检测可见文字。棚拍使用 SyncNet，网络视频还要用带语音活动掩码的同步模型过滤多人说话片段。质量分存入目录，改筛选条件不需要重新解码整个来源库。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 3 · 25 个真人视频来源，累计保留率以处理后总时长为分母。k、M 沿用原表近似计数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=12">表 3 · 25 个真人视频来源，累计保留率以处理后总时长为分母。k、M 沿用原表近似计数 ↗</a></caption>
    <thead><tr><th scope="col">流程</th><th scope="col">片段数</th><th scope="col">小时</th><th scope="col">时长保留率</th></tr></thead>
    <tbody>
      <tr><th scope="row">完成初步处理</th><td>2.55M</td><td>5,580</td><td>100.0%</td></tr>
      <tr><th scope="row">适合竖屏</th><td>916k</td><td>1,900</td><td>34.1%</td></tr>
      <tr><th scope="row">质量筛选后</th><td>468k</td><td>1,000</td><td>18.0%</td></tr>
      <tr><th scope="row">重新提取并登记</th><td>454k</td><td>987</td><td>17.7%</td></tr>
      <tr><th scope="row">再次筛选入库</th><td>421k</td><td>920</td><td>16.5%</td></tr>
    </tbody>
  </table>
</div>

另有约 11.2k 段动画、30 小时。合计约 950 小时。表 1 的 17.6% 是第一阶段后半程对动画过采样后的比例，素材时长占比只有约 3.2%。这两者又和蒸馏时 4,000 条教师轨迹里动画占一半不同。

{% include paper-figure.html id="baram-fig-8" %}

**图像和历史。** Wan2.2-TI2V-5B 的 VAE 在空间每轴压缩 16 倍，随后每 2 × 2 格合成一枚 token。480 × 832 得到 15 × 26 = 390 个位置。训练中带历史的 45 帧窗口编码成 12 个潜帧。首位放清晰参考图，接着两位来自上一窗口末 9 帧的重编码并加少量噪声，余下 9 位生成 36 帧。损失只计算待生成部分。首个窗口没有这段历史，推理时另用两位干净条件和十位生成位置。

**声音和文字。** 文本经 umT5-XXL 表示，控制挥手、举物等动作。每个 Transformer 块在文字交叉注意力后增加音频分支。每个普通潜帧只读四帧语音，每帧来自 wav2vec 2.0 的 13 组特征。脸外位置屏蔽该分支的直接更新。详见[音频模块和口型选点](/blogs/multimodal/baram-audio/)。

{% include paper-figure.html id="baram-fig-7" %}

**训练分两路收尾。** 先用低秩适配和完整图块嵌入做领域适配，再冻结已有网络训练 1.14B 新参数。之后从同一个双向模型出发，一路用[轨迹回归与分布匹配](/blogs/computer-vision/baram-distillation/)训练三步学生，另一路用 [Flow-GRPO](/blogs/alignment/baram-flow-grpo/)训练注意力增量。最后合并两路结果，在线服务只维护参考块和前一运动块。[周期性读取参考图](/blogs/long-context/baram-reference/)用于抑制长时间漂移。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 5 · 只计产生最终权重的训练运行，墙钟时间与 GPU 小时按原表取整">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=19">表 5 · 只计产生最终权重的训练运行，墙钟时间与 GPU 小时按原表取整 ↗</a></caption>
    <thead><tr><th scope="col">阶段</th><th scope="col">硬件</th><th scope="col">墙钟小时</th><th scope="col">GPU 小时</th></tr></thead>
    <tbody>
      <tr><th scope="row">领域适配</th><td>24 × B200</td><td>267</td><td>6,399</td></tr>
      <tr><th scope="row">音频训练前段</th><td>24 × B200</td><td>94</td><td>2,260</td></tr>
      <tr><th scope="row">音频训练续段</th><td>8 × B300</td><td>354</td><td>2,835</td></tr>
      <tr><th scope="row">轨迹回归与分布匹配</th><td>8 × B300</td><td>85</td><td>683</td></tr>
      <tr><th scope="row">强化学习</th><td>8 × B300</td><td>42</td><td>334</td></tr>
    </tbody>
  </table>
</div>

表内合计 12,511 GPU 小时，最后两行占约 8.1%。两代 GPU 的每小时算力和价格不同，而且这里没有计入失败尝试和数据准备，不能据此给出全项目成本。

<div id="comparison" class="reading-point"></div>

## 把 62.14 倍放回对应的计时区间

{% include paper-figure.html id="baram-fig-17" %}

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 6 节选 · 单张 H100，稳态每 12 帧的扩散网络均值。实时因子 RTF = 耗时 ÷ 480 毫秒">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=20">表 6 节选 · 单张 H100，稳态每 12 帧的扩散网络均值。实时因子 RTF = 耗时 ÷ 480 毫秒 ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">毫秒 ↓</th><th scope="col">网络 RTF ↓</th><th scope="col">相对教师</th></tr></thead>
    <tbody>
      <tr><th scope="row">多步双引导教师</th><td>5717.397</td><td>11.91</td><td>1.00×</td></tr>
      <tr><th scope="row">三步学生，双向 BF16</th><td>465.508</td><td>0.970</td><td>12.28×</td></tr>
      <tr><th scope="row">三步分块学生，BF16 直接执行</th><td>245.219</td><td>0.511</td><td>23.32×</td></tr>
      <tr><th scope="row">加逐块编译</th><td>122.349</td><td>0.255</td><td>46.73×</td></tr>
      <tr><th scope="row">再加 FP8 和图回放等</th><td>103.098</td><td>0.215</td><td>55.46×</td></tr>
      <tr><th scope="row">再复用末步键值</th><td>92.015</td><td>0.192</td><td>62.14×</td></tr>
    </tbody>
  </table>
</div>

分子和分母分属不同模型、采样器与执行配置。只在分块学生内部比，245.219 ÷ 92.015 约为 2.66。表 7 单独测解码，BF16 用 39.485 毫秒，量化部分卷积并编译后处理为 31.548 毫秒。服务时可重叠执行，简单相加也得不到端到端时延。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 12 · 不限速生成加解码。RTF 小于 1 表示总用时短于片长，首帧为解码端秒数">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=28">表 12 · 不限速生成加解码。RTF 小于 1 表示总用时短于片长，首帧为解码端秒数 ↗</a></caption>
    <thead><tr><th scope="col">配置</th><th scope="col">路数</th><th scope="col">平均 RTF</th><th scope="col">P95 RTF</th><th scope="col">首帧冷 / 热</th></tr></thead>
    <tbody>
      <tr><th scope="row">H100 整卡</th><td>1</td><td>0.293</td><td>0.294</td><td>0.17 / 0.33</td></tr>
      <tr><th scope="row">H100 MIG</th><td>3</td><td>0.896</td><td>0.910</td><td>0.42 / 0.84</td></tr>
      <tr><th scope="row">RTX PRO 6000 整卡</th><td>1</td><td>0.382</td><td>0.387</td><td>22.06 / 1.90</td></tr>
      <tr><th scope="row">RTX PRO 6000 MPS</th><td>3</td><td>0.930</td><td>0.961</td><td>24.53 / 3.96</td></tr>
    </tbody>
  </table>
</div>

H100 的冷启动从服务发出 READY 计时，排除了加载和编译，MIG 的这段准备需要 1,442 至 1,807 秒。另一平台把首次请求的编译也计入。冷启动两列不能直接拿来排硬件快慢。H100 热启动从共同准入时刻起算，与冷启动起点也不同。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 13 · 三路重叠、按播放节奏接收。首帧含 1 秒发送端预留，欠载按 100 毫秒播放余量统计">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=29">表 13 · 三路重叠、按播放节奏接收。首帧含 1 秒发送端预留，欠载按 100 毫秒播放余量统计 ↗</a></caption>
    <thead><tr><th scope="col">分配方式</th><th scope="col">接收帧率</th><th scope="col">丢帧 / 重复</th><th scope="col">欠载事件 ↓</th><th scope="col">首帧冷 / 热，秒</th></tr></thead>
    <tbody>
      <tr><th scope="row">H100 MIG</th><td>25.00</td><td>0 / 0</td><td>0</td><td>1.64 / 1.64</td></tr>
      <tr><th scope="row">RTX PRO 6000 MPS</th><td>25.00</td><td>0 / 0</td><td>4</td><td>26.28 / 4.12</td></tr>
    </tbody>
  </table>
</div>

两行的呈现时间戳间隔 P95 和最大值都是 40 毫秒。但第二行实际到达间隔最大 148.9 毫秒，四次欠载共 137 毫秒。文件里预定的播放时间与帧送达的时间不同。若要承诺不卡顿，应同时检查到达间隔和缓冲耗尽。

## 观众喜欢的动作和自动评分能对上吗

作者用 190 张参考图组织 282 个动作样例，覆盖说话、挥手、操作物品等七类动作。四个系统都有输出的为 183 例，另外 99 例只比两家可用的本地系统。身份和嘴形只在相应人物及检测条件成立时打分。原始人像有一部分参与过选点，测试指令与音频另配。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 15 节选 · 四系统组 183 例，各列只用该指标共同有效的片段。最后一行为研究采样器参考">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=34">表 15 节选 · 四系统组 183 例，各列只用该指标共同有效的片段。最后一行为研究采样器参考 ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">身份 ↑</th><th scope="col">口型 C ↑</th><th scope="col">口型 D ↓</th><th scope="col">抖动 GMI ↓</th><th scope="col">人体结构 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">LongCat-Video-Avatar</th><td>0.805</td><td>8.48</td><td>7.69</td><td>0.463</td><td>0.909</td></tr>
      <tr><th scope="row">服务 A</th><td>0.814</td><td>5.62</td><td>9.70</td><td>0.277</td><td>0.923</td></tr>
      <tr><th scope="row">服务 B</th><td>0.860</td><td>—</td><td>—</td><td>0.244</td><td>0.908</td></tr>
      <tr><th scope="row">Baram 服务版</th><td>0.829</td><td>8.47</td><td>7.16</td><td>0.403</td><td>0.869</td></tr>
      <tr><th scope="row">第二阶段教师</th><td>0.773</td><td>8.45</td><td>7.08</td><td>0.624</td><td>0.863</td></tr>
    </tbody>
  </table>
</div>

身份是 ArcFace 特征余弦。SyncNet 的 C 衡量最佳对齐有多突出，D 是最佳对齐距离。服务 B 没有使用源音频。GMI 测高频全局晃动，人体结构统计通过异常检测的比例。与 LongCat 相比，[表 30](https://arxiv.org/pdf/2612.46015v1#page=50)的两两有效样例上 Sync-C 差值区间为 [−0.10, 0.09]，Sync-D 为 [−0.60, −0.46]，人体结构为 [−0.065, −0.019]。嘴形距离改善的同时，人体结构表现更弱。两两有效集合可能比表 15 的共同集合更大。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="表 16 · 静音人评，单位 %。总胜分中平局各得一半，末两列为未被标记相应缺陷的比例">
  <table>
    <caption class="evidence-note"><a href="https://arxiv.org/pdf/2612.46015v1#page=35">表 16 · 静音人评，单位 %。总胜分中平局各得一半，末两列为未被标记相应缺陷的比例 ↗</a></caption>
    <thead><tr><th scope="col">系统</th><th scope="col">总胜分和 95% 区间 ↑</th><th scope="col">未漏做动作 ↑</th><th scope="col">手部无异常 ↑</th></tr></thead>
    <tbody>
      <tr><th scope="row">Baram</th><td>69.1 [64.2, 74.5]</td><td>82.8</td><td>91.7</td></tr>
      <tr><th scope="row">LongCat</th><td>63.2 [56.9, 69.9]</td><td>65.7</td><td>96.6</td></tr>
      <tr><th scope="row">服务 A</th><td>49.3 [44.9, 53.9]</td><td>73.5</td><td>91.2</td></tr>
      <tr><th scope="row">服务 B</th><td>18.4 [14.0, 22.8]</td><td>34.8</td><td>99.0</td></tr>
    </tbody>
  </table>
</div>

52 个样例、52 位评审，筛选后保留 34 人，每个问题有 408 次判断。总胜分汇总三个对手。直接面对 LongCat 时，Baram 只有 **47.8% [35.3, 60.3]**，看不出明确优势。评审看的是静音视频，不能用它确认音画同步。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　让两套本地模型在相同输入长度、相同启动边界下走完整接收链路。逐例记录首帧、欠载和动作遗漏，再让评审分别观看有声与静音版本。本文复核论文数字，未重跑训练、推理或硬件测试。</p>

</div>
