---
layout: page
title: "技术报告 Qwen|Qwen-Image-3.5: From Generation to the 100th Edit"
description: "核对 12 段演示、两项互斥参数和一对原始 PNG。把一次编辑的逐像素测量与连续百轮的稳定性分开。"
model: Qwen
lang: zh-CN
date: 2026-12-31 00:00:00 +0800
permalink: /technical-reports/qwen-image-3-5/
---

<div class="prose" markdown="1">

[← Technical Reports]({{ '/technical-reports/' | relative_url }})

# {{ page.title | escape | replace: '|', '|<wbr>' }}

Qwen Team · [官方发布博客](https://qwen.ai/blog?id=qwen-image-3.5) · [研究动态](https://qwen.ai/research/rss) · [阿里云操作指南](https://www.alibabacloud.com/help/en/model-studio/qwen-image-edit-guide) · [API 参数](https://www.alibabacloud.com/help/en/model-studio/qwen-image-generation-and-editing-api-reference)

<div id="study" class="reading-point"></div>

一张夜间书展海报已经排好版。设计师只想把右上角的印章底色改成蓝绿色。**检查改色是否成功，可以看印章。检查模型有没有动过别处，要看印章以外的 280 多万个像素。**

阿里云指南恰好公开了这次修改前后的两张 PNG。按原始尺寸解码，右上角一个 384 × 240 的区域以外，2,856,960 个像素的 RGB 三个通道全部相同。这是一个可核查的局部编辑实例。它能给出多强的保证，还取决于怎样定义“别处”和“连续”。

本文按官方研究 RSS 的 2026 年 12 月 30 日 08:00 UTC 记发布日，阿里云两份文档也在当天更新。英文正文内嵌页眉另标 12 月 29 日。**资料类型为官方发布博客和接口说明**。截至 12 月 31 日，未找到 3.5 的独立技术论文、训练消融或内部架构图。

<div id="mechanism" class="reading-point"></div>

## 从一句改色指令到下一轮输入

**参考图。** 指南中的白天底图由 3.0 系列生成。第一轮用 3.5 换成夜景，同时改印章文字和三项日程。第二轮用第一轮的夜景作输入，只改印章底色。若拿白天底图作差，第一轮故意改掉的天空也会被计为误差。下图保留原尺寸，点图可以放大。

<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem">

{% include paper-figure.html id="qwen-image-3-5-edit-1" %}

{% include paper-figure.html id="qwen-image-3-5-edit-2" %}

</div>

**指令改写与选图。** 默认开启改写，3.5 用 agent 模式。多图时，服务以改写后排第一的图为底图。要确定底图身份，官方建议只传一张。复查时应保留每轮输入图、指令、改写设置和输出文件，尤其是下一轮实际读回的版本。

**一致性与透明度。** 参数 `consistent_edit` 默认关闭。开启时提供 RGB 参考图，沿用上次结果。另一项 `force_rgba` 强制输出带透明度的图。文档将两项设为互斥，因此“先调色再导出透明素材”要分开验收。导出后还需在深浅底色上核对边缘。

<div class="evidence-scroll" role="region" tabindex="0" aria-label="阿里云 API 文档，12 月 30 日版 · 编辑请求的输入限制与默认值">
  <table>
    <caption class="evidence-note"><a href="https://www.alibabacloud.com/help/en/model-studio/qwen-image-generation-and-editing-api-reference">阿里云 API 文档，12 月 30 日版 · 编辑请求的输入限制与默认值 ↗</a></caption>
    <thead><tr><th scope="col">模型</th><th scope="col">参考图张数</th><th scope="col">默认改写</th><th scope="col">编辑时可用 agent</th><th scope="col">一致性开关</th></tr></thead>
    <tbody>
      <tr><th scope="row">2.1 系列</th><td>1–10</td><td>direct</td><td>否</td><td>不适用</td></tr>
      <tr><th scope="row">3.0 系列</th><td>1–3</td><td>direct</td><td>否</td><td>不适用</td></tr>
      <tr><th scope="row">3.5</th><td>1–10</td><td>agent</td><td>是</td><td>默认关闭</td></tr>
    </tbody>
  </table>
</div>

<figure class="paper-figure request-flow" aria-label="根据阿里云 API 整理的多轮请求流程">
  <div style="display:grid;gap:.6rem;text-align:center;line-height:1.6">
    <div style="border:1px solid currentColor;padding:.65rem;border-radius:.5rem"><strong>输入</strong>　指令与参考图 → 可选提示改写 → 确定底图</div>
    <div aria-hidden="true">↓</div>
    <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.7rem">
      <div style="background:rgba(32,164,155,.12);border-top:3px solid #24988f;padding:.85rem .45rem"><strong>保留布局</strong><br>开启一致性编辑<br>传入 RGB 参考图<br>↓<br>把结果送回下一轮</div>
      <div style="background:rgba(84,135,224,.11);border-top:3px solid #527cce;padding:.85rem .45rem"><strong>导出透明素材</strong><br>关闭一致性编辑<br>强制输出 RGBA<br>↓<br>换底检查透明边缘</div>
    </div>
  </div>
  <figcaption><a href="https://www.alibabacloud.com/help/en/model-studio/qwen-image-generation-and-editing-api-reference">阿里云 API 文档 ↗</a> 本文整理的两种请求流程。两个开关也可以都关闭。图中只画客户端能控制的步骤。</figcaption>
</figure>

### 前代架构能解释什么

{% include paper-figure.html id="qwen-image-2-1-fig-4" caption="这是 2.1 论文的图 4，只作前代对照。注意参考图的条件路径和带噪目标的位置，图中没有 3.5 的一致性开关。" %}

[2.1 报告](/technical-reports/qwen-image-2-1/)把读图理解与保留图像细节分开。视觉语言模型读取合成在白底上的参考图和文字，VAE 提供实际图像潜变量，Causal-MMDiT 在这些条件下预测目标的速度场。透明度从图像路径传递。3.5 的输入上限也为十张，这个相同的数字无法证明它沿用了同一去噪器、缓存方案或训练方法。像素完全相同也不足以判定内部使用了哪种掩码。

<div id="comparison" class="reading-point"></div>

## 官方展示了多少条长序列

<div class="evidence-scroll" role="region" tabindex="0" aria-label="发布博客第 1 节 · 按展示顺序整理的 12 个项目，单位为编辑次数">
  <table>
    <caption class="evidence-note"><a href="https://qwen.ai/blog?id=qwen-image-3.5">发布博客第 1 节 · 按展示顺序整理的 12 个项目，单位为编辑次数 ↗</a></caption>
    <thead><tr><th scope="col">任务</th><th scope="col">示例一</th><th scope="col">次数</th><th scope="col">示例二</th><th scope="col">次数</th></tr></thead>
    <tbody>
      <tr><th scope="row">逐步绘制</th><td>检测模型发展图</td><td>52</td><td>青绿山水</td><td>53</td></tr>
      <tr><th scope="row">保留细节</th><td>逐字书信</td><td>158</td><td>蒙娜丽莎换装</td><td>500</td></tr>
      <tr><th scope="row">状态延续</th><td>亲子烘焙</td><td>100</td><td>推箱子</td><td>42</td></tr>
      <tr><th scope="row">跨步辨认</th><td>杂志</td><td>58</td><td>生态缸日历</td><td>365</td></tr>
      <tr><th scope="row">品牌应用</th><td>Whimsy</td><td>55</td><td>Made by Hand</td><td>55</td></tr>
      <tr><th scope="row">品牌应用</th><td>Las Manos</td><td>60</td><td>Cattle Farm</td><td>55</td></tr>
    </tbody>
  </table>
</div>

12 条里有 4 条达到 100 次，其中 3 条超过 100 次。这是展示序列的长度分布。博客没有给出尝试了多少条、重试如何处理、每一步允许改变的区域和逐轮误差。比如推箱子需要每一步都符合前一步的箱子位置，日历则可以只比较固定背景。把两类任务合成一个“百轮成功率”会丢掉关键条件。

## 第二轮海报究竟改了多大面积

<div class="evidence-scroll" role="region" tabindex="0" aria-label="本文复算 · 指南的夜景与蓝绿色印章两张图，1536 × 1920，RGB 8 位，原位比较">
  <table>
    <caption class="evidence-note"><a href="https://www.alibabacloud.com/help/en/model-studio/qwen-image-edit-guide">本文复算 · 指南的夜景与蓝绿色印章两张图，1536 × 1920，RGB 8 位，原位比较 ↗</a></caption>
    <thead><tr><th scope="col">统计对象</th><th scope="col">像素总数</th><th scope="col">任一通道变化</th><th scope="col">变化占全图</th></tr></thead>
    <tbody>
      <tr><th scope="row">全图</th><td>2,949,120</td><td>32,719</td><td>1.10945%</td></tr>
      <tr><th scope="row">右上角四分之一宽、八分之一高</th><td>92,160</td><td>32,719</td><td>1.10945%</td></tr>
      <tr><th scope="row">其余区域</th><td>2,856,960</td><td>0</td><td>0%</td></tr>
    </tbody>
  </table>
</div>

按像素记最大通道绝对差，严格大于零就算变化。将阈值提到 8，仍有 22,409 个像素变化。两张图无需缩放或配准。区域按看过样例后的画面布局选取，包含印章之外的留白。**框外零变化不能保证框内的文字原样保留**，也无法估计关闭开关后的差异。详见[复算过程、阈值表与掩码设计](/blogs/evaluation/iterative-edit-audit/)。

<div id="open-question" class="reading-point"></div>

<p class="test-idea"><strong>待验证的实验</strong>　固定一批原图，预先标注允许改色的底纹和必须保留的文字。只改变一致性开关，每次都把各自上轮图传回。分别在第 1、10、50、100 轮统计目标达成率、文字完全匹配率和保护区变化率，并公开所有中途失败序列。此次仅分析公开文件，没有调用生成接口。</p>

原始指南、API 文档、研究订阅和 PNG 已随源码归档。英文博客另存网页正文，去掉了媒体链接的临时签名参数。训练与评测的可公开参照见 [InstructPix2Pix](/blogs/computer-vision/instructpix2pix/) 和 [MagicBrush](/blogs/evaluation/magicbrush/)。

</div>
