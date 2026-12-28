# 个人主页架构

这是林骅的 Jekyll 静态站点。Jekyll 在构建时合并 YAML 数据、Liquid 模板与 Markdown，生成 HTML，并将浏览器使用的资源复制到 `_site/`。

## 页面与导航

About Me 独占根路径。七个分类的入口均在 `src/` 下，公开地址由入口文件的 `permalink` 指定。

| 标签 | 页面入口 | 访问路径 |
| --- | --- | --- |
| About Me | [个人介绍](../src/about_me/index.html) | `/` |
| Publications | [出版物列表](../src/publications/index.md) | `/publications/` |
| Projects | [项目列表](../src/projects/index.md) | `/projects/` |
| Awards | [竞赛与奖学金](../src/awards/index.md) | `/awards/` |
| Experience | [个人经历](../src/experience/index.md) | `/experience/` |
| Technical Reports | [技术报告](../src/technical_reports/index.md) | `/technical-reports/` |
| Blog | [博客索引](../src/blog/index.md) | `/blogs/` |

在 [_config.yml](../_config.yml) 的 `links` 中维护菜单顺序、标题和目标路径。[导航模板](../_includes/navigation.html) 在构建时生成链接，使用当前页面路径设置选中状态。

## 内容与共享资源

旧首页的 `/#blog`、`/#technical-report` 等书签由首页脚本跳转至对应的独立栏目。关闭 JavaScript 时仍可直接使用顶部导航。

GitHub Pages 从 main 分支根目录构建。本站本地使用 Jekyll 4.4.1，远端构建日志显示 Jekyll 3.10.0。为兼容两个版本，参与博客排序的页面日期统一写为带时区的完整时间戳，例如 `date: 2026-12-13 00:00:00 +0800`。技术报告列表单独对 YAML 日期字符串排序。

- 姓名、头像和联系方式由站点配置提供。简介、研究兴趣、出版物、项目、经历和技术报告使用 [profile.yml](../_data/profile.yml)。奖项在对应分类的 Markdown 中维护。
- [页面布局](../_layouts/page.html) 载入共享导航、页脚和 [样式](../assets/css/profile.css)。首页展示个人介绍与研究兴趣，分类页使用作者侧栏，文章使用单栏排版。[站点脚本](../assets/js/site.js) 负责主题切换和首页点阵，导航与文章内容均由构建生成。
- [博客索引](../src/blog/index.md) 合并 `site.posts` 与使用 [post 布局](../_layouts/post.html) 的旧页面，按日期倒序排列。[新文章](../src/blog/_posts/) 使用 `YYYY-MM-DD-slug.md`，生成 `/blogs/YYYY/MM/DD/slug/`。写作示例见 [README](../README.md#写博客)。
- [论文笔记](../blogs/PaperReview/) 保留原有永久链接和相对图表路径。[参考论文](references/) 随架构文档保存在源码仓库。
- [404 页面](../pages/404.html) 的公开地址为 `/404.html`。

技术报告按 `src/technical_reports/<Model>/<报告名称>/` 归档，由 profile.yml 索引。论文博客按 `src/blogs/<模块>/<论文名称>/` 归档，使用 post 布局，由现有博客入口收录。两者均以 index.md 为正文，reference/ 只保存原始资料，构建时排除。首篇 [Qwen 4 技术解读](../src/technical_reports/Qwen/Qwen4-35B-A3B/index.md) 保留 `/technical-reports/qwen4-35b-a3b/`，关联文章使用 `/blogs/base-model/<slug>/`。

## 论文原图与实验数据

报告与博客共用一套正文组件。每个研究问题在正文里就近说明动机、模块和实验。图紧邻它解释的处理步骤，表放在使用该组结果的实验段落中。已报告的结果、按表复算的量和拟议实验分开标明。

- 将论文或报告中的原图按原页边界截取到 [assets/figures/](../assets/figures/)，网页图表沿用发布方原图。用 [paper_figures.yml](../_data/paper_figures.yml) 记录文件、固有宽高、图注、原始版本和页码或网页地址。同一原图在不同文章中复用同一条记录。原文未公开架构时写明可核对的系统边界，说明使用的是流程、公式、评测图还是相关工作。
- 在 Markdown 独立段落中调用 `{% include paper-figure.html id="agent-venus-fig-2" %}`，可用 `caption` 说明此处应关注的细节。[图表模板](../_includes/paper-figure.html) 把图注链接到原始来源。点击图片可[放大查看](../assets/js/paper-viewer.js)，禁用脚本时链接直达原图。
- 简短数据用 Markdown 表格，宽表可放在 `class="evidence-scroll"` 的可聚焦区域中。表题写明原表编号、指标单位、方向与比较条件。正文交代基线、更改的变量和未控制的因素。保留原始得分精度，另列估读或换算。
- 在正文对应段落前分别放置 `<div id="study" class="reading-point"></div>` 以及 `mechanism`、`comparison`、`open-question` 三个同类书签。页面布局据此加载[阅读样式](../assets/css/study.css)并生成四个跳转入口。现有文章地址和书签有效，导航不依赖脚本。

## 构建与部署

在仓库根目录执行以下命令。依赖版本见 [Gemfile](../Gemfile) 和 [Gemfile.lock](../Gemfile.lock)，本地 Jekyll 版本为 4.4.1。

```powershell
bundle install
bundle exec jekyll serve
```

默认预览地址为 `http://localhost:4000/`。修改 [_config.yml](../_config.yml) 后重启预览。执行 `bundle exec jekyll build` 可单独构建到 `_site/`。Jekyll 通过 `exclude` 将 `docs/`、`README.md` 和 `assets/less/` 留在源码仓库。[页面布局](../_layouts/page.html) 加载 Counter.dev 和 Google Analytics 统计脚本。

站点 URL 在 [_config.yml](../_config.yml) 中配置为 `https://lh-frank.github.io`。[CNAME](../CNAME) 仍记录 `caihanlin.com`，GitHub Pages 实际发布来源和域名绑定状态待核实。
