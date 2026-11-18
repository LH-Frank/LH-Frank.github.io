# 个人主页架构

这是林骅的 Jekyll 静态站点。Jekyll 在构建时合并 YAML 数据、Liquid 模板与 Markdown，生成 HTML，并将浏览器使用的资源复制到 `_site/`。

## 首页内容与源码

[首页模板](../index.html)先渲染 About Me，然后按[站点配置](../_config.yml)的 `links` 顺序渲染其余六个板块。`links[].section` 对应首页的锚点 ID 和[首页数据](../_data/profile.yml)的板块键。模板使用 `entries` 渲染条目，条目为空时显示 `empty`，同时配置 `links[].archive` 和 `archive_label` 时显示归档入口。

| 首页板块 | 当前展示 | 内容来源与归档 |
| --- | --- | --- |
| About Me `/#about-me` | Hua Lin、个人简介、头像、Email 和 GitHub | [_config.yml 的 owner](../_config.yml)、[profile.yml 的 summary](../_data/profile.yml)、[头像](../assets/images/hualin.jpg) |
| Publications `/#publications` | 出版物空状态 | [profile.yml 的 publications](../_data/profile.yml)、[出版物归档](../pages/publications.md) `/publications/` |
| Projects `/#projects` | Personal Website 项目和仓库链接 | [profile.yml 的 projects](../_data/profile.yml) |
| Awards `/#awards` | CCPC 全国邀请赛金牌、ICPC 亚洲区域赛银牌及 All awards 链接 | [profile.yml 的 awards](../_data/profile.yml)、[获奖归档](../pages/awards.md) `/awards/` |
| Experience `/#experience` | 经历空状态 | [profile.yml 的 experience](../_data/profile.yml) |
| Technical Reports `/#technical-report` | 技术报告空状态 | [profile.yml 的 technical-report](../_data/profile.yml) |
| Blog `/#blog` | RankCLIP 和 LoCoRE 两篇论文笔记及 All posts 链接 | [profile.yml 的 blog](../_data/profile.yml)、[博客归档](../pages/blogs.md) `/blogs/` |

Publications 归档目前通过 `/publications/` 直接访问，首页该板块仅展示空状态。Awards 归档维护完整的竞赛与奖学金列表，首页维护精选条目。Blog 板块与博客归档共用 `blog.entries`。

## 归档、论文笔记与公共组件

| 页面或组件 | 源码与职责 |
| --- | --- |
| RankCLIP 论文笔记 | [正文](../blogs/PaperReview/20251026-RankCLIP/RankCLIP.md)、[正文图表](../blogs/PaperReview/20251026-RankCLIP/FIG/)、[论文原文](references/RankCLIP.pdf)。路由为 `/blogs/PaperReview/20251026-RankCLIP/RankCLIP/`。 |
| LoCoRE 论文笔记 | [正文](../blogs/PaperReview/20251026-LoCoRE/LoCoRE.md)、[正文图表](../blogs/PaperReview/20251026-LoCoRE/FIG/)、[论文原文](references/LoCoRE.pdf)。路由为 `/blogs/PaperReview/20251026-LoCoRE/LoCoRE/`。 |
| 404 页面 | [pages/404.html](../pages/404.html)，通过 Front Matter 的 `permalink` 生成 `/404.html`。 |
| 页面布局 | [page.html](../_layouts/page.html) 包裹首页、归档、笔记和 404。首页使用独立的正文容器，内页在正文旁渲染[作者侧栏](../_includes/author-bio.html)，展示头像、Email 和 GitHub。 |
| 站点标题与导航 | [navigation.html](../_includes/navigation.html) 使用 `site.title` 和 `site.links`。首页点击 `#section`，内页点击 `/#section` 返回首页对应板块。[profile-navigation.js](../assets/js/profile-navigation.js) 根据首页 URL 的锚点更新导航的 `aria-current`。 |
| 浏览器标题、图标和样式 | [head.html](../_includes/head.html) 输出标题、页面元信息和图标引用，先加载[基础样式](../assets/css/main.css)，再加载[深色主题与响应式样式](../assets/css/profile.css)。[IcoMoon 字体](../assets/fonts/)为内页作者侧栏提供图标。 |
| 页脚 | [footer.html](../_includes/footer.html) 展示版权年份、作者名、GitHub Pages、Jekyll、Minimal Mistakes 及源码仓库入口。 |

## 目录与维护入口

```text
index.html          首页入口
pages/              出版物、获奖、博客归档和 404 页
blogs/PaperReview/  按论文归类的笔记正文和图表
_data/              首页与博客列表的结构化数据
_layouts/           Jekyll 页面布局
_includes/          共享导航、页面头部、作者侧栏和页脚
assets/
  css/              浏览器使用的样式
  js/               首页锚点导航脚本
  images/           头像和可选社交图标
  fonts/            基础样式引用的字体
  less/             基础样式的 LESS 源文件
docs/               架构文档和论文原文
```

- 更改姓名、头像或联系方式时编辑 [_config.yml](../_config.yml)。头像文件也用作浏览器标签页和 Apple 触屏图标。
- 更改首页简介或条目时编辑 [profile.yml](../_data/profile.yml)。修改板块顺序时同步检查 [首页模板](../index.html)对首项 About Me 的约定。
- 更新完整的获奖与出版物列表时编辑[获奖归档](../pages/awards.md)或[出版物归档](../pages/publications.md)。需要首页展示的条目也写入 [profile.yml](../_data/profile.yml)。
- 新增论文笔记时在 [blogs/PaperReview/](../blogs/PaperReview/) 下建立主题目录，为正文指定唯一的 `permalink`，按生成页的路径核对 `FIG/` 相对引用，再更新 [profile.yml](../_data/profile.yml) 的 `blog.entries`。首页与博客归档会同时更新。

## 构建与部署

在仓库根目录执行以下命令。依赖版本见 [Gemfile](../Gemfile) 和 [Gemfile.lock](../Gemfile.lock)，本地 Jekyll 版本为 4.4.1。

```powershell
bundle install
bundle exec jekyll serve
```

默认预览地址为 `http://localhost:4000/`。修改 [_config.yml](../_config.yml) 后重启预览。执行 `bundle exec jekyll build` 可单独构建到 `_site/`。Jekyll 通过 `exclude` 将 `docs/`、`README.md` 和 `assets/less/` 留在源码仓库。[页面布局](../_layouts/page.html) 加载 Counter.dev 和 Google Analytics 统计脚本。

站点 URL 在 [_config.yml](../_config.yml) 中配置为 `https://lh-frank.github.io`。[CNAME](../CNAME) 仍记录 `caihanlin.com`，GitHub Pages 实际发布来源和域名绑定状态待核实。
