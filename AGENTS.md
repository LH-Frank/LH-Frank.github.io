# 个人主页开发协议

本协议适用于整个 Jekyll 仓库。维护前先读 [项目架构](docs/architecture.md)。下表列出分类页的源码目录和访问地址。

## 页面与导航

每个导航分类在 `src/` 下拥有一个子目录，存放页面入口、分类正文及专用资源。入口文件使用带有 Jekyll Front Matter 的 Markdown 或 HTML，通过 `permalink` 指定公开地址。导航顺序如下。

| 标签 | 源码目录 | 公开地址 |
| --- | --- | --- |
| About Me | `src/about_me/` | `/` |
| Publications | `src/publications/` | `/publications/` |
| Projects | `src/projects/` | `/projects/` |
| Awards | `src/awards/` | `/awards/` |
| Experience | `src/experience/` | `/experience/` |
| Technical Reports | `src/technical_reports/` | `/technical-reports/` |
| Blog | `src/blog/` | `/blogs/` |

- About Me 是独立主页，展示姓名、头像、简介与联系方式。其他六个分类各自在自己的展示页维护完整内容。
- 在 `_config.yml` 的 `links` 中维护标签、顺序和目标路径。`_includes/navigation.html` 使用普通链接和 Liquid 的 `relative_url` 生成站内地址。从任意页面点击 Publications 都应打开 `/publications/`，支持刷新、直接访问和浏览器后退。
- 按页面路径标记选中的标签。分类入口使用 `aria-current="page"`，导航可通过键盘操作，关闭 JavaScript 后仍能切换页面。
- 迁移时将首页与归档入口移入对应分类目录，每个公开地址只保留一个生成来源。沿用已有的出版物、奖项、博客及文章永久链接，移动笔记时同步核对正文图表的相对路径。

## 目录职责

| 路径 | 维护内容 |
| --- | --- |
| `docs/` | 项目架构、目录职责与构建说明。`docs/references/` 已存放参考论文，整个目录由 Jekyll 排除发布。 |
| `src/<分类>/` | 分类页源码及该分类独享的图片、附件等资源。分类目录统一使用小写英文，多词以下划线连接。 |
| `assets/` | 跨页面共享的 CSS、JavaScript、图片和字体。`assets/less/` 为样式源文件。 |
| `_data/` | 多处复用的结构化数据。现有简介、项目和博客索引在 `profile.yml`。 |
| `_layouts/`、`_includes/` | 共享布局、导航、页面头部、作者侧栏和页脚。 |
| `_config.yml` | 站点信息、作者资料、导航和构建配置。 |
| `_site/` | 本地生成的静态站点。修改源码后重新构建。 |

新增分类时同步更新目录、导航和架构文档。`pages/` 维护 404 页面，`blogs/PaperReview/` 保存已有笔记与图表。

## 技术报告与论文博客归档

- 论文博客的 Front Matter 统一使用不加引号的完整时间戳，例如 `date: 2026-12-13 00:00:00 +0800`。GitHub Pages 的 Jekyll 3.10 在合并博客索引时无法直接比较仅含日期的 Date 和含时区的 Time。

- 界面按 Model 和 Module 分组。报告条目填写 `model`，博客使用 `topic` 表示模块，保留历史主题时另填 `module`。名称与目录对应，筛选项和计数由模板生成。

- 技术报告使用 `src/technical_reports/<Model>/<报告名称>/index.md`。按模型家族分组，例如 Qwen、Minimax、GPT。在同级 `reference/` 保存报告原文，并在 `_data/profile.yml` 的 `technical-report.entries` 登记标题、日期、摘要和永久链接。
- 论文博客使用 `src/blogs/<模块>/<论文名称>/index.md`。模块可用 Base Model、Alignment 等，论文目录使用可识别的论文名或简称。在同级 `reference/` 保存论文原文。正文设置 `layout: post`、标题、日期、模块、摘要和唯一的 `/blogs/...` 永久链接，由 `src/blog/index.md` 自动收录。保留既有博客入口和历史文章地址。
- 原文优先用作者或出版方公开的 PDF，网页资料保存原始文件。正文标注来源和版本，区分直接证据、相关工作与个人推断。若尚无独立报告，明确标注模型卡和前代报告的身份。引用链接不能代替原文归档。
- 论文解读应说明领域问题、方案动机、实验对照为什么这样设置以及结果能支持哪些判断。自行设计的实验要注明未执行。
- `reference/` 仅用于源码归档。构建后确认原文未进入 `_site/`，并检查索引、正文及交叉链接。

## 包依赖与本地开发

使用 Ruby 和 Bundler 管理依赖。`Gemfile` 声明直接依赖，`Gemfile.lock` 固定解析结果。当前锁定 Jekyll 4.4.1，锁文件记录 Bundler 2.7.2。保留 Gemfile 对 Windows、JRuby 的平台限定，包括时区数据、Windows 文件监听和 JRuby 的 HTTP 解析依赖。调整依赖时一并核对清单和锁文件。

在仓库根目录执行：

```powershell
bundle install
bundle exec jekyll build
bundle exec jekyll serve
```

打开 `http://localhost:4000/` 预览。修改 `_config.yml` 后重启预览服务。

## 页面改造验收

1. 构建成功且没有目标路径冲突；表中七个地址均可直接打开并刷新。
2. 从首页点击 Publications，地址变为 `/publications/`，正文显示出版物。点击 About Me 返回 `/`，首页只展示个人介绍。
3. 从内页切换其余标签，核对目标页标题、选中状态和键盘焦点；在窄屏下逐项确认所有标签可达。
4. 打开既有博客文章和图表，核对资源地址；将实际落地的目录和路由写回 `docs/architecture.md`。
