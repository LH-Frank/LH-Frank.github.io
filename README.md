# LH-Frank.github.io

林骅的个人主页。站点使用 Jekyll 构建，仓库结构、页面源文件及本地预览方法见 [个人主页架构](docs/architecture.md)。

## 写博客

在 [src/blog/_posts/](src/blog/_posts/) 新建 UTF-8 文件，文件名用 `YYYY-MM-DD-文章名.md`，例如 `2026-12-13-first-note.md`。直接写 Markdown 即可。

```markdown
# 我的第一篇心得

今天读论文时，有个问题值得记下来。

## 一个小实验

这里放实验过程和结果。
```

运行 `bundle exec jekyll serve` 后打开 [博客列表](http://localhost:4000/blogs/)。每次构建都会按日期倒序收录文章，示例地址为 `/blogs/2026/12/13/first-note/`。文章以一级标题开头时，列表和浏览器标签也使用该标题。没有一级标题时使用配置中的标题或文件名。

需要摘要、分类或公式时，可以在文件开头加以下内容，正文从段落或二级标题开始。

```yaml
---
title: "我的第一篇心得"
description: "记录一次实验和两个问题。"
topic: 随笔
math: true
---
```

- 图片可放在 `src/blog/images/`，正文用 `![示意图](/src/blog/images/figure.png)` 引用。
- 支持表格、引用和带语言标记的围栏代码块。启用公式后，用 `$$x_i$$` 写行内公式。独立公式前后留空行，两个 `$$` 分别单独占一行。公式显示需要加载 MathJax。
- 草稿在配置头里加 `published: false`。当前站点也会构建未来日期的文章。
