---
layout: page
permalink: /blogs/
title: Blog
---

# Blog

{% assign reviews = site.pages | where: "layout", "post" %}
{% assign posts = site.posts | concat: reviews | sort: "date" | reverse %}
{% assign groups = posts | group_by_exp: "post", "post.module | default: post.topic | default: 'Other'" %}
{% include archive.html label="Module" groups=groups total=posts.size %}
