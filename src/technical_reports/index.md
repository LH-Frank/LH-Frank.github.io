---
layout: page
title: Technical Reports
permalink: /technical-reports/
---

# {{ page.title }}

{% assign section = site.data.profile["technical-report"] %}
{% assign reports = section.entries | sort: "date" | reverse %}
{% assign groups = reports | group_by_exp: "report", "report.model | default: 'Other'" %}
{% include archive.html label="Model" groups=groups total=reports.size %}
