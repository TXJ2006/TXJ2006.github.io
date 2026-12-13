{% extends '_layout.swig' %}
{% block title %}Blog | {{ title }}{% endblock %}
{% block page_class %}page-journal{% endblock %}
{% block section_styles %}<link rel="stylesheet" href="/css/journal.css?v=2">{% endblock %}
{% block content %}
<h1 class="sr-only">Blog</h1>
{% for film in site.data.films %}
<article class="film-essay" id="{{ film.id }}">
  <h2 class="sr-only" id="{{ film.id }}-title">{{ film.title | escape }}</h2>
  <div class="film">
    <video aria-labelledby="{{ film.id }}-title" controls playsinline preload="none" width="1920" height="1080"
      poster="/media/blog/{{ film.id }}.jpg" src="/media/blog/{{ film.id }}.mp4"></video>
    <button class="film-start" hidden aria-label="播放 {{ film.title | escape }}">
      <span><i class="fa fa-play" aria-hidden="true"></i> {{ film.duration }}</span>
    </button>
  </div>
  <p class="film-fallback" hidden><a href="/media/blog/{{ film.id }}.mp4">打开视频文件</a></p>
</article>
{% endfor %}
<section class="journal-section" id="lectures">
  <header><h2>原创数学讲义</h2><a href="/series/mathematics/">基础数学系列 <i class="fa fa-angle-right" aria-hidden="true"></i></a></header>
  <div class="journal-lines">
    <div class="lecture-line">
      <h3>分析学</h3>
      <a href="/2026/10/31/2026-10-31-basic-mathematics-analysis-volume-01/">第一册 · 实数、极限、微积分与测度</a>
      <a href="/series/analysis/">补充专题 · 测度与函数空间</a>
    </div>
    <div class="lecture-line">
      <h3>代数学</h3>
      <a href="/2026/10/26/2026-10-26-basic-mathematics-algebra-volume-01/">第一册 · 代数学</a>
      <a href="/2026/10/29/2026-10-29-basic-mathematics-algebra-volume-02/">第二册 · 群的结构理论</a>
      <a href="/2026/10/27/2026-10-27-basic-mathematics-algebra-problems/">代数学综合高阶习题集</a>
    </div>
    <div class="lecture-line">
      <h3>几何与拓扑</h3>
      <a href="/2026/11/01/2026-11-01-basic-mathematics-geometry-topology-volume-01/">第一册 · 几何空间与点集拓扑基础</a>
      <a href="/2026/11/05/2026-11-05-basic-mathematics-geometry-topology-volume-02/">第二册 · 曲面、三角剖分与分类</a>
    </div>
  </div>
</section>
<script src="/js/journal.js?v=2" defer></script>
{% endblock %}
