{% extends '_layout.swig' %}
{% block title %}Blog | {{ title }}{% endblock %}
{% block page_class %}page-journal{% endblock %}
{% block section_styles %}<link rel="stylesheet" href="/css/journal.css">{% endblock %}
{% block content %}
<article class="film-essay" id="mathematics-in-the-age-of-ai">
  <h1 class="sr-only" id="film-title">How I Want to Do Mathematics in the Age of AI</h1>
  <div class="film">
    <video aria-labelledby="film-title" controls playsinline preload="none" width="1920" height="1080"
      poster="/media/blog/mathematics-in-the-age-of-ai.jpg" src="/media/blog/mathematics-in-the-age-of-ai.mp4"></video>
    <button class="film-start" hidden aria-label="播放 How I Want to Do Mathematics in the Age of AI">
      <span><i class="fa fa-play" aria-hidden="true"></i> 06:10</span>
    </button>
  </div>
  <p class="film-fallback" hidden><a href="/media/blog/mathematics-in-the-age-of-ai.mp4">打开视频文件</a></p>
  <section class="journal-section" id="writing">
    <header><h2>个人写作</h2><p>影像随笔 · 中英摘录</p></header>
    <div class="journal-lines">
      {% for item in personal_writing() %}
      <a class="journal-line" href="{{ item.url }}"><span>{{ item.title | escape }}</span><i class="fa fa-angle-right" aria-hidden="true"></i></a>
      {% endfor %}
      <button class="journal-line" data-time="21"><span>另一个领域的第二个问题<small lang="en">A second problem in a different field.</small></span><time datetime="PT21S">00:21</time></button>
      <button class="journal-line" data-time="80"><span>它没奏效。我该从哪儿开始？<small lang="en">It didn’t work. Where do I start?</small></span><time datetime="PT1M20S">01:20</time></button>
      <button class="journal-line" data-time="122"><span>换一个领域，这个问题叫什么？<small lang="en">What would somebody in another field call this?</small></span><time datetime="PT2M2S">02:02</time></button>
      <button class="journal-line" data-time="281"><span>猜想的自由，证明的责任<small lang="en">The freedom to speculate. The obligation to prove.</small></span><time datetime="PT4M41S">04:41</time></button>
      <button class="journal-line" data-time="337"><span>让问题决定下一步学什么<small lang="en">Let the question decide what to learn next.</small></span><time datetime="PT5M37S">05:37</time></button>
    </div>
  </section>
</article>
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
<script src="/js/journal.js" defer></script>
{% endblock %}
