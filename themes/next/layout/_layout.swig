<!DOCTYPE html>
{% set version = next_env('version') %}
{% set title = config.title %}
{% set subtitle = config.subtitle %}
{% set author = config.author %}
{% set description = config.description %}
<html class="theme-next editorial" lang="{{ page.lang | default(config.language) }}" data-theme="light">
<head>
  {{ partial('_partials/head/head.swig', {}, {cache: theme.cache.enable}) }}
  {% include '_partials/head/head-unique.swig' %}
  <title>{% block title %}{% endblock %}</title>
  <link rel="stylesheet" href="/css/editorial.css?v=3">
  <script>try{var t=localStorage.getItem('blog-theme');if(t==='dark'||(!t&&matchMedia('(prefers-color-scheme: dark)').matches))document.documentElement.dataset.theme='dark'}catch(e){}</script>
</head>
<body itemscope itemtype="https://schema.org/WebPage" class="editorial-site">
<a class="skip-link" href="#content">Skip to content</a>
<div class="container {% block page_class %}{% endblock %}">
  <header class="masthead">
    <a class="wordmark" href="/">Xujiang Tang</a>
    <button class="menu-toggle" aria-expanded="false" aria-controls="primary-navigation">Menu</button>
    <nav id="primary-navigation" class="primary-navigation" aria-label="Main navigation">
      <a href="/">Home</a><a href="/about/">About</a><a href="/research/">Research</a><a href="/publications/">Publications</a><a href="/cv/">CV</a><a href="/blog/">Blog</a>
      <details class="more-navigation"><summary>Resources</summary><div><a href="/math-resources/">Math Resources</a><a href="/courses/gilbert-linear-algebra/">Gilbert Strang’s Linear Algebra</a><a href="/courses/mit-18-703/">Modern Algebra</a><a href="/courses/mit-18-700/">MIT 18.700</a><a href="/math-qual-exams/">Qualifying Exams</a><a href="/categories/">Categories</a><a href="/tags/">Tags</a><a href="/archives/">Archives</a></div></details>
    </nav>
    <div class="header-actions"><button class="theme-toggle" aria-label="Switch to dark mode">Dark</button><button class="search-toggle">Search</button></div>
  </header>
  <main id="main" class="main"><div class="main-inner">
    <div class="content-wrap"><div id="content" class="content" tabindex="-1">{% block content %}{% endblock %}</div></div>
    {% block sidebar %}{% endblock %}
  </div></main>
  <footer class="editorial-footer">
    <a class="footer-wordmark" href="/">Xujiang Tang</a>
    <div class="footer-links"><a href="/about/">About</a><a href="/math-resources/">Math Resources</a><a href="/math-qual-exams/">Qualifying Exams</a><a href="/archives/">Archives</a><a href="https://github.com/TXJ2006">GitHub</a><a href="/atom.xml">RSS</a></div>
    <p class="copyright">© {{ date(Date.now(), 'YYYY') }} Xujiang Tang</p>
    {% block footer %}{% endblock %}
  </footer>
</div>
<div class="site-search-overlay" hidden><section class="blog-search-panel" role="dialog" aria-modal="true" aria-labelledby="site-search-title">
  <div class="search-dialog-heading"><h2 id="site-search-title">Search this site</h2><button class="search-close" aria-label="Close search">Close</button></div>
  <form class="site-search-form" role="search"><label for="site-search-input">Articles, topics, and mathematics resources</label><input id="site-search-input" type="search" placeholder="Try topology, analysis, or Hatcher" autocomplete="off"></form>
  <p class="site-search-status" role="status">Enter a search term.</p><div class="site-search-results"></div>
</section></div>
<script src="{{ url_for(theme.vendors._internal) }}/jquery/index.js?v=2.1.3"></script>
<script src="{{ url_for(theme.js) }}/utils.js?v={{ version }}"></script>
{% include '_third-party/math/index.swig' %}
<script src="/js/editorial.js?v=2" defer></script>
</body>
</html>
