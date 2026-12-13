{% extends '_layout.swig' %}
{% block title %}Library | {{ title }}{% endblock %}
{% block page_class %}page-library{% endblock %}
{% block section_styles %}<link rel="stylesheet" href="/css/library.css">{% endblock %}
{% block content %}
{% set library = site.data.library %}
<header class="shelf-heading">
  <h1>Library</h1>
  <label class="shelf-search" hidden>
    <i class="fa fa-search" aria-hidden="true"></i><span class="sr-only">搜索书名、作者或课程</span>
    <input type="search" id="catalog-query" placeholder="搜索书名、作者或课程" autocomplete="off">
  </label>
</header>
<div id="catalog-controls" hidden>
  <div class="shelf-types" role="group" aria-label="资料类型">
    <button type="button" data-kind="" aria-pressed="true">All</button>
    {% for kind in library.kinds %}
    <button type="button" data-kind="{{ kind }}" aria-pressed="false">{{ kind }}</button>
    {% endfor %}
  </div>
  <select id="catalog-type" aria-label="资料类型">
    <option value="">全部类型</option>
    {% for kind in library.kinds %}<option>{{ kind }}</option>{% endfor %}
  </select>
  <select id="catalog-subject" aria-label="学科">
    <option value="">全部学科</option>
    {% for subject in library.subjects %}<option>{{ subject }}</option>{% endfor %}
  </select>
</div>
<div class="shelves">
  <aside class="subjects" hidden>
    <h2>学科</h2>
    <button type="button" data-subject="" aria-pressed="true">全部学科 <span></span></button>
    {% for subject in library.subjects %}
    <button type="button" data-subject="{{ subject }}" aria-pressed="false">{{ subject }} <span></span></button>
    {% endfor %}
  </aside>
  <section class="catalog" aria-label="馆藏目录">
    <div class="shelf-tools" hidden>
      <span id="result-count" role="status"></span>
      <button type="button" id="clear-filters" hidden>清除筛选</button>
      <select id="catalog-language" aria-label="语言">
        <option value="">全部语言</option><option>中文</option><option>英文</option><option>中英</option>
      </select>
      <select id="catalog-sort" aria-label="排序">
        <option value="">默认排序</option><option value="title">按标题</option><option value="author">按作者</option>
      </select>
    </div>
    <div id="shelf-list">
    {% for book in library.entries %}
      <article id="{{ book.id | escape }}" class="book-row" data-kind="{{ book.kind }}" data-subject="{{ book.subject }}" data-language="{{ book.language | default('') }}" data-group="{{ book.legacy | default('') | escape }}" data-parent="{{ book.legacyParent | default('') | escape }}">
        <div class="book-text">
          <h2><a href="{{ book.url | escape }}">{{ book.title | escape }}</a></h2>
          <p><span class="book-author">{{ book.author | escape }}</span>{% if book.language %}<span>{{ book.language }}</span>{% endif %}{% if book.edition %}<span>{{ book.edition | escape }}</span>{% endif %}</p>
          {% if book.description %}
          <details><summary>内容提要</summary><p>{{ book.description | escape }}</p></details>
          {% endif %}
        </div>
        {% if book.url.endsWith('.pdf') %}
        <a class="book-link" href="{{ book.url | escape }}" download title="下载 PDF" aria-label="下载 {{ book.title | escape }} PDF"><i class="fa fa-download" aria-hidden="true"></i> PDF</a>
        {% else %}
        <a class="book-link" href="{{ book.url | escape }}" title="打开" aria-label="打开 {{ book.title | escape }}"><i class="fa fa-arrow-right" aria-hidden="true"></i></a>
        {% endif %}
      </article>
    {% endfor %}
    </div>
    <div class="no-results" hidden>没有找到匹配的资料。<button type="button" id="show-all">查看全部</button></div>
    <nav class="shelf-pages" hidden aria-label="馆藏分页">
      <button id="previous-page" type="button" title="上一页" aria-label="上一页"><i class="fa fa-chevron-left" aria-hidden="true"></i></button>
      <span></span>
      <button id="next-page" type="button" title="下一页" aria-label="下一页"><i class="fa fa-chevron-right" aria-hidden="true"></i></button>
    </nav>
  </section>
</div>
<p class="rights" id="资料说明">除明确标注开放许可的作品外，版权归原作者、出版社或其他权利人所有。使用和再分发时请遵守相应的版权与许可条款。</p>
<script src="/js/math-catalog.js" defer></script>
{% endblock %}
