{% extends '_layout.swig' %}
{% block title %}唐煦江 · Xujiang Tang{% endblock %}
{% block page_class %}page-home page-profile{% endblock %}
{% block content %}
<article class="math-folio" lang="zh-CN" aria-labelledby="profile-name">
  <header class="folio-intro">
    <div>
      <h1 id="profile-name">唐煦江</h1>
      <p>我坚信数学并不会被 AI 淘汰。同时，我深爱着数学。我们依然在这里，我们的创新永远不会停歇。</p>
      <p>数学让人痴迷的地方，是它是一个理智的哲学，且能容忍任何形式的发现。</p>
    </div>
    <img src="/images/youyu-chitang-source.jpg" alt="You Yu 与 Chi Tang 共读" width="240" height="240">
  </header>
  <section class="folio-research" aria-labelledby="research-heading">
    <h2 id="research-heading">研究领域<span>代数拓扑</span></h2>
    <ul>
      <li>构型空间整挠同调</li>
      <li>映射环面‑Wang 序列单值障碍理论</li>
      <li><span class="folio-math">SL<sub>2</sub>(ℤ)</span> 等变同调</li>
      <li>Bockstein 同调代数</li>
      <li>计算代数拓扑与 Lean 形式化证明</li>
    </ul>
  </section>
</article>
{% endblock %}
