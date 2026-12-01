{% extends '_layout.swig' %}
{% block title %}Xujiang Tang{% endblock %}
{% block page_class %}page-home page-profile{% endblock %}
{% block content %}
<article class="math-folio" lang="en" aria-labelledby="profile-name">
  <header class="folio-intro">
    <div>
      <h1 id="profile-name">Xujiang Tang</h1>
      <p>I love mathematics, and I believe it will outlast any advance in AI. We are still here, and we will keep finding new mathematics.</p>
      <p>What draws me to mathematics is its character as a rational philosophy. It makes room for discovery in every form.</p>
    </div>
    <img src="/images/youyu-chitang-source.jpg" alt="You Yu and Chi Tang reading together" width="240" height="240">
  </header>
  <section class="folio-research" aria-labelledby="research-heading">
    <h2 id="research-heading">Algebraic topology</h2>
    <ul>
      <li>Torsion in the integral homology of configuration spaces</li>
      <li>Monodromy obstructions and the Wang exact sequence for mapping tori</li>
      <li>SL₂(ℤ)-equivariant homology</li>
      <li>Bockstein operations in homological algebra</li>
      <li>Computational algebraic topology and formal proof in Lean</li>
    </ul>
  </section>
</article>
{% endblock %}
