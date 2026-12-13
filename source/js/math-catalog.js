(() => {
  'use strict';
  const $ = selector => document.querySelector(selector);
  const list = $('#shelf-list');
  const query = $('#catalog-query');
  const type = $('#catalog-type');
  const subject = $('#catalog-subject');
  const language = $('#catalog-language');
  const sort = $('#catalog-sort');
  const clear = $('#clear-filters');
  const pager = $('.shelf-pages');
  const subjects = [...document.querySelectorAll('.subjects button')];
  const kinds = [...document.querySelectorAll('.shelf-types button')];
  const normalize = text => text.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
  const books = [...list.children].map(row => ({
    row, ...row.dataset,
    title: row.querySelector('h2').textContent,
    author: row.querySelector('.book-author').textContent,
    text: normalize([row.textContent, row.dataset.subject, row.dataset.kind,
      row.dataset.group.replace('（新增）', '')].join(' '))
  }));
  const size = 15;
  let page = 1;
  let group = '';
  const fields = {q: query, type, subject, language, sort};

  function render() {
    const terms = normalize(query.value.trim()).split(/\s+/);
    const available = books.filter(book =>
      (!group || book.group === group || book.parent === group) &&
      (!type.value || book.kind === type.value) &&
      (!language.value || book.language === language.value) &&
      terms.every(term => book.text.includes(term)));
    for (const button of kinds) button.setAttribute('aria-pressed', button.dataset.kind === type.value);
    for (const button of subjects) {
      const key = button.dataset.subject;
      const count = key ? available.filter(b => b.subject === key).length : available.length;
      button.querySelector('span').textContent = count;
      button.setAttribute('aria-pressed', key === subject.value);
      button.disabled = !!key && count === 0;
    }
    const matches = available.filter(b => !subject.value || b.subject === subject.value);
    const total = matches.length;
    const pages = Math.ceil(total / size);
    page = Math.max(1, Math.min(page, pages));
    if (sort.value) matches.sort((a, b) => a[sort.value].localeCompare(b[sort.value], 'zh-CN', {numeric: true}));
    const start = (page - 1) * size;
    list.replaceChildren(...matches.slice(start, start + size).map(b => b.row));
    $('#result-count').textContent = (group ? group.replaceAll('-', ' ').replace('（新增）', '') + ' · ' : '') + total + ' 条';
    clear.hidden = !group && !Object.values(fields).some(field => field.value);
    $('.no-results').hidden = total !== 0;
    pager.hidden = pages <= 1;
    pager.querySelector('span').textContent = page + ' / ' + pages;
    $('#previous-page').disabled = page === 1;
    $('#next-page').disabled = page === pages;
  }

  function apply(nextPage = 1) {
    list.querySelector('[aria-current]')?.removeAttribute('aria-current');
    group = '';
    page = nextPage;
    render();
    const url = new URL(location.href);
    url.hash = '';
    for (const [key, field] of Object.entries(fields)) {
      if (field.value) url.searchParams.set(key, field.value);
      else url.searchParams.delete(key);
    }
    if (page > 1) url.searchParams.set('page', page);
    else url.searchParams.delete('page');
    history.replaceState(null, '', url);
  }

  // Preserve links to both individual titles and sections of the original catalogue.
  function restore() {
    const params = new URLSearchParams(location.search);
    let anchor = '';
    try { anchor = decodeURIComponent(location.hash.slice(1)); } catch { /* Invalid fragment. */ }
    const index = books.findIndex(b => b.row.id === anchor);
    group = books.some(b => b.group === anchor || b.parent === anchor) ? anchor : '';
    for (const [key, field] of Object.entries(fields)) {
      field.value = !anchor && params.get(key) || '';
      if (field.selectedIndex === -1) field.selectedIndex = 0;
    }
    page = index >= 0 ? Math.floor(index / size) + 1 : anchor ? 1 : parseInt(params.get('page'), 10) || 1;
    render();
    for (const book of books) book.row.removeAttribute('aria-current');
    if (index >= 0) {
      books[index].row.setAttribute('aria-current', 'location');
      books[index].row.scrollIntoView({block:'center', behavior:'instant'});
    } else if (group) $('#catalog-controls').scrollIntoView({behavior:'instant'});
  }

  function changeType(value) {
    type.value = value;
    subject.value = '';
    apply();
  }
  function reset() {
    Object.values(fields).forEach(field => { field.value = ''; });
    apply();
    query.focus();
  }
  function turn(delta) {
    page += delta;
    if (group) render();
    else apply(page);
    $('.shelf-tools').scrollIntoView({block:'start', behavior:'instant'});
    list.querySelector('h2 a').focus({preventScroll:true});
  }
  kinds.forEach(button => button.addEventListener('click', () => changeType(button.dataset.kind)));
  subjects.forEach(button => button.addEventListener('click', () => {
    subject.value = button.dataset.subject;
    apply();
    $('#catalog-controls').scrollIntoView({block:'nearest', behavior:'instant'});
  }));
  type.addEventListener('change', () => changeType(type.value));
  query.addEventListener('input', () => apply());
  for (const select of [subject, language, sort]) select.addEventListener('change', () => apply());
  clear.addEventListener('click', reset);
  $('#show-all').addEventListener('click', reset);
  $('#previous-page').addEventListener('click', () => turn(-1));
  $('#next-page').addEventListener('click', () => turn(1));
  window.addEventListener('hashchange', restore);
  for (const element of ['#catalog-controls', '.shelf-tools', '.subjects', '.shelf-search']) $(element).hidden = false;
  restore();
})();
