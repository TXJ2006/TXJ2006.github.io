'use strict';
const {stripHTML} = require('hexo-util');
function plain(value) { return stripHTML(String(value || '')).replace(/\s+/g, ' ').trim(); }
function pageUrl(path) { return '/' + String(path).replace(/^\/+/, '').replace(/index\.html$/, ''); }
function personalWriting(posts) {
  return posts.toArray().filter(p => p.personal_writing === true)
    .sort((a, b) => b.date - a.date)
    .map(p => ({title:p.title, url:pageUrl(p.path), category:'个人写作', content:plain(p.content).slice(0,9000)}));
}
hexo.extend.helper.register('personal_writing', function() { return personalWriting(this.site.posts); });
hexo.extend.generator.register('editorial-search',function(locals){
  const items = [
    {title:'How I Want to Do Mathematics in the Age of AI', url:'/blog/', category:'影像随笔', content:'数学与 AI 个人写作 猜想的自由，证明的责任'},
    ...personalWriting(locals.posts)
  ];
  for (const post of locals.posts.toArray()) {
    if (post.slug === '2026-10-17-writing-sample' || /-basic-mathematics-|-supplement-/.test(post.slug)) {
      items.push({title:post.title, url:pageUrl(post.path), category:post.slug === '2026-10-17-writing-sample' ? '研究论文' : '原创讲义', content:plain(post.content).slice(0,2000)});
    }
  }
  for (const book of locals.data.library.entries) {
    items.push({title:book.title, url:'/math-resources/#' + encodeURIComponent(book.id),
      category:book.kind + ' · ' + book.author,
      content:[book.author,book.subject,book.language,book.edition,book.description].join(' ')});
  }
  for(const p of locals.pages.toArray()){
    if(p.manuscript === true){
      items.push({title:p.title,url:pageUrl(p.path),category:'研究论文',content:plain(p.content).slice(0,9000)});
      continue;
    }
    if(!/^(about|research|publications|cv|math-resources|math-qual-exams|series\/(analysis|mathematics))\/index\.html$/.test(p.path.replace(/^\/+/,'')))continue;
    items.push({title:p.title,url:pageUrl(p.path),category:'Xujiang Tang',content:plain(p.content).slice(0,30000)});
  }
  return {path:'editorial-search.json',data:JSON.stringify(items)};
});
// Preserve legacy paginated index URLs after moving the blog to /blog/.
hexo.extend.generator.register('legacy-blog-pagination',function(locals){
  const count=Math.ceil(locals.posts.length/hexo.config.index_generator.per_page);
  return Array.from({length:Math.max(0,count-1)},(_,i)=>({path:'page/'+(i+2)+'/index.html',data:'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=/blog/"><link rel="canonical" href="https://txj2006.github.io/blog/"><title>博客</title><a href="/blog/">进入博客</a></html>'}));
});
