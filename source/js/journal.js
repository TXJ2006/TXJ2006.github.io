(() => {
  const video = document.querySelector('.film video');
  const start = document.querySelector('.film-start');
  const fallback = document.querySelector('.film-fallback');
  video.controls = false;
  start.hidden = false;
  function play(at) {
    start.hidden = true;
    video.controls = true;
    video.currentTime = at;
    video.play().catch(() => { fallback.hidden = !video.error; });
    video.focus({preventScroll:true});
  }
  start.addEventListener('click', () => play(0));
  for (const excerpt of document.querySelectorAll('.journal-line[data-time]')) {
    excerpt.addEventListener('click', () => {
      play(Number(excerpt.dataset.time));
      video.scrollIntoView({block:'center', behavior:'instant'});
    });
  }
  video.addEventListener('error', () => { fallback.hidden = false; });
})();
