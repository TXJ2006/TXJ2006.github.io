(() => {
  const films = document.querySelectorAll('.film-essay');
  for (const film of films) {
    const video = film.querySelector('video');
    const start = film.querySelector('.film-start');
    const fallback = film.querySelector('.film-fallback');
    video.controls = false;
    start.hidden = false;
    start.addEventListener('click', () => {
      start.hidden = true;
      video.controls = true;
      video.play().catch(() => { fallback.hidden = false; });
      video.focus({preventScroll: true});
    });
    video.addEventListener('play', () => {
      for (const other of films) {
        if (other !== film) other.querySelector('video').pause();
      }
    });
    video.addEventListener('error', () => { fallback.hidden = false; });
  }
})();
