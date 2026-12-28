(() => {
  if (typeof HTMLDialogElement === 'undefined') return;

  const viewer = document.createElement('dialog');
  viewer.className = 'paper-viewer';
  viewer.setAttribute('aria-labelledby', 'paper-view-title');
  viewer.innerHTML = `
    <header>
      <strong id="paper-view-title"></strong>
      <button type="button" class="view-size"></button>
      <button type="button" class="view-close" autofocus>关闭</button>
    </header>
    <div class="view-window" tabindex="0" aria-label="原图，可滚动或点击切换比例"><img alt=""></div>`;
  const image = viewer.querySelector('img');
  const label = viewer.querySelector('strong');
  const viewport = viewer.querySelector('.view-window');
  const size = viewer.querySelector('.view-size');
  const close = viewer.querySelector('.view-close');
  document.body.append(viewer);

  function scale(fullSize, x = .5, y = .5) {
    viewer.classList.toggle('actual-size', fullSize);
    size.textContent = fullSize ? '适应窗口' : '原始尺寸';
    viewport.scrollLeft = viewport.scrollWidth * x - viewport.clientWidth / 2;
    viewport.scrollTop = viewport.scrollHeight * y - viewport.clientHeight / 2;
  }

  document.addEventListener('click', event => {
    const link = event.target.closest('a.paper-image');
    if (!link || event.defaultPrevented || event.button || event.metaKey ||
        event.ctrlKey || event.shiftKey || event.altKey) return;
    const original = link.querySelector('img');
    if (!original || !original.src || viewer.open) return;
    event.preventDefault();
    image.src = original.currentSrc || original.src;
    image.alt = original.alt;
    label.textContent = link.closest('figure').querySelector('figcaption a').textContent.replace(/\s*↗$/, '');
    viewer.showModal();
    scale(false);
  });

  size.addEventListener('click', () => scale(!viewer.classList.contains('actual-size')));
  image.addEventListener('click', event => {
    const box = image.getBoundingClientRect();
    scale(!viewer.classList.contains('actual-size'),
      (event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
  });
  close.addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });
  viewer.addEventListener('close', () => image.removeAttribute('src'));
  window.addEventListener('hashchange', () => { if (viewer.open) viewer.close(); });
})();
