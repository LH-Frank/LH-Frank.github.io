const theme = document.querySelector('.theme-switch');
const root = document.documentElement;
theme.hidden = false;
theme.setAttribute('aria-pressed', root.dataset.theme === 'dark');
theme.addEventListener('click', () => {
  const dark = root.dataset.theme !== 'dark';
  root.dataset.theme = dark ? 'dark' : 'light';
  theme.setAttribute('aria-pressed', dark);
  try { localStorage.setItem('theme', root.dataset.theme); } catch {}
});

const archive = document.querySelector('.archive');
if (archive) {
  const groups = [...archive.querySelectorAll('section')];
  const filters = archive.querySelectorAll('nav a');
  function filterArchive() {
    const current = groups.find(group => '#' + group.id === location.hash);
    for (const group of groups) group.hidden = Boolean(current && group !== current);
    for (const link of filters) {
      if (link.hash === (current ? location.hash : '#all')) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
  }
  filterArchive();
  window.addEventListener('hashchange', filterArchive);
}

// A static mesh of points. Only redraw when the hero changes size.
const canvas = document.querySelector('#wave');
if (canvas && window.ResizeObserver) {
  const ctx = canvas.getContext('2d');
  new ResizeObserver(() => {
    const { width, height } = canvas.getBoundingClientRect();
    const scale = Math.min(devicePixelRatio, 2);
    canvas.width = width * scale;
    canvas.height = height * scale;
    ctx.scale(scale, scale);
    ctx.fillStyle = '#3885ff';
    for (let row = 0; row < 42; row++) {
      const t = row / 41;
      ctx.globalAlpha = 0.52 - 0.36 * t;
      ctx.beginPath();
      for (let x = 0; x < width; x += 6) {
        const u = x / width;
        const y = height * (0.81 + 0.21 * t
          + 0.095 * Math.sin(u * 10 - 1.2 + t * 2)
          - 0.38 * Math.exp(-((u - 1.06 + 0.25 * t) ** 2) / 0.04)
          + 0.06 * Math.sin(u * 16 + t * 4));
        const radius = 1.15 - t * 0.55;
        ctx.moveTo(x + radius, y);
        ctx.arc(x, y, radius, 0, Math.PI * 2);
      }
      ctx.fill();
    }
  }).observe(canvas);
}
