const sectionLinks = Array.from(document.querySelectorAll('.site-nav a[href^="#"]'));

function updateCurrentSection() {
  const activeLink = sectionLinks.find(link => link.hash === window.location.hash) || sectionLinks[0];

  for (const link of sectionLinks) {
    if (link === activeLink) {
      link.setAttribute('aria-current', 'location');
    } else {
      link.removeAttribute('aria-current');
    }
  }
}

window.addEventListener('hashchange', updateCurrentSection);
updateCurrentSection();
