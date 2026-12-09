(() => {
  'use strict';
  const project = window.AGD_PROJECT;
  if (!project) return;
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const state = { backbone: 'OpenVLA-OFT', pruning: 70, protocol: 'Visual Matching', demo: 'franka' };
  const escape = (value) => String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));

  $('#authors').innerHTML = project.authors.map((author, index) => `<span class="author">${author.url ? `<a href="${escape(author.url)}" target="_blank" rel="noopener">${escape(author.name)}</a>` : escape(author.name)}<sup>${escape(author.affiliation)}${author.corresponding ? ',*' : ''}</sup>${index < project.authors.length - 1 ? ',' : ''}</span>`).join(' ');
  $('#affiliations').innerHTML = Object.entries(project.affiliations).map(([id, text]) => `<span><sup>${id}</sup>${escape(text)}</span>`).join('');
  $('#abstract').textContent = project.abstract;
  const affiliationDetails = $('.affiliation-details');
  const narrow = window.matchMedia('(max-width: 760px)');
  const updateAffiliations = () => { affiliationDetails.open = !narrow.matches; };
  narrow.addEventListener('change', updateAffiliations);
  updateAffiliations();

  function rowHTML(row, maxima) {
    const values = [...row.success.map(value => value.toFixed(1)), row.flops.toFixed(3), row.latency.toFixed(1), `${row.speedup.toFixed(2)}&times;`];
    return `<tr class="${row.method === 'AGD-Pruner' ? 'ours' : ''}"><th scope="row">${escape(row.method)}</th>${values.map((value, index) => `<td${index === 4 && row.success[4] === maxima ? ' class="best"' : ''}>${value}</td>`).join('')}</tr>`;
  }
  function renderLibero() {
    const rows = project.libero.filter(row => row.backbone === state.backbone && (row.pruning === 0 || row.pruning === state.pruning));
    const maxima = Math.max(...rows.filter(row => row.pruning !== 0).map(row => row.success[4]));
    $('#libero-table tbody').innerHTML = rows.map(row => rowHTML(row, row.pruning === 0 ? -1 : maxima)).join('');
    $('#libero-note').textContent = `${state.backbone} · ${state.pruning}% of visual tokens removed. The unpruned policy is shown as a reference; it is not an upper bound.`;
  }
  function renderSimpler() {
    const rows = project.simpler.filter(row => row.protocol === state.protocol);
    $('#simpler-table tbody').innerHTML = rows.map(row => rowHTML(row, Math.max(...rows.map(item => item.success[4])))).join('');
  }
  function connectControls(attribute, update) {
    $$(`[${attribute}]`).forEach(button => button.addEventListener('click', () => {
      $$(`[${attribute}]`).forEach(other => other.setAttribute('aria-pressed', String(other === button)));
      update(button.getAttribute(attribute));
    }));
  }
  connectControls('data-backbone', value => { state.backbone = value; renderLibero(); });
  connectControls('data-pruning', value => { state.pruning = Number(value); renderLibero(); });
  connectControls('data-protocol', value => { state.protocol = value; renderSimpler(); });
  renderLibero();
  renderSimpler();
  $('#robot-table tbody').innerHTML = project.realRobot.map(row => `<tr class="${row.method === 'AGD-Pruner' ? 'ours' : ''}"><th scope="row">${escape(row.method)}</th>${row.successes.map(value => `<td>${value}/30</td>`).join('')}<td>${row.successes.reduce((sum, value) => sum + value, 0)}/120</td><td>${row.latency.toFixed(1)}</td><td>${row.speedup.toFixed(2)}&times;</td></tr>`).join('');
  $('#module-table tbody').innerHTML = project.modules.map(row => `<tr class="${row.method.startsWith('Full') ? 'ours' : ''}"><th scope="row">${escape(row.method)}</th>${row.success.map(value => `<td>${value.toFixed(1)}</td>`).join('')}<td>+${row.extraLatency.toFixed(1)}</td></tr>`).join('');

  const demos = {
    franka: ['Clear green set', 'Put banana in blue bowl', 'Place blue bowl on blue plate', 'Place blue cup on blue plate'],
    libero: ['LIBERO Spatial', 'LIBERO Object', 'LIBERO Goal', 'LIBERO 10'],
    simpler: ['Pick Coke Can', 'Move Near', 'Open Close Drawer', 'Open Top Drawer and Place Apple']
  };
  const videoSizes = { franka: [904, 336], libero: [520, 256], simpler: [520, 256] };
  const liberoInstructions = {
    'LIBERO Spatial': 'Pick up the black bowl next to the cookie box and place it on the plate.',
    'LIBERO Object': 'Pick up the orange juice and place it in the basket.',
    'LIBERO Goal': 'Put the bowl on the plate.',
    'LIBERO 10': 'Put the white mug on the left plate and put the yellow and white mug on the right plate.'
  };
  function renderDemos() {
    $$('#video-grid video').forEach(video => video.pause());
    const [width, height] = videoSizes[state.demo];
    $('#video-grid').innerHTML = demos[state.demo].map(name => {
      const fileName = encodeURIComponent(name);
      const source = `https://raw.githubusercontent.com/Hehuiming123/AGD-Pruner/main/demo_videos/${state.demo}/${fileName}.mp4`;
      const poster = `assets/posters/${state.demo}/${fileName}.jpg?v=20261204-3`;
      const instruction = liberoInstructions[name];
      const caption = instruction ? `<span class="demo-suite">${escape(name)}</span>${escape(instruction)}` : escape(name);
      return `<figure class="video-card"><video controls playsinline preload="metadata" width="${width}" height="${height}" style="aspect-ratio: ${width} / ${height}" poster="${poster}" aria-label="${escape(instruction || name)} AGD-Pruner demonstration"><source src="${source}" type="video/mp4"></video><figcaption>${caption}</figcaption></figure>`;
    }).join('');
  }
  connectControls('data-demo', value => { state.demo = value; renderDemos(); });
  renderDemos();

  $('#copy-citation').addEventListener('click', async () => {
    const text = $('#bibtex').textContent.trim();
    try {
      if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(text);
      else {
        const field = document.createElement('textarea');
        field.value = text;
        field.style.position = 'fixed';
        field.style.opacity = '0';
        document.body.append(field);
        field.select();
        if (!document.execCommand('copy')) throw new Error('Clipboard unavailable');
        field.remove();
      }
      $('.copy-status').textContent = 'BibTeX copied.';
    } catch {
      $('.copy-status').textContent = 'Clipboard unavailable. The citation remains selectable.';
    }
  });

  const dialog = $('#image-dialog');
  let returnFocus;
  $$('[data-lightbox]').forEach(link => link.addEventListener('click', event => {
    event.preventDefault();
    returnFocus = link;
    const image = link.querySelector('img');
    $('.zoomed-image').src = link.href;
    $('.zoomed-image').alt = image.alt;
    dialog.showModal();
  }));
  $('.close-dialog').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
  dialog.addEventListener('close', () => { if (returnFocus) returnFocus.focus(); });

  const observer = new IntersectionObserver(entries => {
    entries.filter(entry => entry.isIntersecting).forEach(entry => {
      $$('.nav-links a').forEach(link => {
        if (link.hash === `#${entry.target.id}`) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      });
    });
  }, { rootMargin: '-10% 0px -65% 0px', threshold: 0 });
  $$('main > section[id]').forEach(section => observer.observe(section));
})();
