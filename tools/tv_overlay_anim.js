// Movement for LMU's broadcast overlay (its page just swaps the rows): cars slide past each other, the
// tower comes in row by row, the driver box wipes in and out. Everything is a function of the video's
// clock, so the pictures are the same however fast they are taken.
(() => {
  const ease = x => (x = Math.min(1, Math.max(0, x)), x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
  const out = x => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);
  const SLIDE = 0.65, FLASH = 2.4, IN = 0.8, BOX_IN = 0.6, BOX_OUT = 0.45;
  const cars = new Map();
  let box = { name: null, t: -99 };
  // vt: video time; cut: the picture jumped to another moment; end: length of the video; boxFor: how long the driver box stays
  // more cars than fit on the screen: the top of every class, and the cars around the one being followed
  const fit = number => {
    const lists = [...document.querySelectorAll('ul')].map(u => [...u.children].filter(l => l.matches('li.standings-entry'))).filter(l => l.length);
    const n = lists.reduce((a, l) => a + l.length, 0), room = 27 - lists.length;
    const keep = lists.map(() => new Set());
    let used = 0;
    const add = (k, i) => { if (used < room && lists[k][i] && !keep[k].has(i)) { keep[k].add(i); used++; } };
    if (n > room) {
      lists.forEach((l, k) => { for (let i = 0; i < 3; i++) add(k, i); });
      lists.forEach((l, k) => { const i = l.findIndex(x => x.querySelector('.car-number')?.textContent.trim() === number); if (i >= 0) for (const d of [0, -1, 1, -2, 2]) add(k, i + d); });
      for (let i = 3; i < 60 && used < room; i++) lists.forEach((l, k) => add(k, i));
    }
    lists.forEach((l, k) => l.forEach((x, i) => {
      const hide = n > room && !keep[k].has(i) ? 'none' : '';
      if (x.style.display !== hide) x.style.display = hide;
      x.style.marginTop = !hide && i > 0 && n > room && !keep[k].has(i - 1) ? '5px' : '';
    }));
  };
  window.tvFrame = (vt, cut, end, boxFor, number) => {
    let busy = false;
    fit(number);
    const rows = [...document.querySelectorAll('li.standings-entry')].filter(l => l.offsetParent);
    const leave = end - vt < 0.7 ? 1 - ease((end - vt) / 0.7) : 0;
    const seen = new Set();
    rows.forEach((li, i) => {
      const id = li.querySelector('.car-number')?.textContent.trim() + '|' + li.querySelector('.driver-name')?.textContent.trim();
      const top = li.offsetTop;
      seen.add(id);
      let c = cars.get(id);
      if (!c || cut) cars.set(id, c = { top, from: 0, t: -99, dir: 0 });
      if (c.top !== top) {
        const now = c.from * (1 - ease((vt - c.t) / SLIDE));
        c.from = c.top + now - top;
        c.dir = top < c.top ? 1 : -1;
        c.top = top;
        c.t = vt;
      }
      const y = c.from * (1 - ease((vt - c.t) / SLIDE));
      const p = out((vt - 0.35 - i * 0.03) / 0.5);
      li.style.position = 'relative';
      li.style.zIndex = Math.abs(y) > 0.1 ? (c.dir > 0 ? 3 : 2) : '';
      li.style.transform = Math.abs(y) > 0.05 || p < 1 ? `translate(${(-60 * (1 - p)).toFixed(2)}px, ${y.toFixed(2)}px)` : '';
      li.style.opacity = p < 1 ? p.toFixed(3) : '';
      const a = c.dir ? Math.min(1, (vt - c.t) / 0.2) * (1 - Math.max(0, (vt - c.t - 1.2) / (FLASH - 1.2))) : 0;
      const n = li.querySelector('.car-position');
      if (n) n.style.boxShadow = a > 0.01 ? `inset 0 0 0 60px rgba(${c.dir > 0 ? '20,190,95' : '205,45,45'},${(a * .9).toFixed(3)})` : '';
      if (vt - c.t < FLASH + .1 || p < 1) busy = true;
    });
    for (const k of cars.keys()) if (!seen.has(k)) cars.delete(k);
    const tower = rows[0]?.closest('[class*="tower"]:not(ul):not(li)') || rows[0]?.closest('.standings')?.parentElement;
    let t = tower;
    while (t && t.parentElement && /tower/.test(t.parentElement.className)) t = t.parentElement;
    if (t) {
      const k = Math.min(ease(vt / IN), 1 - leave);
      t.style.transform = k < 1 ? `translateX(${(-115 * (1 - k)).toFixed(2)}%)` : '';
      if (k < 1) busy = true;
    }
    const lt = document.querySelector('.lower-third');
    if (lt) {
      const who = [...lt.children].filter(c => c.style.display !== 'none').map(c => c.textContent).join().replace(/\d+(st|nd|rd|th)/g, '') || null;
      if (who !== box.name || cut) box = { name: who, t: vt + (vt < 0.5 ? 1.3 : 0.5) };
      const a = (vt - box.t) / BOX_IN, b = (vt - box.t - boxFor) / BOX_OUT;
      const k = Math.min(ease(a), 1 - ease(b), 1 - leave);
      lt.style.clipPath = k < 1 ? `inset(-120px ${(100 * (1 - k)).toFixed(2)}% -40px 0)` : '';
      lt.style.transform = k < 1 ? `translateX(${(-26 * (1 - k)).toFixed(2)}px)` : '';
      lt.style.visibility = k <= 0 ? 'hidden' : '';
      if (vt < box.t + BOX_IN + .1 || Math.abs(vt - box.t - boxFor - BOX_OUT / 2) < BOX_OUT) busy = true;
    }
    return busy;
  };
})();
