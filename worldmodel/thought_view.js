// Inlined in stopped exports. All data go through textContent or canvas.
(() => {
  const d = data.thought,
    panel = $('thought'),
    original = document.querySelector('main');
  const add = (parent, tag, text, cls) => {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    parent.append(el);
    return el;
  };
  const button = (box, label, fn) => {
    const b = add(box, 'button', label);
    b.onclick = fn;
    return b;
  };
  const inspect = (box, label, value) => {
    const details = add(box, 'details');
    add(details, 'summary', label);
    add(details, 'pre', JSON.stringify(value, null, 2));
  };
  const toggle = button(document.querySelector('header'), 'Thought', () => show(panel.hidden));
  const show = (open) => {
    stop();
    if (open)
      $('meta').textContent =
        (d.sample ? 'Disposable play · excerpt · ' : 'Generation ' + data.generation + ' · ') +
        'Stage 3.3 ' +
        d.mode;
    else
      $('meta').textContent =
        'Stage 3.1 ' + data.arm + ' · ' + data.items.length + ' of ' + data.total + ' sources';
    original.hidden = open;
    panel.hidden = !open;
    toggle.textContent = open ? 'Recollections' : 'Thought';
    document.querySelector('h1').textContent = open ? 'Associative thought' : 'Encounters & recollections';
    document.querySelector('header small').textContent = 'ORIGAMI LAB　 /　 CLYDIE ' + (open ? '3.3' : '3.1');
  };
  const filters = {
    'All decisions': () => true,
    Associations: (r) => r.choice,
    Quiet: (r) => !r.choice,
    'Direct reminders': (r) => r.reminder,
    'Beyond recall horizon': (r) => r.root != null && r.decision - r.root > d.horizon,
    Cycles: (r) => r.cycle,
    Changed: (r) => r.physical.changed,
    Unchanged: (r) => !r.physical.changed,
    'Missing evidence': (r) =>
      !r.now.touch ||
      !r.now.vision ||
      !d.frames[r.episode + '/' + r.step] ||
      Object.values(r.after).some((v) => v && !data.items.some((m) => m.id === v.id)),
    Social: (r) => r.flags.social || Object.values(r.after).some((v) => v?.social),
    'Failed returns': (r) => r.resolution?.some((v) => ['partial', 'miss'].includes(v.outcome)),
    Uneventful: (r) => !r.choice && !r.incoming && !r.physical.changed,
  };
  const counts = d.counts,
    sizes = d.threads.map((t) => t.duration).sort((a, b) => a - b);
  add(
    panel,
    'p',
    d.mode.toUpperCase() +
      '　·　' +
      counts.ticks +
      ' decisions　·　' +
      (counts.seed || 0) +
      ' threads　·　' +
      (counts.promotion || 0) +
      ' promotions　·　' +
      (counts.quiet || 0) +
      ' quiet　·　' +
      (counts.ticks - d.rows.length) +
      ' decisions without detail',
    'stats',
  );
  const sustained = counts['registered/sustained'] || 0;
  const kind = d.mode === 'shadow' ? 'Hypothetical' : 'Live';
  const changes = ['seed/', 'promoted/'].reduce(
    (n, prefix) => n + (counts[prefix + (d.mode === 'shadow' ? 'shadow' : 'live')] || 0),
    0,
  );
  add(
    panel,
    'p',
    kind +
      ' changed winners ' +
      changes +
      ' · Sustained ' +
      sustained +
      ' of ' +
      (counts.seed || 0) +
      ' seeded threads' +
      ' · ' +
      sustained +
      ' of ' +
      (counts.registered || 0) +
      ' registered' +
      ' · Strict ' +
      (counts['registered/strict'] || 0) +
      ' · Registered with direct reminders ' +
      (counts['registered/direct'] || 0) +
      ' · Same-tick overlaps ' +
      (counts.overlap || 0),
    'stats',
  );
  const overview = add(panel, 'details');
  add(
    overview,
    'summary',
    'Thread durations · ' + sizes.length + ' ended · longest ' + (sizes.at(-1) ?? '—') + ' decisions',
  );
  const threads = add(overview, 'div', null, 'bar');
  const bar = add(panel, 'div', null, 'bar'),
    title = add(bar, 'strong');
  const filter = add(bar, 'select');
  filter.setAttribute('aria-label', 'Thought filter');
  for (const label of Object.keys(filters)) add(filter, 'option', label);
  let current, phase, subset, position;
  const prev = button(bar, '← Previous', () => move(-1));
  const next = button(bar, 'Next →', () => move(1));
  const reveal = button(bar, 'Reveal association', () => {
    phase++;
    paint();
  });
  reveal.id = 'reveal33';
  const line = add(panel, 'div', null, 'timeline');
  const message = add(panel, 'small');
  const tracks = add(panel, 'div', null, 'tracks');
  const all = new Map(d.rows.map((r) => [r.decision, r]));
  for (const h of d.threads) {
    const r = d.rows.find((v) => v.root === h.root);
    const b = button(threads, h.root + ' · ' + h.duration + ' ticks · ' + h.end, () => jump(r));
    b.disabled = !r;
  }
  function jump(r) {
    filter.selectedIndex = 0;
    update(r);
  }
  function update(r) {
    subset = d.rows.filter(filters[filter.value]);
    line.replaceChildren();
    for (const v of subset) {
      const b = button(line, String(v.decision), () => go(v));
      if (v.choice) b.className = 'link';
    }
    go(r || subset[0]);
  }
  function go(r) {
    current = r;
    phase = 0;
    position = subset.indexOf(r);
    paint();
  }
  function move(step) {
    if (subset[position + step]) go(subset[position + step]);
  }
  function photo(box, f, label) {
    const group = add(box, 'div', null, 'still');
    draw(add(group, 'canvas'), f);
    add(
      group,
      'p',
      label +
        ' · ' +
        (f
          ? [
              f.image ? 'observed sight' : 'blind',
              f.mode,
              f.contact || 'no contact',
              'proximity ' + fmt(f.proximity),
            ].join(' · ')
          : 'frame missing'),
    );
  }
  function source(box, role, v) {
    if (!v) return add(box, 'p', role + ' · empty');
    const item = data.items.find((m) => m.id === v.id);
    add(box, 'h3', role + ' · ' + v.id + ' · ' + v.origin);
    photo(box, frame(v, 1), 'Retrieved source · sheet ' + v.sheet + ' · decision ' + v.end);
    add(
      box,
      'p',
      'Age ' +
        v.age +
        ' · last used ' +
        v.last +
        ' · depth ' +
        v.depth +
        ' · parent ' +
        (v.parent || 'none') +
        ' · ' +
        v.mask.join(' + ') +
        (v.social ? ' · social' : '') +
        (v.personal ? ' · prior recall' : ''),
    );
    if (v.directAt != null) add(box, 'p', 'Direct reminder at decision ' + v.directAt);
    if (!item) add(box, 'small', 'Source evicted or unavailable');
    else
      button(box, 'Source movement · ' + v.id, () => {
        show(false);
        select(item);
        positions[0] = item.path.length - 1;
        paintSource();
      });
  }
  function table(box, label, columns, rows) {
    const details = add(box, 'details');
    add(details, 'summary', label + ' (' + rows.length + ')');
    const table = add(details, 'table'),
      head = add(table, 'tr');
    columns.forEach((v) => add(head, 'th', v));
    rows.forEach((values) => {
      const tr = add(table, 'tr');
      values.forEach((v) => add(tr, 'td', v));
    });
  }
  const verdict = (v) => (v == null ? 'unknown' : v ? 'yes' : 'no');
  function winners(box, r) {
    const p = r.physical;
    add(box, 'h3', 'Decision ' + r.decision + ' · ' + (p.reason ? 'suppressed · ' + p.reason : 'ranked'));
    if (r.baseline) {
      const b = r.baseline;
      add(
        box,
        'p',
        'Pre-choice baseline for ' +
          b.id +
          ' · promoted at ' +
          b.promotion +
          ' · control ' +
          (b.other?.id || 'unmatched'),
      );
      inspect(box, 'Initial sensory distances', b);
    }
    if (p.changed) {
      const c = r.recentCue;
      add(
        box,
        'p',
        'Current cue match · ' + verdict(r.compatible) + ' · direct reminder · ' + verdict(r.direct),
      );
      add(
        box,
        'p',
        'Recent cue match · ' +
          verdict(c?.matched) +
          (c
            ? ' · ' +
              c.checked +
              ' of ' +
              c.expected +
              ' checked' +
              (c.missing.length ? ' · unchecked decisions ' + c.missing.join(', ') : '') +
              (c.matches.length ? ' · matched at ' + c.matches.join(', ') : '')
            : ' · coverage unavailable'),
      );
    }
    for (const [label, action, margin] of [
      ['Ordinary', p.ordinary, p.ordinaryMargin],
      ['3.1', p.personal, p.margin],
      ['3.3 alternative', p.alternative, p.alternativeMargin],
    ]) {
      add(box, 'p', label + ' · ' + name(action) + ' · margin ' + fmt(margin));
    }
    add(
      box,
      'p',
      'Actual · ' +
        name(p.actual) +
        (p.random ? ' · random override' : '') +
        (p.changed ? (p.live ? ' · live change' : ' · hypothetical change') : ' · unchanged'),
    );
    table(
      box,
      'Physical candidates',
      ['Action', 'Ordinary', '3.1', '3.3'],
      r.candidates.map((c) => [name(c.action), fmt(c.ordinary), fmt(c.personal), fmt(c.alternative)]),
    );
    inspect(box, 'Forecast distances and attribution', { ...p, flags: r.flags, candidates: r.candidates });
    photo(box, d.frames[r.episode + '/' + (r.step + 1)], 'Actual after action');
    inspect(box, 'Observed sensations', r.post);
  }
  function paint() {
    const r = current;
    tracks.replaceChildren();
    prev.disabled = position <= 0;
    next.disabled = position >= subset.length - 1;
    reveal.disabled = !r || phase === 2;
    reveal.textContent = phase === 0 ? 'Reveal association' : phase === 1 ? 'Reveal next choice' : 'Revealed';
    title.textContent = r ? 'Decision ' + r.decision + '　 /　 Sheet ' + r.sheet : 'No matching detail';
    if (!r) {
      message.textContent = d.missing
        ? 'Optional viewer evidence missing. Counts retained.'
        : 'No examples in this filter.';
      return;
    }
    Array.from(line.children).forEach((el, i) => el.setAttribute('aria-current', String(i === position)));
    line.children[position]?.scrollIntoView({ block: 'nearest', inline: 'center' });
    message.textContent =
      '← → browse retained decisions · Space to reveal · amber marks an association · gaps omit detail';
    const hand = add(tracks, 'article'),
      slots = add(tracks, 'article'),
      mind = add(tracks, 'article');
    add(hand, 'h2', 'Paper and hand');
    photo(hand, d.frames[r.episode + '/' + r.step], 'Actual before choice');
    inspect(hand, 'Current encoded sight and touch', r.now);
    add(slots, 'h2', 'Attention');
    add(slots, 'small', 'At the start of decision ' + r.decision);
    source(slots, 'Foreground', r.before.F);
    source(slots, 'Associate', r.before.A);
    add(
      slots,
      'p',
      r.incoming
        ? 'Recall · ' +
            r.incoming.kind +
            ' · ' +
            r.incoming.id +
            (r.reminder && (!r.overlap || phase) ? ' · direct reminder' : '')
        : 'No incoming recall',
    );
    add(mind, 'h2', 'Internal choice');
    if (phase === 0) {
      add(mind, 'p', 'Paused before selection. Only the previous foreground can influence this action.');
      return;
    }
    winners(hand, r);
    add(slots, 'h3', 'Committed after feedback');
    add(
      slots,
      'p',
      Object.entries(r.dropped)
        .map(([k, v]) => k + ' ' + v)
        .join(' · '),
    );
    source(slots, 'Foreground', r.after.F);
    source(slots, 'Associate', r.after.A);
    const c = r.choice;
    if (c) {
      add(mind, 'h3', c.cue + ' → ' + c.id + ' · ' + c.question);
      add(
        mind,
        'p',
        (c.role === 'A' ? 'Promotion' : c.role === 'F' ? 'Refresh' : 'New root') +
          (r.cycle ? ' · cycle' : '') +
          (r.branch ? ' · branch' : '') +
          (r.explore ? ' · exploration' : ''),
      );
      add(
        mind,
        'p',
        'Match on ' +
          {
            'touch-view': 'terminal touch',
            'view-touch': 'terminal sight',
            'movement-touch': 'touch before actions ' + c.suffix?.join('–'),
          }[c.question] +
          ' · distance ' +
          fmt(c.distance) +
          ' · gain ' +
          fmt(c.gain) +
          ' · visits ' +
          c.visits +
          ' · score ' +
          fmt(c.score),
      );
      add(mind, 'p', 'Prediction · pre-update RMS ' + fmt(r.rms), 'prediction');
      inspect(mind, 'Predictor input and prediction', { input: r.input, prediction: r.prediction });
      add(mind, 'p', 'Retrieved answer · ' + (r.learned ? 'learned once' : 'repeat, no update'), 'answer');
      inspect(mind, 'Revealed coordinates', r.answer);
    } else add(mind, 'p', 'Quiet · no association selected');
    table(
      mind,
      'Alternative routes',
      ['Cue', 'Source', 'Question', 'Distance', 'Gain', 'Visits', 'Score'],
      r.proposals.map((v) => [v.cue, v.id, v.question, fmt(v.distance), fmt(v.gain), v.visits, fmt(v.score)]),
    );
    if (r.overlap) add(mind, 'p', 'Recall and association reached ' + c.id + ' together.');
    if (r.registration) {
      const reg = r.registration;
      add(mind, 'p', 'Registered ' + reg.case.id + ' · direct reminder · ' + verdict(reg.direct));
    }
    for (const v of r.resolution || []) {
      add(
        mind,
        'p',
        'Promotion ' +
          v.decision +
          ' · target ' +
          v.outcome +
          ' · control ' +
          v.control +
          ' · ' +
          kind.toLowerCase() +
          ' changes ' +
          v.changes +
          ' · sustained ' +
          verdict(v.sustained) +
          ' · strict ' +
          verdict(v.strict) +
          ' · direct reminder ' +
          verdict(v.direct),
      );
    }
    if (r.registration || r.baseline || r.resolution || r.follow)
      inspect(mind, 'Follow-up evidence', {
        registration: r.registration,
        baseline: r.baseline,
        observed: r.follow,
        resolution: r.resolution,
      });
    if (phase === 2) {
      const later = all.get(r.decision + 1);
      add(mind, 'h2', 'Next physical choice');
      if (later && later.sheet === r.sheet) {
        add(mind, 'p', 'First possible influence · ' + (later.before.F?.id || 'empty'));
        winners(mind, later);
        button(mind, 'Go to ' + later.decision, () => jump(later));
      } else add(mind, 'p', later ? 'Fresh sheet · thought cleared' : 'Next decision unavailable');
    }
  }
  filter.onchange = () => update();
  const prior = document.onkeydown;
  document.onkeydown = (e) => {
    if (panel.hidden) return prior(e);
    if (['INPUT', 'SELECT'].includes(e.target.tagName)) return;
    if (['ArrowLeft', 'ArrowRight', ' '].includes(e.key)) {
      e.preventDefault();
      if (e.key === ' ') reveal.click();
      else move(e.key === 'ArrowLeft' ? -1 : 1);
    }
  };
  show(!id);
  update(d.rows.find((r) => r.registration) || d.rows.find((r) => r.choice));
})();
