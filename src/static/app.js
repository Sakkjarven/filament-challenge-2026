/* Filament Inspector — клиентская логика (без зависимостей).
 *
 * Изображения кадров генерируются на сервере (/api/frame/...) и подгружаются
 * через fetch без перезагрузки страницы. Состояние просмотра дублируется в
 * hash URL (#split=val&seq=S0002&frame=3&view=overlay).
 */
(() => {
  'use strict';

  const SPLITS = [
    { id: 'val', label: 'val', title: 'Валидационная выборка' },
    { id: 'test', label: 'test', title: 'Тестовая выборка' },
    { id: 'train', label: 'train', title: 'Обучающая выборка' },
    { id: 'real', label: 'real', title: 'Реальные данные (без GT)' },
  ];
  const SPLIT_IDS = SPLITS.map((s) => s.id);
  const VIEW_KEYS = ['original', 'gt', 'pred', 'overlay', 'error', 'prob'];
  const VIEW_NAMES = {
    original: 'Оригинал',
    gt: 'Эталон (GT)',
    pred: 'Предсказание',
    overlay: 'Наложение',
    error: 'Ошибки',
    prob: 'Вероятность',
  };
  const METRIC_KEYS = ['dice', 'iou', 'precision', 'recall'];
  const METRIC_LABELS = { dice: 'Dice', iou: 'IoU', precision: 'Precision', recall: 'Recall' };
  const DEFAULT_VIEW = 'overlay';
  const LOADING_DELAY_MS = 110;

  const $ = (id) => document.getElementById(id);

  const state = {
    split: 'val',
    seq: null,
    item: null,
    frame: 0,
    view: DEFAULT_VIEW,
    lo: 1,
    hi: 99,
    gamma: 1.0,
    activeTab: 'viewer',
    splitCache: {},       // split -> { status: 'loading'|'ready'|'error', items: [], messages: [] }
    splitPromises: {},    // split -> Promise
    selectedBySplit: {},  // split -> seq id
    frameBySeq: {},       // "split/seq" -> frame
    metrics: null,
    metricsStatus: 'idle', // idle | loading | ready | error
    metricsError: null,
    metricsSplit: null,
    requestSeq: 0,
    controller: null,
    loadingTimer: null,
    contrastTimer: null,
    currentObjectUrl: null,
  };

  // ------------------------------------------------------------------ утилиты

  function esc(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
  }

  function fmtNum(n) {
    if (n === null || n === undefined || n === '') return '—';
    const v = Number(n);
    if (!Number.isFinite(v)) return '—';
    return Number.isInteger(v) ? String(v) : String(Math.round(v * 100) / 100);
  }

  function fmtInt(n) {
    const v = Number(n);
    return Number.isFinite(v) ? String(Math.round(v)) : '—';
  }

  function fmtMetric(n) {
    if (n === null || n === undefined) return '—';
    const v = Number(n);
    return Number.isFinite(v) ? v.toFixed(3) : '—';
  }

  function fmtText(v) {
    return v === null || v === undefined || v === '' ? '—' : String(v);
  }

  function fmtPercent(n) {
    const v = Number(n);
    if (!Number.isFinite(v)) return '—';
    return (Number.isInteger(v) ? String(v) : v.toFixed(1)) + '%';
  }

  function trimNum(v) {
    return String(Number(Number(v).toFixed(2)));
  }

  // ------------------------------------------------------------- выборки/списки

  function ensureSplit(split, force = false) {
    const cached = state.splitCache[split];
    if (!force && cached && cached.status === 'ready') return Promise.resolve(cached);
    if (!force && state.splitPromises[split]) return state.splitPromises[split];

    const prevItems = cached && cached.items ? cached.items : [];
    state.splitCache[split] = { status: 'loading', items: force ? prevItems : [], messages: [] };
    updateSplitButtons();

    const query = `split=${encodeURIComponent(split)}${force ? '&refresh=1' : ''}`;
    const promise = fetch(`/api/sequences?${query}`, {
      headers: { Accept: 'application/json' },
    })
      .then(async (res) => {
        let data = null;
        try { data = await res.json(); } catch (_) { /* ignore */ }
        if (!res.ok) {
          throw new Error((data && (data.message || data.error)) || `Ошибка сервера (${res.status})`);
        }
        return {
          status: 'ready',
          items: Array.isArray(data.sequences) ? data.sequences : [],
          messages: Array.isArray(data.messages) ? data.messages : [],
        };
      })
      .catch((err) => ({
        status: 'error',
        items: [],
        messages: [`Не удалось загрузить список последовательностей: ${err && err.message ? err.message : err}`],
      }))
      .then((result) => {
        state.splitCache[split] = result;
        delete state.splitPromises[split];
        updateSplitButtons();
        if (state.split === split) renderSeqList();
        return result;
      });

    state.splitPromises[split] = promise;
    return promise;
  }

  function updateSplitButtons() {
    document.querySelectorAll('#split-buttons .split-btn').forEach((btn) => {
      const id = btn.dataset.split;
      const active = id === state.split;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
      const countEl = btn.querySelector('.split-count');
      if (!countEl) return;
      const cache = state.splitCache[id];
      if (cache && cache.status === 'ready') countEl.textContent = String(cache.items.length);
      else if (cache && cache.status === 'loading') countEl.textContent = '…';
      else countEl.textContent = '–';
    });
  }

  function buildSplitButtons() {
    $('split-buttons').innerHTML = SPLITS.map((s) => (
      `<button type="button" class="split-btn" data-split="${s.id}" title="${esc(s.title)}" aria-pressed="false">` +
      `<span class="split-name">${esc(s.label)}</span>` +
      `<span class="split-count" aria-hidden="true">–</span>` +
      '</button>'
    )).join('');
  }

  function renderSeqList() {
    const listEl = $('seq-list');
    const msgEl = $('seq-messages');
    const cache = state.splitCache[state.split];

    if (!cache || (cache.status === 'loading' && !(cache.items && cache.items.length))) {
      listEl.innerHTML = '<div class="seq-empty">Загрузка…</div>';
    } else if (!cache.items || cache.items.length === 0) {
      listEl.innerHTML = '<div class="seq-empty">Нет доступных последовательностей</div>';
    } else {
      listEl.innerHTML = cache.items.map((it) => {
        const m = it.meta || {};
        const parts = [];
        if (m.cell_density != null && m.cell_snr != null) {
          parts.push(`${fmtNum(m.cell_density)}×${fmtNum(m.cell_snr)}`);
        } else if (m.cell_density != null) {
          parts.push(`плотн. ${fmtNum(m.cell_density)}`);
        } else if (m.cell_snr != null) {
          parts.push(`SNR ${fmtNum(m.cell_snr)}`);
        }
        if (m.camera_regime != null) parts.push(`кам. ${m.camera_regime}`);
        if (m.speed_regime != null) parts.push(String(m.speed_regime));

        const dots = [];
        dots.push(`<span class="dot ${it.has_gt ? 'dot-gt on' : 'dot-gt'}" title="${it.has_gt ? 'Есть эталон (GT)' : 'Нет эталона (GT)'}"></span>`);
        dots.push(`<span class="dot ${it.has_pred ? 'dot-pred on' : 'dot-pred'}" title="${it.has_pred ? 'Есть предсказание' : 'Предсказания нет'}"></span>`);
        if (it.has_prob) dots.push('<span class="dot dot-prob on" title="Есть карта вероятностей"></span>');
        if (it.metrics) dots.push('<span class="dot dot-metric on" title="Есть метрики"></span>');

        const selected = it.id === state.seq;
        const metaText = parts.join(' · ') || (it.kind === 'real' ? 'реальные данные' : '—');
        return `<button type="button" class="seq-item${selected ? ' is-selected' : ''}" role="option" aria-selected="${selected}" data-seq="${esc(it.id)}" title="${esc(it.id)}">` +
          `<span class="seq-main"><span class="seq-id">${esc(it.id)}</span><span class="seq-meta">${esc(metaText)}</span></span>` +
          `<span class="seq-dots">${dots.join('')}</span>` +
          '</button>';
      }).join('');
    }

    const messages = (cache && cache.messages) || [];
    msgEl.innerHTML = messages.map((msg) => `<p class="hint hint-warn">${esc(msg)}</p>`).join('');
  }

  // ------------------------------------------------------ выбор последовательности

  function availability(item) {
    const hasGt = !!(item && item.has_gt);
    const hasPred = !!(item && item.has_pred);
    const hasProb = !!(item && item.has_prob);
    return {
      original: true,
      gt: hasGt,
      pred: hasPred,
      overlay: hasGt || hasPred,
      error: hasGt && hasPred,
      prob: hasProb,
    };
  }

  function applySplitSelection(opts = {}) {
    const cache = state.splitCache[state.split];
    const items = cache && cache.status === 'ready' ? cache.items : [];
    let seqId = opts.preferSeq || state.selectedBySplit[state.split] || null;
    let item = items.find((it) => it.id === seqId) || null;
    if (!item && items.length) {
      item = items[0];
      seqId = item.id;
    }
    if (!item) seqId = null;
    state.selectedBySplit[state.split] = seqId;
    selectSequence(seqId, { keepFrame: opts.keepFrame !== false });
  }

  function selectSequence(seqId, opts = {}) {
    const cache = state.splitCache[state.split];
    const items = cache && cache.items ? cache.items : [];
    const item = seqId ? (items.find((it) => it.id === seqId) || null) : null;

    state.seq = item ? item.id : null;
    state.item = item;
    state.selectedBySplit[state.split] = state.seq;

    if (item) {
      const key = `${state.split}/${item.id}`;
      const nFrames = Math.max(1, Number(item.n_frames) || 1);
      const saved = opts.keepFrame !== false && state.frameBySeq[key] != null ? state.frameBySeq[key] : 0;
      state.frame = Math.min(Math.max(0, Number(saved) || 0), nFrames - 1);
      state.frameBySeq[key] = state.frame;

      const avail = availability(item);
      if (!avail[state.view]) state.view = avail.overlay ? 'overlay' : 'original';
    } else {
      state.frame = 0;
    }

    renderSeqList();
    renderViewButtons();
    renderTitle();
    renderFrameControls();
    renderLegend();
    renderMetricCards();
    renderHash();
    loadFrame();
  }

  async function selectSplit(split, opts = {}) {
    if (!SPLIT_IDS.includes(split)) return;
    state.split = split;
    state.seq = null;
    state.item = null;
    updateSplitButtons();

    const cached = state.splitCache[split];
    if (cached && cached.status === 'ready') {
      renderSeqList();
      applySplitSelection({ preferSeq: opts.preferSeq || null, keepFrame: opts.keepFrame !== false });
      return;
    }

    renderSeqList();
    renderViewButtons();
    renderTitle();
    renderFrameControls();
    renderMetricCards();
    renderLegend();
    showPlaceholder('Загрузка последовательностей…');
    renderHash();

    await ensureSplit(split);
    if (state.split !== split) return;
    renderSeqList();
    applySplitSelection({ preferSeq: opts.preferSeq || null, keepFrame: opts.keepFrame !== false });
  }

  // ------------------------------------------------------------- отрисовка UI

  function renderViewButtons() {
    const item = state.item;
    const avail = availability(item);
    document.querySelectorAll('#view-buttons .view-btn').forEach((btn) => {
      const view = btn.dataset.view;
      const ok = item ? !!avail[view] : false;
      const active = ok && view === state.view;
      btn.disabled = !ok;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-checked', String(active));
      let hint = '';
      if (!item) {
        hint = 'Сначала выберите последовательность';
      } else if (!ok) {
        if (view === 'gt') hint = item.kind === 'real' ? 'Для реальных данных эталона (GT) нет' : 'Файл mask.tif не найден';
        else if (view === 'pred') hint = 'Файл предсказания не найден';
        else if (view === 'prob') hint = 'Файл карты вероятностей (_prob.tif) не найден';
        else if (view === 'overlay') hint = 'Нужен хотя бы эталон (GT) или предсказание';
        else if (view === 'error') hint = 'Нужны и эталон (GT), и предсказание';
      }
      btn.title = hint || `Режим «${VIEW_NAMES[view]}»`;
    });
  }

  function frameLast() {
    return Math.max(0, (Number(state.item && state.item.n_frames) || 1) - 1);
  }

  function renderTitle() {
    const item = state.item;
    const eyebrow = $('title-eyebrow');
    const seqEl = $('title-seq');
    const chipsEl = $('meta-chips');
    const caption = $('stage-caption');

    if (!item) {
      eyebrow.textContent = `Выборка ${state.split}`;
      seqEl.textContent = '—';
      chipsEl.innerHTML = '';
      caption.textContent = '';
      return;
    }

    const kindText = item.kind === 'real' ? 'реальные данные' : 'синтетика';
    eyebrow.textContent = `Выборка ${state.split} · ${kindText}`;
    const titleText = `${item.id} · кадр ${state.frame} / ${frameLast()}`;
    seqEl.textContent = titleText;
    caption.textContent = `${titleText} · ${VIEW_NAMES[state.view]}`;

    const m = item.meta || {};
    const chips = [];
    if (m.cell_density != null) chips.push(`<span class="chip">плотность: <b>${esc(fmtNum(m.cell_density))}</b></span>`);
    if (m.cell_snr != null) chips.push(`<span class="chip">SNR: <b>${esc(fmtNum(m.cell_snr))}</b></span>`);
    if (m.camera_regime != null) chips.push(`<span class="chip">камера: <b>${esc(m.camera_regime)}</b></span>`);
    if (m.speed_regime != null) chips.push(`<span class="chip">скорость: <b>${esc(m.speed_regime)}</b></span>`);
    chips.push(`<span class="chip ${item.has_gt ? 'chip-ok' : 'chip-miss'}">GT: ${item.has_gt ? 'есть' : 'нет'}</span>`);
    chips.push(`<span class="chip ${item.has_pred ? 'chip-ok' : 'chip-miss'}">предсказание: ${item.has_pred ? 'есть' : 'нет'}</span>`);
    chips.push(`<span class="chip ${item.has_prob ? 'chip-ok' : 'chip-miss'}">вероятность: ${item.has_prob ? 'есть' : 'нет'}</span>`);
    chipsEl.innerHTML = chips.join('');
  }

  function renderFrameControls() {
    const item = state.item;
    const slider = $('frame-slider');
    const readout = $('frame-readout');
    const prev = $('frame-prev');
    const next = $('frame-next');

    if (!item) {
      slider.disabled = true;
      prev.disabled = true;
      next.disabled = true;
      slider.min = '0';
      slider.max = '0';
      slider.value = '0';
      readout.textContent = '— / —';
      return;
    }
    const last = frameLast();
    slider.disabled = last === 0;
    slider.min = '0';
    slider.max = String(last);
    slider.value = String(state.frame);
    readout.textContent = `${state.frame} / ${last}`;
    prev.disabled = state.frame <= 0;
    next.disabled = state.frame >= last;
  }

  function renderLegend() {
    const el = $('legend');
    const item = state.item;
    if (!item) {
      el.innerHTML = '';
      return;
    }
    const view = state.view;
    const parts = [];
    const sw = (cls) => `<span class="swatch ${cls}" aria-hidden="true"></span>`;
    const line = (cls) => `<span class="swatch-line ${cls}" aria-hidden="true"></span>`;

    if (view === 'original') {
      parts.push(`<span class="legend-item">${sw('sw-orig')}Исходный кадр</span>`);
      parts.push(`<span class="legend-note">контраст ${esc(fmtPercent(state.lo))}–${esc(fmtPercent(state.hi))} · гамма ${Number(state.gamma).toFixed(2)}</span>`);
    } else if (view === 'gt') {
      parts.push(`<span class="legend-item">${sw('sw-gt')}Эталонная маска (GT)</span>`);
    } else if (view === 'pred') {
      parts.push(`<span class="legend-item">${sw('sw-pred')}Предсказание модели</span>`);
    } else if (view === 'overlay') {
      if (item.has_gt) parts.push(`<span class="legend-item">${line('sw-gt')}GT (эталон) — контур</span>`);
      if (item.has_pred) parts.push(`<span class="legend-item">${line('sw-pred')}предсказание — контур</span>`);
      if (!item.has_gt) parts.push('<span class="legend-note">GT отсутствует — показаны только контуры предсказания</span>');
      if (!item.has_pred) parts.push('<span class="legend-note">предсказание отсутствует — показаны только контуры GT</span>');
      parts.push(`<span class="legend-note">контраст ${esc(fmtPercent(state.lo))}–${esc(fmtPercent(state.hi))} · гамма ${Number(state.gamma).toFixed(2)}</span>`);
    } else if (view === 'error') {
      parts.push(`<span class="legend-item">${sw('sw-tp')}TP — верно найдено</span>`);
      parts.push(`<span class="legend-item">${sw('sw-fp')}FP — ложные срабатывания</span>`);
      parts.push(`<span class="legend-item">${sw('sw-fn')}FN — пропущено</span>`);
    } else if (view === 'prob') {
      parts.push('<span class="legend-item legend-prob"><span>Вероятность:</span>' +
        '<span class="legend-prob-scale"><span>0</span><span class="gradient-bar" aria-hidden="true"></span><span>1</span></span></span>');
    }
    el.innerHTML = parts.join('');
  }

  function renderMetricCards() {
    const item = state.item;
    const metrics = item && item.metrics ? item.metrics : null;
    METRIC_KEYS.forEach((key) => {
      const el = $(`metric-${key}`);
      el.textContent = metrics ? fmtMetric(metrics[key]) : '—';
      const card = el.closest('.metric-card');
      if (card) card.classList.toggle('is-missing', !metrics || metrics[key] == null);
    });
    const hint = $('metrics-hint');
    let text = '';
    if (item) {
      if (item.kind === 'real') {
        text = 'Для real метрик нет: у реальных данных нет эталонной разметки (GT).';
      } else if (!metrics) {
        text = 'Метрик для этой последовательности пока нет — нет строки в outputs/metrics/per_sequence.csv.';
      } else if (METRIC_KEYS.every((k) => metrics[k] == null)) {
        text = 'В per_sequence.csv для этой последовательности нет числовых метрик.';
      }
    }
    hint.textContent = text;
    hint.hidden = !text;
  }

  // ------------------------------------------------------------ загрузка кадра

  function setLoading(on) {
    $('stage-loading').hidden = !on;
    $('stage').classList.toggle('is-loading', !!on);
  }

  function releaseObjectUrl() {
    if (state.currentObjectUrl) {
      URL.revokeObjectURL(state.currentObjectUrl);
      state.currentObjectUrl = null;
    }
  }

  function showPlaceholder(text) {
    clearTimeout(state.loadingTimer);
    setLoading(false);
    const img = $('frame-image');
    img.hidden = true;
    img.removeAttribute('src');
    releaseObjectUrl();
    $('download-link').hidden = true;
    $('stage-error').hidden = true;
    const ph = $('stage-placeholder');
    ph.textContent = text;
    ph.hidden = false;
  }

  function showFrameError(message) {
    clearTimeout(state.loadingTimer);
    setLoading(false);
    const img = $('frame-image');
    img.hidden = true;
    releaseObjectUrl();
    $('download-link').hidden = true;
    $('stage-placeholder').hidden = true;
    $('stage-error-text').textContent = message;
    $('stage-error').hidden = false;
  }

  function frameUrl() {
    const params = new URLSearchParams({
      view: state.view,
      contrast: `${trimNum(state.lo)},${trimNum(state.hi)}`,
      gamma: String(Number(Number(state.gamma).toFixed(2))),
    });
    return `/api/frame/${encodeURIComponent(state.split)}/${encodeURIComponent(state.seq)}/${state.frame}?${params.toString()}`;
  }

  function loadFrame() {
    const item = state.item;
    const token = ++state.requestSeq;
    if (state.controller) {
      try { state.controller.abort(); } catch (_) { /* ignore */ }
      state.controller = null;
    }
    clearTimeout(state.loadingTimer);

    if (!item || !state.seq) {
      const cache = state.splitCache[state.split];
      const msg = cache && cache.messages && cache.messages.length
        ? cache.messages[0]
        : 'Выберите последовательность в панели слева';
      showPlaceholder(msg);
      return;
    }

    const url = frameUrl();
    const controller = new AbortController();
    state.controller = controller;
    state.loadingTimer = setTimeout(() => {
      if (token === state.requestSeq) setLoading(true);
    }, LOADING_DELAY_MS);

    fetch(url, { signal: controller.signal, headers: { Accept: 'image/png' } })
      .then(async (res) => {
        if (token !== state.requestSeq) return;
        if (!res.ok) {
          let msg = `Не удалось получить кадр (HTTP ${res.status})`;
          try {
            const data = await res.json();
            if (data && (data.message || data.error)) msg = data.message || data.error;
          } catch (_) { /* не JSON — оставим общий текст */ }
          throw new Error(msg);
        }
        const blob = await res.blob();
        if (token !== state.requestSeq) return;
        const objectUrl = URL.createObjectURL(blob);
        const probe = new Image();
        probe.onload = () => {
          if (token !== state.requestSeq) {
            URL.revokeObjectURL(objectUrl);
            return;
          }
          clearTimeout(state.loadingTimer);
          releaseObjectUrl();
          state.currentObjectUrl = objectUrl;
          const img = $('frame-image');
          img.src = objectUrl;
          img.alt = `${item.id}, кадр ${state.frame}, режим «${VIEW_NAMES[state.view]}»`;
          img.hidden = false;
          $('stage-placeholder').hidden = true;
          $('stage-error').hidden = true;
          setLoading(false);
          const dl = $('download-link');
          dl.href = objectUrl;
          dl.download = `${item.id}_frame${String(state.frame).padStart(2, '0')}_${state.view}.png`;
          dl.hidden = false;
        };
        probe.onerror = () => {
          URL.revokeObjectURL(objectUrl);
          if (token !== state.requestSeq) return;
          showFrameError('Не удалось декодировать PNG-ответ сервера.');
        };
        probe.src = objectUrl;
      })
      .catch((err) => {
        if (token !== state.requestSeq) return;
        if (err && err.name === 'AbortError') return;
        showFrameError(err && err.message ? err.message : String(err));
      });
  }

  // ---------------------------------------------------- управление состоянием

  function setFrame(value) {
    const item = state.item;
    if (!item) return;
    const last = frameLast();
    const next = Math.min(Math.max(0, Math.round(Number(value) || 0)), last);
    if (next === state.frame) {
      renderFrameControls();
      return;
    }
    state.frame = next;
    state.frameBySeq[`${state.split}/${state.seq}`] = next;
    renderFrameControls();
    renderTitle();
    renderHash();
    loadFrame();
  }

  function stepFrame(delta) {
    if (!state.item) return;
    setFrame(state.frame + delta);
  }

  function setView(view) {
    const item = state.item;
    if (!item || !VIEW_KEYS.includes(view)) return;
    if (!availability(item)[view]) return;
    if (state.view === view) return;
    state.view = view;
    renderViewButtons();
    renderLegend();
    renderTitle();
    renderHash();
    loadFrame();
  }

  function updateContrastOutputs() {
    $('contrast-lo-out').textContent = fmtPercent(state.lo);
    $('contrast-hi-out').textContent = fmtPercent(state.hi);
    $('gamma-out').textContent = Number(state.gamma).toFixed(2);
  }

  function scheduleContrastReload() {
    updateContrastOutputs();
    renderLegend();
    renderHash();
    clearTimeout(state.contrastTimer);
    if (state.view === 'original' || state.view === 'overlay') {
      state.contrastTimer = setTimeout(() => loadFrame(), 120);
    }
  }

  function onContrastInput() {
    state.lo = Number($('contrast-lo').value);
    state.hi = Number($('contrast-hi').value);
    state.gamma = Number($('gamma').value);
    scheduleContrastReload();
  }

  function resetContrast() {
    state.lo = 1;
    state.hi = 99;
    state.gamma = 1.0;
    $('contrast-lo').value = '1';
    $('contrast-hi').value = '99';
    $('gamma').value = '1';
    scheduleContrastReload();
  }

  function renderHash() {
    const params = new URLSearchParams();
    params.set('split', state.split);
    if (state.seq) params.set('seq', state.seq);
    params.set('frame', String(state.frame));
    params.set('view', state.view);
    if (state.activeTab === 'metrics') params.set('tab', 'metrics');
    const hash = `#${params.toString()}`;
    if (location.hash !== hash) {
      try {
        history.replaceState(null, '', hash);
      } catch (_) {
        location.hash = hash;
      }
    }
  }

  function parseHash() {
    const raw = (location.hash || '').replace(/^#/, '');
    if (!raw) return {};
    const params = new URLSearchParams(raw);
    const out = {};
    const split = params.get('split');
    if (split && SPLIT_IDS.includes(split)) out.split = split;
    const seq = params.get('seq');
    if (seq) out.seq = seq;
    const frame = Number(params.get('frame'));
    if (Number.isFinite(frame) && frame >= 0) out.frame = Math.floor(frame);
    const view = params.get('view');
    if (view && VIEW_KEYS.includes(view)) out.view = view;
    const tab = params.get('tab');
    if (tab === 'viewer' || tab === 'metrics') out.tab = tab;
    return out;
  }

  // ------------------------------------------------------------------- вкладки

  function switchTab(tab) {
    if (tab !== 'viewer' && tab !== 'metrics') return;
    state.activeTab = tab;
    document.querySelectorAll('.tab').forEach((btn) => {
      const active = btn.dataset.tab === tab;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    $('panel-viewer').hidden = tab !== 'viewer';
    $('panel-metrics').hidden = tab !== 'metrics';
    $('panel-viewer').classList.toggle('is-active', tab === 'viewer');
    $('panel-metrics').classList.toggle('is-active', tab === 'metrics');
    if (tab === 'metrics' && state.metricsStatus === 'idle') loadMetrics();
    renderHash();
  }

  // ------------------------------------------------------------------- метрики

  async function loadMetrics(force = false) {
    if (state.metricsStatus === 'loading') return;
    if (!force && state.metricsStatus === 'ready') return;
    state.metricsStatus = 'loading';
    state.metricsError = null;
    renderMetrics();
    try {
      const res = await fetch('/api/metrics', { headers: { Accept: 'application/json' } });
      let data = null;
      try { data = await res.json(); } catch (_) { /* ignore */ }
      if (!res.ok) {
        throw new Error((data && (data.message || data.error)) || `Ошибка сервера (${res.status})`);
      }
      state.metrics = data;
      state.metricsStatus = 'ready';
      const splits = (data && data.splits_order) || [];
      if (!state.metricsSplit || !splits.includes(state.metricsSplit)) {
        state.metricsSplit = splits.includes(state.split) ? state.split : (splits[0] || null);
      }
    } catch (err) {
      state.metricsStatus = 'error';
      state.metricsError = err && err.message ? err.message : String(err);
    }
    renderMetrics();
  }

  function metricPairCells(block) {
    return METRIC_KEYS.map((k) => {
      const mean = block && block.mean ? block.mean[k] : null;
      const median = block && block.median ? block.median[k] : null;
      return `<td>${fmtMetric(mean)}</td><td>${fmtMetric(median)}</td>`;
    }).join('');
  }

  function tableHead(keyLabels) {
    const head1 = keyLabels.map((label) => `<th rowspan="2" class="cell-left">${esc(label)}</th>`).join('') +
      '<th rowspan="2">N</th>' +
      METRIC_KEYS.map((k) => `<th colspan="2" class="th-group">${METRIC_LABELS[k]}</th>`).join('');
    const head2 = METRIC_KEYS.map(() => '<th>среднее</th><th>медиана</th>').join('');
    return `<thead><tr>${head1}</tr><tr>${head2}</tr></thead>`;
  }

  function breakdownCard(title, subtitle, rows, keyCols) {
    const cols = keyCols.length;
    const head1 = keyCols.map((c) => `<th rowspan="2" class="cell-left">${esc(c.label)}</th>`).join('') +
      '<th rowspan="2">N</th>' +
      METRIC_KEYS.map((k) => `<th colspan="2" class="th-group">${METRIC_LABELS[k]}</th>`).join('');
    const head2 = METRIC_KEYS.map(() => '<th>среднее</th><th>медиана</th>').join('');
    const body = rows && rows.length
      ? rows.map((r) => {
        const keys = keyCols.map((c) => `<td class="cell-left">${esc(c.format ? c.format(r[c.key]) : fmtNum(r[c.key]))}</td>`).join('');
        const vals = METRIC_KEYS.map((k) => (
          `<td>${fmtMetric(r.mean && r.mean[k])}</td><td>${fmtMetric(r.median && r.median[k])}</td>`
        )).join('');
        return `<tr>${keys}<td>${fmtInt(r.n_sequences)}</td>${vals}</tr>`;
      }).join('')
      : `<tr><td class="cell-left muted" colspan="${cols + 9}">Нет данных для разбивки</td></tr>`;

    return `<div class="card table-card">
      <div class="card-head"><h3>${esc(title)}</h3><p class="muted small">${esc(subtitle)}</p></div>
      <div class="table-wrap"><table class="data-table"><thead><tr>${head1}</tr><tr>${head2}</tr></thead><tbody>${body}</tbody></table></div>
    </div>`;
  }

  function sequencesTable(block) {
    const rows = (block.rows || []).map((r) => `<tr>
      <td class="cell-left mono">${esc(r.sequence)}</td>
      <td>${fmtMetric(r.dice)}</td>
      <td>${fmtMetric(r.iou)}</td>
      <td>${fmtMetric(r.precision)}</td>
      <td>${fmtMetric(r.recall)}</td>
      <td>${fmtNum(r.cell_density)}</td>
      <td>${fmtNum(r.cell_snr)}</td>
      <td class="cell-left">${esc(fmtText(r.camera_regime))}</td>
      <td class="cell-left">${esc(fmtText(r.speed_regime))}</td>
      <td>${fmtNum(r.n_frames)}</td>
    </tr>`).join('');
    const body = rows || '<tr><td class="cell-left muted" colspan="10">Нет строк</td></tr>';
    return `<div class="card table-card">
      <div class="card-head"><h3>Последовательности выборки «${esc(state.metricsSplit)}»</h3><p class="muted small">Метрики из outputs/metrics/per_sequence.csv</p></div>
      <div class="table-wrap table-scroll"><table class="data-table">
        <thead><tr>
          <th class="cell-left">sequence</th><th>Dice</th><th>IoU</th><th>Precision</th><th>Recall</th>
          <th>плотность</th><th>SNR</th><th class="cell-left">камера</th><th class="cell-left">скорость</th><th>кадров</th>
        </tr></thead>
        <tbody>${body}</tbody>
      </table></div>
    </div>`;
  }

  function renderMetrics() {
    const root = $('metrics-root');
    if (!root) return;

    if (state.metricsStatus === 'loading' || state.metricsStatus === 'idle') {
      root.innerHTML = '<div class="card empty-state"><div class="spinner" aria-hidden="true"></div>' +
        '<h2>Загрузка метрик…</h2><p class="muted">Читаем <code>outputs/metrics/per_sequence.csv</code></p></div>';
      return;
    }

    if (state.metricsStatus === 'error') {
      root.innerHTML = `<div class="card empty-state">
        <div class="empty-icon warn" aria-hidden="true">!</div>
        <h2>Не удалось загрузить метрики</h2>
        <p class="muted">${esc(state.metricsError || 'Неизвестная ошибка')}</p>
        <button class="btn" type="button" id="metrics-retry">Повторить</button>
      </div>`;
      const retry = $('metrics-retry');
      if (retry) retry.addEventListener('click', () => loadMetrics(true));
      return;
    }

    const data = state.metrics;
    if (!data || !data.available) {
      root.innerHTML = `<div class="card empty-state">
        <div class="empty-icon" aria-hidden="true">∅</div>
        <h2>Метрик пока нет</h2>
        <p class="muted">${esc((data && data.message) || 'Файл outputs/metrics/per_sequence.csv не найден.')}</p>
        <p class="muted small">Метрики считаются по последовательностям и сохраняются в <code>outputs/metrics/per_sequence.csv</code> со столбцами
          <code>split, sequence, dice, iou, precision, recall, cell_density, cell_snr, camera_regime, speed_regime, n_frames</code>.
          Запустите оценку предсказаний (см. <code>RUN.md</code>) и нажмите «Обновить».</p>
        <button class="btn" type="button" id="metrics-retry">↻ Обновить</button>
      </div>`;
      const retry = $('metrics-retry');
      if (retry) retry.addEventListener('click', () => loadMetrics(true));
      return;
    }

    const splits = data.splits || {};
    const order = (data.splits_order || Object.keys(splits)).filter((name) => splits[name]);
    let active = state.metricsSplit;
    if (!active || !splits[active]) active = order[0] || null;
    state.metricsSplit = active;

    const summaryRows = order.map((name) => {
      const b = splits[name];
      return `<tr class="row-selectable${name === active ? ' is-selected' : ''}" data-metrics-split="${esc(name)}" tabindex="0" title="Показать разбивку для «${esc(name)}»">
        <td class="cell-left"><span class="split-pill">${esc(name)}</span></td>
        <td>${fmtInt(b.n_sequences)}</td>
        ${metricPairCells(b)}
      </tr>`;
    }).join('');

    const overall = data.overall;
    const overallRow = overall
      ? `<tr class="row-total"><td class="cell-left">Все последовательности</td><td>${fmtInt(overall.n_sequences)}</td>${metricPairCells(overall)}</tr>`
      : '';

    const activeBlock = active ? splits[active] : null;
    const realNote = data.real_note
      ? `<p class="note-banner"><span aria-hidden="true">ℹ</span> ${esc(data.real_note)}</p>`
      : '';

    const breakdownHtml = activeBlock ? `
      <div class="section-title">
        <h3>Разбивка выборки «${esc(active)}»</h3>
        <p class="muted small">Средние и медианные метрики по последовательностям внутри ячеек и режимов</p>
      </div>
      <div class="breakdown-grid">
        ${breakdownCard(`Ячейки плотность × SNR · ${active}`, 'cell_density × cell_snr', activeBlock.by_cell || [], [
          { key: 'cell_density', label: 'Плотность' },
          { key: 'cell_snr', label: 'SNR' },
        ])}
        ${breakdownCard(`Режим камеры · ${active}`, 'camera_regime', activeBlock.by_camera || [], [
          { key: 'camera_regime', label: 'Камера', format: fmtText },
        ])}
        ${breakdownCard(`Режим скорости · ${active}`, 'speed_regime', activeBlock.by_speed || [], [
          { key: 'speed_regime', label: 'Скорость', format: fmtText },
        ])}
      </div>
      ${sequencesTable(activeBlock)}
    ` : '';

    root.innerHTML = `
      <div class="metrics-head card">
        <div>
          <h2>Метрики сегментации</h2>
          <p class="muted">Строк в <code>per_sequence.csv</code>: ${fmtInt(data.n_rows)} · агрегаты по последовательностям (mean / median)</p>
        </div>
        <button class="btn ghost" type="button" id="metrics-refresh">↻ Обновить</button>
      </div>
      ${realNote}
      <div class="card table-card">
        <div class="card-head">
          <h3>Сводка по выборкам</h3>
          <p class="muted small">Нажмите на строку, чтобы выбрать выборку для разбивки ниже.</p>
        </div>
        <div class="table-wrap">
          <table class="data-table summary-table">
            ${tableHead(['Выборка'])}
            <tbody>${summaryRows}${overallRow}</tbody>
          </table>
        </div>
      </div>
      ${breakdownHtml}
    `;

    const refresh = $('metrics-refresh');
    if (refresh) refresh.addEventListener('click', () => loadMetrics(true));

    root.querySelectorAll('tr[data-metrics-split]').forEach((tr) => {
      const choose = () => {
        const name = tr.dataset.metricsSplit;
        if (!name || name === state.metricsSplit) return;
        state.metricsSplit = name;
        renderMetrics();
      };
      tr.addEventListener('click', choose);
      tr.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          choose();
        }
      });
    });
  }

  // ------------------------------------------------------------------ события

  function onKeyDown(e) {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target;
    const tag = t && t.tagName ? t.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (t && t.isContentEditable)) return;
    if (state.activeTab !== 'viewer') return;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stepFrame(-1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      stepFrame(1);
    }
  }

  function bindEvents() {
    document.querySelectorAll('.tab').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    $('split-buttons').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-split]');
      if (!btn) return;
      const split = btn.dataset.split;
      if (split && split !== state.split) selectSplit(split);
    });

    $('seq-list').addEventListener('click', (e) => {
      const btn = e.target.closest('.seq-item');
      if (!btn) return;
      const seqId = btn.dataset.seq;
      if (seqId && seqId !== state.seq) selectSequence(seqId, { keepFrame: true });
    });

    $('seq-refresh').addEventListener('click', async () => {
      const split = state.split;
      await ensureSplit(split, true);
      if (state.split === split) {
        renderSeqList();
        applySplitSelection({ keepFrame: true });
      }
    });

    $('frame-prev').addEventListener('click', () => stepFrame(-1));
    $('frame-next').addEventListener('click', () => stepFrame(1));
    $('frame-slider').addEventListener('input', (e) => setFrame(Number(e.target.value)));

    $('view-buttons').addEventListener('click', (e) => {
      const btn = e.target.closest('.view-btn');
      if (!btn || btn.disabled) return;
      setView(btn.dataset.view);
    });

    ['contrast-lo', 'contrast-hi', 'gamma'].forEach((id) => {
      $(id).addEventListener('input', onContrastInput);
    });
    $('reset-contrast').addEventListener('click', resetContrast);

    document.addEventListener('keydown', onKeyDown);
  }

  // --------------------------------------------------------------------- init

  async function init() {
    buildSplitButtons();
    bindEvents();
    updateContrastOutputs();

    const h = parseHash();
    state.split = h.split || 'val';
    if (h.view) state.view = h.view;
    updateSplitButtons();
    renderSeqList();
    if (h.tab === 'metrics') switchTab('metrics');

    await selectSplit(state.split, { preferSeq: h.seq || null, keepFrame: true });

    if (h.frame != null && state.seq) {
      const key = `${state.split}/${state.seq}`;
      const nFrames = Math.max(1, Number(state.item && state.item.n_frames) || 1);
      state.frameBySeq[key] = Math.min(h.frame, nFrames - 1);
      selectSequence(state.seq, { keepFrame: true });
    }

    // Догружаем остальные выборки, чтобы показать счётчики в переключателе.
    SPLITS.forEach((s) => {
      if (s.id !== state.split) ensureSplit(s.id);
    });

    // Метрики подгружаем заранее — вкладка откроется мгновенно.
    loadMetrics();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
