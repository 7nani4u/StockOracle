/* StockOracle 화면 확장: 레이아웃 3종 · 관심 종목 · 시장 국면 · 22거래일 예측 구간.
 * 새 수치를 만들지 않는다. 분석 결과(/api/stock), /api/quotes, /api/market/timing 이 준 값만 그린다.
 * index.html 의 전역 함수(analyze, showPage, setState)와 이벤트(so:result, so:state, so:page)에 기댄다. */
(function () {
  'use strict';

  const LAYOUTS = [
    {key: 'classic', name: '기존', hint: '이전 화면'},
    {key: 'terminal', name: '터미널', hint: '여러 패널을 한 화면에 · 고밀도'},
    {key: 'meridian', name: '인텔리전스', hint: '카드형 리포트 · 판단 먼저'},
    {key: 'horizon', name: '예측', hint: '기본 화면 · 1개월 예측 구간 중심'},
  ];
  // 레이아웃을 바꿀 때 차트 겹쳐 보기의 기본값. 이후 사용자가 켜고 끈 값은 그대로 둔다.
  const CHART_PRESET = {
    classic: {ma: true, vwap: true, profile: true, zones: true, pivot: true, rsi: true, macd: true},
    terminal: {ma: true, vwap: true, profile: true, zones: true, pivot: true, rsi: true, macd: true},
    meridian: {ma: true, vwap: false, profile: false, zones: true, pivot: false, rsi: false, macd: false},
    horizon: {ma: true, vwap: false, profile: false, zones: true, pivot: false, rsi: true, macd: false},
  };
  const WATCH_KEY = 'so_watchlist';
  const WATCH_MAX = 30;
  const SYMBOL_RE = /^([0-9][0-9A-Z]{5}\.(KS|KQ)|[A-Z][A-Z0-9]{0,9}([.\-][A-Z]{1,2})?)$/;
  const root = document.documentElement;

  const state = {
    layout: currentLayout(),
    result: null,
    quotes: {}, quoteState: 'idle', quoteAt: null, watchFilter: 'all',
    timing: null, timingState: 'loading',
  };

  // ── 도우미 ──
  function currentLayout() {
    const value = document.documentElement.getAttribute('data-layout');
    return LAYOUTS.some(l => l.key === value) ? value : 'horizon';
  }
  function append(node, children) {
    children.flat(3).forEach(child => {
      if (child == null || child === false || child === '') return;
      node.append(child.nodeType ? child : document.createTextNode(String(child)));
    });
    return node;
  }
  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([key, value]) => {
      if (value == null || value === false) return;
      if (key === 'class') node.className = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    });
    return append(node, children);
  }
  function svg(tag, attrs, ...children) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs || {}).forEach(([key, value]) => { if (value != null && value !== false) node.setAttribute(key, value); });
    return append(node, children);
  }
  const ICONS = {
    star: 'M12 3.5l2.6 5.3 5.9.9-4.3 4.1 1 5.8L12 16.9l-5.2 2.7 1-5.8L3.5 9.7l5.9-.9z',
    close: 'M6 6l12 12M18 6L6 18',
    refresh: 'M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7',
    download: 'M12 4v11M7 11l5 5 5-5M5 20h14',
    upload: 'M12 16V5M7 9l5-5 5 5M5 20h14',
    up: 'M12 19V5M6 11l6-6 6 6',
    down: 'M12 5v14M6 13l6 6 6-6',
    flat: 'M4 12h16M14 6l6 6-6 6',
    check: 'M5 12.5l4.5 4.5L19 7.5',
    watch: 'M12 8v5M12 16.5v.5M10.3 3.9L2.6 17.5A2 2 0 0 0 4.3 20.5h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z',
    bad: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM15 9l-6 6M9 9l6 6',
    search: 'M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM21 21l-4.3-4.3',
    home: 'M4 11l8-7 8 7M6 10v10h12V10',
    scan: 'M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M4 12h16',
    bolt: 'M13 3L5 13h6l-1 8 8-11h-6z',
    shield: 'M12 3l7 3v5c0 4.5-3 8.5-7 10-4-1.5-7-5.5-7-10V6z',
    layout: 'M4 5h16v14H4zM4 10h16M10 10v9',
    logo: 'M4 4v16h16M7 15l4-4 3 3 6-7',
  };
  const icon = (name, extra) => svg('svg', {class: 'ui-icon' + (extra ? ' ' + extra : ''), viewBox: '0 0 24 24', 'aria-hidden': 'true', focusable: 'false'},
    svg('path', {d: ICONS[name]}));
  const finite = v => v != null && v !== '' && Number.isFinite(Number(v));
  const isKr = symbol => /\.(KS|KQ)$/.test(String(symbol));
  const money = (v, kr) => {
    if (!finite(v)) return '—';
    const n = Number(v);
    if (kr) return Math.round(n).toLocaleString('ko-KR') + '원';
    const digits = Math.abs(n) < 1 ? 4 : 2;
    return '$' + n.toLocaleString('en-US', {minimumFractionDigits: digits, maximumFractionDigits: digits});
  };
  const signed = (v, digits = 2) => !finite(v) ? '—' : (Number(v) > 0 ? '+' : '') + Number(v).toFixed(digits) + '%';
  // 국내는 상승 빨강·하락 파랑, 미국은 상승 초록·하락 빨강(화면의 기존 관례와 같다).
  const dirClass = (v, kr) => !finite(v) || Number(v) === 0 ? 'so-flat' : Number(v) > 0 ? (kr ? 'so-up-kr' : 'so-up-us') : (kr ? 'so-dn-kr' : 'so-dn-us');
  const dirIcon = v => !finite(v) || Number(v) === 0 ? 'flat' : Number(v) > 0 ? 'up' : 'down';
  const call = (name, ...args) => { if (typeof window[name] === 'function') window[name](...args); };

  function spark(values, cls, width = 72, height = 24) {
    const data = (values || []).filter(finite).map(Number);
    if (data.length < 2) return h('span', {class: 'so-spark-empty'}, '');
    const low = Math.min(...data), span = Math.max(...data) - low || 1;
    const points = data.map((v, i) => `${(i / (data.length - 1) * (width - 4) + 2).toFixed(1)},${(height - 2 - (v - low) / span * (height - 4)).toFixed(1)}`).join(' ');
    return svg('svg', {class: 'so-spark ' + (cls || ''), viewBox: `0 0 ${width} ${height}`, width, height, 'aria-hidden': 'true'},
      svg('polyline', {points}));
  }

  function panel(id, title, extraClass) {
    const head = h('header', {class: 'so-panel-head'}, h('h2', {id: id + '-title'}, title), h('div', {class: 'so-actions'}));
    const body = h('div', {class: 'so-panel-body'});
    const node = h('section', {class: 'so-panel ' + (extraClass || ''), id, 'aria-labelledby': id + '-title'}, head, body);
    return {node, head, body, actions: head.lastChild};
  }
  const iconButton = (name, label, onclick) => h('button', {type: 'button', class: 'so-icon-btn', 'aria-label': label, title: label, onclick}, icon(name));
  const notice = (text, retry) => h('div', {class: 'so-empty', role: 'status'}, h('p', {}, text),
    retry ? h('button', {type: 'button', class: 'so-btn', onclick: retry}, '다시 시도') : null);
  const skeleton = rows => h('div', {class: 'so-skeleton', 'aria-busy': 'true', 'aria-label': '불러오는 중'},
    Array.from({length: rows}, () => h('i')));

  // ── 관심 종목 ──
  function watchList() {
    let raw = [];
    try { raw = JSON.parse(localStorage.getItem(WATCH_KEY) || '[]'); } catch (e) { raw = []; }
    return (Array.isArray(raw) ? raw : [])
      .filter(item => item && typeof item.symbol === 'string' && SYMBOL_RE.test(item.symbol))
      .slice(0, WATCH_MAX)
      .map(item => ({symbol: item.symbol, name: String(item.name || item.symbol).slice(0, 60)}));
  }
  function saveWatch(items) {
    try { localStorage.setItem(WATCH_KEY, JSON.stringify(items.slice(0, WATCH_MAX))); }
    catch (e) { toast('브라우저 저장 공간을 쓸 수 없어 관심 종목을 저장하지 못했습니다.'); }
    renderWatch();
    renderWatchToggle();
  }
  const watched = symbol => watchList().some(item => item.symbol === symbol);
  function toggleWatch(symbol, name) {
    if (!SYMBOL_RE.test(String(symbol))) { toast('이 종목은 관심 목록에 담을 수 없습니다.'); return; }
    const items = watchList();
    if (items.some(item => item.symbol === symbol)) saveWatch(items.filter(item => item.symbol !== symbol));
    else if (items.length >= WATCH_MAX) toast(`관심 종목은 ${WATCH_MAX}개까지 담을 수 있습니다.`);
    else { saveWatch(items.concat({symbol, name})); refreshQuotes(); }
  }

  let quoteRequest = 0;
  async function refreshQuotes() {
    const items = watchList();
    if (!items.length) { renderWatch(); return; }
    const id = ++quoteRequest;
    state.quoteState = Object.keys(state.quotes).length ? 'ready' : 'loading';
    renderWatch();
    try {
      const response = await fetch('/api/quotes?symbols=' + encodeURIComponent(items.map(i => i.symbol).join(',')));
      const data = await response.json();
      if (id !== quoteRequest) return;
      if (!response.ok || !data.quotes) throw new Error('quotes');
      state.quotes = data.quotes;
      state.quoteState = 'ready';
      state.quoteAt = new Date();
    } catch (e) {
      if (id !== quoteRequest) return;
      state.quoteState = 'error';
    }
    renderWatch();
  }

  function openSymbol(symbol) {
    if (dockView()) {
      closeDrawer({restore: false});
      // 눌렀던 줄이 서랍과 함께 사라지므로 초점을 본문으로 옮긴다.
      const main = document.getElementById('main');
      if (main) main.focus({preventScroll: true});
    }
    const input = document.getElementById('ticker-input');
    if (input) input.value = symbol;
    call('showPage', 'analysis');
    call('analyze', symbol);
  }

  const watch = panel('so-watch', '관심 종목', 'so-watch');
  function exportWatch() {
    const blob = new Blob([JSON.stringify(watchList(), null, 2)], {type: 'application/json'});
    const link = h('a', {href: URL.createObjectURL(blob), download: 'stockoracle-watchlist.json'});
    document.body.append(link); link.click(); link.remove();
    URL.revokeObjectURL(link.href);
  }
  function importWatch(file) {
    if (!file || file.size > 100000) { toast('관심 종목 파일을 읽을 수 없습니다.'); return; }
    file.text().then(text => {
      const incoming = JSON.parse(text);
      if (!Array.isArray(incoming)) throw new Error('not a list');
      const merged = watchList();
      incoming.forEach(item => {
        if (item && SYMBOL_RE.test(String(item.symbol)) && !merged.some(m => m.symbol === item.symbol)) {
          merged.push({symbol: String(item.symbol), name: String(item.name || item.symbol).slice(0, 60)});
        }
      });
      saveWatch(merged);
      refreshQuotes();
    }).catch(() => toast('관심 종목 파일 형식이 아닙니다.'));
  }
  const fileInput = h('input', {type: 'file', accept: 'application/json', class: 'so-file', 'aria-label': '관심 종목 파일 선택',
    onchange: event => { importWatch(event.target.files[0]); event.target.value = ''; }});
  watch.actions.append(
    iconButton('refresh', '시세 새로고침', refreshQuotes),
    iconButton('download', '관심 종목 내보내기', exportWatch),
    iconButton('upload', '관심 종목 가져오기', () => fileInput.click()),
    fileInput);

  function watchRow(item) {
    const quote = state.quotes[item.symbol];
    const kr = isKr(item.symbol);
    const code = item.symbol.replace(/\.(KS|KQ)$/, '');
    let values;
    if (quote && quote.ok) {
      values = [spark(quote.spark, dirClass(quote.change_pct, kr), 56, 22),
        h('span', {class: 'so-row-num'},
          h('b', {}, money(quote.price, kr)),
          h('span', {class: dirClass(quote.change_pct, kr)}, signed(quote.change_pct)),
          quote.stale ? h('small', {title: '실시간 조회에 실패해 일봉 종가를 표시합니다.'}, `${quote.as_of || ''} 종가`) : null)];
    } else if (state.quoteState === 'loading') values = [h('span', {class: 'so-row-num'}, h('small', {}, '불러오는 중'))];
    else values = [h('span', {class: 'so-row-num'}, h('small', {}, '시세 없음'))];
    return h('li', {class: 'so-row'},
      h('button', {type: 'button', class: 'so-row-main', onclick: () => openSymbol(item.symbol), 'aria-label': `${item.name} 분석 열기`},
        h('span', {class: 'so-row-name'}, h('b', {}, item.name), h('small', {}, code)), values),
      iconButton('close', `${item.name} 관심 해제`, () => toggleWatch(item.symbol, item.name)));
  }

  function renderWatch() {
    const items = watchList();
    handleCount.textContent = items.length || '';
    const title = watch.head.querySelector('h2');
    title.textContent = '관심 종목';
    if (items.length) title.append(h('span', {class: 'so-count'}, items.length));
    watch.body.textContent = '';
    if (!items.length) {
      watch.body.append(notice('담은 종목이 없습니다. 종목을 분석한 뒤 ‘관심 추가’를 누르면 국내·미국 시세가 여기에 모입니다.'));
      return;
    }
    if (state.quoteState === 'error') watch.body.append(notice('시세를 받지 못했습니다. 목록은 그대로 보관됩니다.', refreshQuotes));
    watch.body.append(h('div', {class: 'so-seg', role: 'group', 'aria-label': '시장 선택'},
      [['all', '전체'], ['KRX', '국내'], ['US', '미국']].map(([key, label]) =>
        h('button', {type: 'button', 'aria-pressed': String(state.watchFilter === key),
          onclick: () => { state.watchFilter = key; renderWatch(); }}, label))));
    [['KRX', '국내 · KRX · 원', items.filter(i => isKr(i.symbol))], ['US', '미국 · USD', items.filter(i => !isKr(i.symbol))]]
      .filter(([key, , rows]) => rows.length && (state.watchFilter === 'all' || state.watchFilter === key))
      .forEach(([, label, rows]) => watch.body.append(h('h3', {class: 'so-group'}, label), h('ul', {class: 'so-rows'}, rows.map(watchRow))));
    // 안내 줄은 시세가 오기 전에도 자리를 잡아 둔다(도착할 때 아래 내용이 밀리지 않게).
    const asked = state.quoteAt ? `${state.quoteAt.toLocaleTimeString('ko-KR', {hour: '2-digit', minute: '2-digit'})} 조회 · ` : '';
    watch.body.append(h('p', {class: 'so-foot'}, `${asked}거래소 시세보다 늦을 수 있습니다.`));
  }

  // ── 시장 국면 ──
  const regime = panel('so-regime', '시장 국면', 'so-regime');
  regime.actions.append(iconButton('refresh', '시장 국면 새로고침', () => refreshTiming()));

  async function refreshTiming() {
    if (!state.timing) { state.timingState = 'loading'; renderRegime(); }
    try {
      const response = await fetch('/api/market/timing');
      const data = await response.json();
      if (!response.ok || !Array.isArray(data.indices)) throw new Error('timing');
      state.timing = data;
      state.timingState = 'ready';
    } catch (e) {
      state.timingState = state.timing ? 'ready' : 'error';
    }
    renderRegime();
    renderStatusLine();
  }

  const TONE = {good: ['check', 'so-good'], watch: ['watch', 'so-watchtone'], bad: ['bad', 'so-bad']};
  function pastLine(item) {
    const past = item.past;
    if (!past || !past.trend || !past.all) return null;
    const text = `과거 '${item.trend_label}'일 때 ${past.horizon_sessions}거래일 안에 −5% 이상 밀린 비율 ${past.trend.adverse_5pct_rate_pct}% (전체 ${past.all.adverse_5pct_rate_pct}%)`;
    return h('p', {class: 'so-past' + (past.trend.distinct ? '' : ' so-weak')},
      past.trend.distinct ? text : text + ' — 우연과 구분되는 차이는 아닙니다.');
  }
  function pastSection(item) {
    const line = pastLine(item);
    if (!line || state.layout !== 'horizon') return line;
    return h('details', {class: 'so-details'}, h('summary', {}, '과거 기록 비교'), line);
  }
  function regimeCard(item) {
    const kr = item.market === 'KRX';
    if (!item.available) {
      return h('article', {class: 'so-index'}, h('div', {class: 'so-index-top'}, h('b', {}, item.label)),
        h('p', {class: 'so-past so-weak'}, item.reason || '자료가 없습니다.'));
    }
    const [mark, tone] = TONE[item.tone] || TONE.watch;
    return h('article', {class: 'so-index'},
      h('div', {class: 'so-index-top'}, h('b', {}, item.label),
        h('span', {class: 'so-index-num'}, h('span', {}, Number(item.close).toLocaleString('en-US', {maximumFractionDigits: 2})),
          h('span', {class: dirClass(item.change_pct, kr)}, signed(item.change_pct)))),
      h('p', {class: 'so-chip ' + tone}, icon(mark), h('span', {}, item.headline)),
      h('div', {class: 'so-index-mid'}, spark(item.spark, 'so-ink', 120, 30),
        h('dl', {class: 'so-facts'},
          h('div', {}, h('dt', {}, '분산일(25일)'), h('dd', {}, item.pressure === 'unknown' ? '판정 불가' : `${item.distribution_count}일`)),
          h('div', {}, h('dt', {}, '추세'), h('dd', {}, item.trend_label)),
          h('div', {}, h('dt', {}, '200일선 대비'), h('dd', {}, signed(item.vs_ma200_pct, 1))))),
      pastSection(item),
      h('small', {class: 'so-asof'}, `${item.as_of} 마감 기준`));
  }
  // 터미널: 지수 한 곳을 두 줄로. 과거 기록 비교는 접어 둔다.
  function regimeLine(item) {
    if (!item.available) return h('li', {}, h('div', {class: 'so-line'}, h('b', {}, item.label), h('small', {}, item.reason || '자료 없음')));
    const kr = item.market === 'KRX';
    const [mark, tone] = TONE[item.tone] || TONE.watch;
    return h('li', {},
      h('div', {class: 'so-line'}, h('b', {}, item.label), spark(item.spark, 'so-ink', 56, 18),
        h('span', {class: 'so-index-num'}, h('span', {}, Number(item.close).toLocaleString('en-US', {maximumFractionDigits: 2})),
          h('span', {class: dirClass(item.change_pct, kr)}, signed(item.change_pct)))),
      h('p', {class: 'so-chip ' + tone}, icon(mark), h('span', {}, item.headline)),
      h('small', {}, `분산일 ${item.pressure === 'unknown' ? '판정 불가' : item.distribution_count} · 200일선 ${signed(item.vs_ma200_pct, 1)} · ${item.as_of} 마감`));
  }
  function renderRegime() {
    regime.body.textContent = '';
    if (state.timingState === 'loading') { regime.body.append(skeleton(4)); return; }
    if (state.timingState === 'error') { regime.body.append(notice('시장 국면 자료를 받지 못했습니다.', refreshTiming)); return; }
    const data = state.timing;
    const compact = state.layout === 'terminal';
    [['KRX', '국내'], ['US', '미국']].forEach(([market, label]) => {
      const session = (data.sessions || {})[market];
      const items = data.indices.filter(i => i.market === market);
      regime.body.append(h('h3', {class: 'so-group'}, label, session && session.label ? h('span', {class: 'so-session'}, session.label) : null),
        compact ? h('ul', {class: 'so-compact'}, items.map(regimeLine)) : h('div', {class: 'so-index-grid'}, items.map(regimeCard)));
    });
    if (compact) {
      regime.body.append(h('details', {class: 'so-details'}, h('summary', {}, '과거 기록 비교'),
        data.indices.filter(i => i.available).map(i => h('div', {}, h('b', {class: 'so-note'}, i.label), pastLine(i)))));
    }
    regime.body.append(h('p', {class: 'so-foot'}, '지수 일봉 규칙(분산일·50/200일선·반등 확인)의 요약입니다. 매수·매도 신호가 아니며 종목 점수에 반영하지 않습니다.'));
  }

  // ── 분석 결과: 예측 구간 ──
  function forecastOf(d) {
    const f = d && d.prediction_outlook && d.prediction_outlook.forecast;
    if (!f) return {ok: false, reason: '예측 범위 자료가 없습니다.'};
    const [p10, p90] = f.range_p10_p90 || [], [p05, p95] = f.range_p05_p95 || [];
    if (f.status !== 'ok' || ![f.current_price, f.base_price, p05, p10, p90, p95].every(finite)) {
      return {ok: false, reason: f.reason || f.status_label || '가격 이력이 부족해 예측 범위를 만들지 않았습니다.'};
    }
    return {ok: true, f, kr: d.market === 'KRX' || d.currency === 'KRW', days: Number(f.horizon_days) || 22,
      now: Number(f.current_price), center: Number(f.base_price), p05: Number(p05), p10: Number(p10), p90: Number(p90), p95: Number(p95)};
  }
  // API 는 만기(22거래일) 값만 준다. 중간 시점은 무작위 보행 가정(폭은 √t, 중심은 t 에 비례)으로 이어 그린다.
  function pathAt(model, edge, t) {
    const ratio = t / model.days;
    return model.now * Math.exp(Math.log(model.center / model.now) * ratio + Math.log(edge / model.center) * Math.sqrt(ratio));
  }

  function fanChart(model, chartData) {
    const host = h('div', {class: 'so-fan'});
    const tip = h('div', {class: 'so-tip', hidden: true});
    const closes = (chartData.close || []).slice(-70).map(Number);
    const dates = (chartData.dates || []).slice(-70);
    if (closes.length < 2) { host.append(notice('가격 이력이 부족해 그래프를 그리지 않았습니다.')); return host; }
    const draw = () => {
      const width = Math.max(280, host.clientWidth || 640), small = width < 520, height = small ? 260 : 340;
      const all = closes.concat([model.p05, model.p95]);
      let low = Math.min(...all), high = Math.max(...all);
      const margin = (high - low) * 0.06 || high * 0.02;
      low -= margin; high += margin;
      const tickText = v => model.kr ? Math.round(v).toLocaleString('ko-KR') : String(Number(v.toFixed(2)));
      const pad = {top: 14, right: small ? 66 : 112, bottom: 26, left: Math.max(34, tickText(high).length * 6 + 10)};
      const plot = width - pad.left - pad.right, inner = height - pad.top - pad.bottom;
      const future = model.days, total = closes.length - 1 + future;
      const x = i => pad.left + (i / total) * plot;
      const y = v => pad.top + (1 - (v - low) / (high - low)) * inner;
      const start = closes.length - 1;
      const steps = Array.from({length: future + 1}, (_, t) => t);
      const path = edge => steps.map(t => [x(start + t), y(pathAt(model, edge, t))]);
      const line = points => points.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('');
      const band = (top, bottom) => line(path(top)) + path(bottom).reverse().map(p => 'L' + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('') + 'Z';
      const node = svg('svg', {viewBox: `0 0 ${width} ${height}`, width, height, role: 'img',
        'aria-label': `최근 ${closes.length}거래일 종가와 ${future}거래일 뒤 예측 구간. 80% 구간 ${money(model.p10, model.kr)}에서 ${money(model.p90, model.kr)}.`});
      // 눈금: 3~4개의 깔끔한 값
      const rough = (high - low) / 4, unit = Math.pow(10, Math.floor(Math.log10(rough)));
      const step = [1, 2, 2.5, 5, 10].map(m => m * unit).find(v => v >= rough);
      for (let v = Math.ceil(low / step) * step; v <= high; v += step) {
        node.append(svg('line', {class: 'so-grid', x1: pad.left, x2: pad.left + plot, y1: y(v), y2: y(v)}),
          svg('text', {class: 'so-tick', x: pad.left - 6, y: y(v) + 3.5, 'text-anchor': 'end'}, tickText(v)));
      }
      node.append(svg('rect', {class: 'so-future', x: x(start), y: pad.top, width: x(total) - x(start), height: inner}),
        svg('path', {class: 'so-band90', d: band(model.p95, model.p05)}),
        svg('path', {class: 'so-band80', d: band(model.p90, model.p10)}),
        svg('path', {class: 'so-history', d: line(closes.map((v, i) => [x(i), y(v)]))}),
        svg('path', {class: 'so-center', d: line(steps.map(t => [x(start + t), y(model.now * Math.pow(model.center / model.now, t / future))]))}),
        svg('line', {class: 'so-now', x1: x(start), x2: x(start), y1: pad.top, y2: pad.top + inner}),
        svg('circle', {class: 'so-dot', cx: x(start), cy: y(model.now), r: 4}));
      // 오른쪽 끝 값 — 겹치면 바깥 값(90% 구간)은 생략하고 표에서 읽는다.
      const taken = [];
      [['기준', model.center, true], ['상단 80', model.p90, true], ['하단 80', model.p10, true], ['상단 90', model.p95, false], ['하단 90', model.p05, false]]
        .forEach(([label, value, always]) => {
          const at = y(value);
          if (!always && taken.some(other => Math.abs(other - at) < 24)) return;
          if (always && taken.some(other => Math.abs(other - at) < 12)) return;
          taken.push(at);
          node.append(svg('text', {class: 'so-end' + (label === '기준' ? ' so-end-main' : ''), x: x(total) + 6, y: at + 4},
            small ? money(value, model.kr) : `${label} ${money(value, model.kr)}`));
        });
      // 예측 구간 폭이 좁으면 '현재' 날짜는 기준선 왼쪽에 붙여 목표일과 겹치지 않게 한다.
      const tight = x(total) - x(start) < 110;
      node.append(svg('text', {class: 'so-tick', x: x(0), y: height - 8}, String(dates[0] || '').slice(5)),
        svg('text', {class: 'so-tick', x: tight ? x(start) + 2 : x(start), y: height - 8, 'text-anchor': tight ? 'end' : 'middle'}, `${String(dates[start] || '').slice(5)} 현재`),
        svg('text', {class: 'so-tick', x: x(total), y: height - 8, 'text-anchor': 'end'}, String(model.f.target_date || '').slice(5) || `+${future}일`));
      const cross = svg('line', {class: 'so-cross', x1: 0, x2: 0, y1: pad.top, y2: pad.top + inner, visibility: 'hidden'});
      node.append(cross);
      const move = event => {
        const rect = node.getBoundingClientRect();
        const px = (event.clientX - rect.left) * (width / rect.width);
        const index = Math.max(0, Math.min(total, Math.round((px - pad.left) / plot * total)));
        cross.setAttribute('x1', x(index)); cross.setAttribute('x2', x(index)); cross.setAttribute('visibility', 'visible');
        tip.textContent = '';
        if (index <= start) tip.append(h('b', {}, dates[index] || ''), h('span', {}, '종가 ' + money(closes[index], model.kr)));
        else {
          const t = index - start;
          tip.append(h('b', {}, `${t}거래일 뒤${t === future ? '' : ' (보간)'}`),
            [['90% 상단', model.p95], ['80% 상단', model.p90]].map(([l, e]) => h('span', {}, `${l} ${money(pathAt(model, e, t), model.kr)}`)),
            h('span', {}, `기준 ${money(model.now * Math.pow(model.center / model.now, t / future), model.kr)}`),
            [['80% 하단', model.p10], ['90% 하단', model.p05]].map(([l, e]) => h('span', {}, `${l} ${money(pathAt(model, e, t), model.kr)}`)));
        }
        tip.hidden = false;
        const left = x(index) / width * rect.width;
        tip.style.left = `${Math.min(rect.width - tip.offsetWidth - 4, Math.max(4, left + (left > rect.width / 2 ? -tip.offsetWidth - 12 : 12)))}px`;
      };
      const leave = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); };
      node.addEventListener('pointermove', move);
      node.addEventListener('pointerleave', leave);
      host.textContent = '';
      host.append(node, tip);
    };
    let lastWidth = 0;
    new ResizeObserver(() => {
      if (host.clientWidth && Math.abs(host.clientWidth - lastWidth) > 2) { lastWidth = host.clientWidth; draw(); }
    }).observe(host);
    requestAnimationFrame(draw);
    return host;
  }

  const legend = () => h('ul', {class: 'so-legend'},
    [['so-key-history', '실제 종가'], ['so-key-center', '기준 경로'], ['so-key-80', '80% 구간'], ['so-key-90', '90% 구간']]
      .map(([cls, label]) => h('li', {}, h('i', {class: cls}), label)));

  const move = (value, now) => signed((value / now - 1) * 100, 1);
  // '142,199 – 239,876원' — 좁으면 두 값 사이에서만 줄이 바뀐다.
  const priceRange = (low, high, kr) => [h('span', {}, `${money(low, kr).replace(/원$/, '')} –`), ' ', h('span', {}, money(high, kr))];
  // 예측 화면: 그래프 오른쪽 끝의 작은 글씨를 읽지 않아도 되도록 핵심 수치를 위에 크게 적는다.
  function fanStats(model) {
    const cell = (label, value, note) => h('div', {}, h('dt', {}, label), h('dd', {}, value), h('dd', {class: 'so-fan-note'}, note));
    return h('dl', {class: 'so-fan-stats'},
      cell('기준 경로', money(model.center, model.kr), `현재 대비 ${move(model.center, model.now)}`),
      cell('80% 구간', priceRange(model.p10, model.p90, model.kr), `${move(model.p10, model.now)} ~ ${move(model.p90, model.now)}`),
      cell('90% 구간', priceRange(model.p05, model.p95, model.kr), `${move(model.p05, model.now)} ~ ${move(model.p95, model.now)}`),
      cell('목표일', model.f.target_date || `+${model.days}일`, `${model.days}거래일 뒤`));
  }

  const phone = window.matchMedia('(max-width: 600px)');
  function rangeTable(model) {
    const cols = [['하단 90%', model.p05], ['하단 80%', model.p10], ['기준', model.center], ['상단 80%', model.p90], ['상단 90%', model.p95]];
    const change = v => h('td', {class: dirClass(v - model.now, model.kr)}, signed((v / model.now - 1) * 100, 1));
    if (phone.matches) {
      return h('table', {class: 'so-table so-table-tall'},
        h('thead', {}, h('tr', {}, h('th', {scope: 'col'}, `${model.days}거래일 뒤`), h('th', {scope: 'col'}, '가격'), h('th', {scope: 'col'}, '현재 대비'))),
        h('tbody', {}, cols.slice().reverse().map(([label, v]) => h('tr', {}, h('th', {scope: 'row'}, label), h('td', {}, money(v, model.kr)), change(v)))));
    }
    return h('div', {class: 'so-table-wrap'}, h('table', {class: 'so-table'},
      h('thead', {}, h('tr', {}, h('th', {scope: 'col'}, ''), cols.map(([label]) => h('th', {scope: 'col'}, label)))),
      h('tbody', {},
        h('tr', {}, h('th', {scope: 'row'}, `${model.days}거래일 뒤`), cols.map(([, v]) => h('td', {}, money(v, model.kr)))),
        h('tr', {}, h('th', {scope: 'row'}, '현재 대비'), cols.map(([, v]) => change(v))))));
  }

  function rangeBar(model) {
    const low = Math.min(model.p05, model.now), high = Math.max(model.p95, model.now), span = high - low || 1;
    const at = v => ((v - low) / span * 100).toFixed(2) + '%';
    const block = (from, to, cls) => h('i', {class: cls, style: `left:${at(from)};width:${((to - from) / span * 100).toFixed(2)}%`});
    return h('div', {class: 'so-range'},
      h('div', {class: 'so-range-track', role: 'img', 'aria-label': `80% 구간 ${money(model.p10, model.kr)}에서 ${money(model.p90, model.kr)}, 현재 ${money(model.now, model.kr)}`},
        block(model.p05, model.p95, 'so-r90'), block(model.p10, model.p90, 'so-r80'),
        h('i', {class: 'so-r-center', style: `left:${at(model.center)}`}),
        h('i', {class: 'so-r-now', style: `left:${at(model.now)}`}, h('em', {}, '현재'))),
      h('div', {class: 'so-range-ends'},
        h('span', {}, h('small', {}, '90% 하단'), money(model.p05, model.kr)),
        h('span', {}, h('small', {}, `80% 구간 · 기준 ${money(model.center, model.kr)}`), `${money(model.p10, model.kr)} – ${money(model.p90, model.kr)}`),
        h('span', {}, h('small', {}, '90% 상단'), money(model.p95, model.kr))));
  }

  // ── 신뢰도 · 위험 · 판단 · 시나리오 ──
  function confidenceOf(d) {
    const c = d.signal_confidence || {};
    if (!finite(c.confidence)) return null;
    const ci = c.confidence_interval || {};
    return {value: Number(c.confidence), low: finite(ci.lower) ? Number(ci.lower) : null, high: finite(ci.upper) ? Number(ci.upper) : null,
      reasons: c.cap_reasons || []};
  }
  function gauge(confidence) {
    const R = 74, arc = (from, to) => {
      const point = v => [90 - R * Math.cos(Math.PI * v / 100), 88 - R * Math.sin(Math.PI * v / 100)];
      const [a, b] = [point(from), point(to)];
      return `M${a[0].toFixed(1)} ${a[1].toFixed(1)}A${R} ${R} 0 0 1 ${b[0].toFixed(1)} ${b[1].toFixed(1)}`;
    };
    const value = Math.max(0, Math.min(100, confidence.value));
    return svg('svg', {class: 'so-gauge', viewBox: '0 0 180 104', role: 'img', 'aria-label': `신호 신뢰도 100점 중 ${value.toFixed(0)}점`},
      svg('path', {class: 'so-gauge-track', d: arc(0, 100)}),
      confidence.low != null && confidence.high != null ? svg('path', {class: 'so-gauge-ci', d: arc(Math.max(0, confidence.low), Math.min(100, confidence.high))}) : null,
      value > 0 ? svg('path', {class: 'so-gauge-fill', d: arc(0, value)}) : null,
      svg('text', {class: 'so-gauge-num', x: 90, y: 80, 'text-anchor': 'middle'}, value.toFixed(0)),
      svg('text', {class: 'so-gauge-cap', x: 90, y: 100, 'text-anchor': 'middle'},
        confidence.low != null ? `범위 ${confidence.low.toFixed(0)}–${confidence.high.toFixed(0)}` : '100점 만점'));
  }
  const RISK_LEVEL = {low: 1, medium: 2, high: 3, critical: 3};
  const LEVEL_WORD = {low: '낮음', medium: '보통', high: '높음', critical: '매우 높음'};
  function meter(label, key, word, reasons) {
    const level = RISK_LEVEL[key] || 0;
    const tone = level === 1 ? 'so-good' : level === 2 ? 'so-watchtone' : level === 3 ? 'so-bad' : '';
    return h('div', {class: 'so-meter ' + tone},
      h('div', {class: 'so-meter-head'}, h('span', {}, label), h('b', {}, level ? icon(level === 1 ? 'check' : level === 2 ? 'watch' : 'bad') : null, word || '판정 불가')),
      h('div', {class: 'so-meter-bar', 'aria-hidden': 'true'}, [1, 2, 3].map(i => h('i', {class: i <= level ? 'on' : ''}))),
      reasons && reasons.length ? h('ul', {class: 'so-reasons'}, reasons.slice(0, 4).map(r => h('li', {}, r))) : null);
  }
  function riskBlock(d) {
    const trade = (d.trade_plan || {}).risk || {};
    const event = d.event_risk || {};
    return [meter('가격 변동 위험', trade.key, trade.label, trade.reasons),
      meter('이벤트 위험', event.level, LEVEL_WORD[event.level], event.reasons)];
  }
  function probabilityLine(d) {
    const cal = d.probability_calibration || {};
    if (!finite(d.prob_up) || !finite(d.prob_down)) return null;
    const word = cal.applied ? '확률' : '점수';
    const weak = cal.applied && finite(cal.slope) && Math.abs(Number(cal.slope)) < 0.2;
    return h('div', {class: 'so-prob'},
      h('div', {class: 'so-prob-bar', 'aria-hidden': 'true'}, h('i', {style: `width:${Math.max(0, Math.min(100, Number(d.prob_up)))}%`})),
      h('p', {}, `상승 ${word} ${Number(d.prob_up).toFixed(1)}% · 하락 ${word} ${Number(d.prob_down).toFixed(1)}%`),
      h('small', {}, !cal.applied ? '규칙 점수 기반 값이며 검증된 상승 확률이 아닙니다.'
        : weak ? '과거 빈도에 맞춰 보정한 값입니다. 종목별 방향을 가려내는 힘은 낮습니다(시장 평균 상승률 부근).' : '과거 빈도에 맞춰 보정한 값입니다.'),
      cal.applied && finite(d.prob_up_raw) && finite(d.prob_down_raw)
        ? h('small', {}, `신호 점수 상승 ${Number(d.prob_up_raw).toFixed(0)} · 하락 ${Number(d.prob_down_raw).toFixed(0)} (보정 전)`) : null);
  }
  const verdictOf = d => (d.trade_plan || {}).verdict || (d.prediction_outlook || {}).decision || null;
  function verdictBlock(d) {
    const verdict = verdictOf(d);
    if (!verdict) return h('p', {class: 'so-empty'}, '판단 자료가 없습니다.');
    return h('div', {class: 'so-verdict so-tone-' + (verdict.tone || 'neutral')}, h('b', {}, verdict.label), h('p', {}, verdict.text || verdict.summary || ''));
  }
  function scenarios(d, model) {
    const list = (d.prediction_outlook || {}).scenarios || [];
    if (!list.length) return null;
    return h('div', {class: 'so-scenarios'}, list.map(s => h('article', {class: 'so-scenario so-sc-' + s.key},
      h('header', {}, icon(s.key === 'upside' ? 'up' : s.key === 'sideways' ? 'flat' : 'down'), h('h3', {}, s.label),
        finite(s.probability) ? h('b', {}, `${Number(s.probability).toFixed(0)}%`) : null),
      (s.price_range || []).every(finite) && (s.price_range || []).length === 2
        ? h('p', {class: 'so-scenario-price'}, `${money(s.price_range[0], model.kr)} – ${money(s.price_range[1], model.kr)}`) : null,
      finite(s.touch_probability) ? h('small', {}, `기간 안에 닿을 가능성 ${Number(s.touch_probability).toFixed(0)}% (변동성 기준)`) : null,
      (s.conditions || []).length ? h('ul', {class: 'so-reasons'}, s.conditions.slice(0, 3).map(c => h('li', {}, c))) : null)));
  }
  const methodNote = model => h('p', {class: 'so-foot'},
    `${model.f.method || '변동성 분위 구간'} · 목표일 ${model.f.target_date || '미정'}. 구간은 최근 변동성으로 계산한 통계적 범위이며 적중을 보장하지 않습니다. 그래프의 중간 시점은 만기 값을 √t 로 이은 표시용 보간입니다.`);

  const insight = h('section', {id: 'so-insight', 'aria-label': '예측과 위험 요약'});
  function renderInsight() {
    insight.textContent = '';
    renderContext();
    const d = state.result;
    if (!d || state.layout === 'classic') return;
    const model = forecastOf(d);
    const confidence = confidenceOf(d);
    const box = (title, cls, ...children) => { const p = panel('so-i-' + cls, title, 'so-i-' + cls); append(p.body, children); return p.node; };
    const confidenceBox = () => confidence
      ? [gauge(confidence), h('p', {class: 'so-note'}, '근거 점수들이 서로 얼마나 맞는지를 나타냅니다. 적중 확률이 아닙니다.'),
        confidence.reasons.length ? h('ul', {class: 'so-reasons'}, confidence.reasons.slice(0, 2).map(r => h('li', {}, r))) : null]
      : h('p', {class: 'so-empty'}, '신뢰도 자료가 없습니다.');
    const forecastMissing = () => h('p', {class: 'so-empty'}, model.reason);

    if (state.layout === 'terminal') {
      const stats = model.ok ? [['일 변동성 σ', signed(model.f.sigma_daily_pct).replace('+', '')], ['구간 변동성', signed(model.f.sigma_horizon_pct, 1).replace('+', '')],
        ['기대 수익률', signed(model.f.expected_return_pct)], ['방향', model.f.direction || '—'], ['불확실성', model.f.uncertainty || '—']] : [];
      if (confidence) stats.push(['신호 신뢰도', `${confidence.value.toFixed(0)}${confidence.low != null ? ` (${confidence.low.toFixed(0)}–${confidence.high.toFixed(0)})` : ''}`]);
      const risk = (d.trade_plan || {}).risk, event = d.event_risk;
      if (risk) stats.push(['가격 위험', risk.label]);
      if (event) stats.push(['이벤트 위험', LEVEL_WORD[event.level] || '—']);
      insight.append(box(`${model.ok ? model.days : 22}거래일 예측 구간`, 'range', model.ok ? rangeTable(model) : forecastMissing(),
          h('dl', {class: 'so-stats'}, stats.map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, v))))),
        box('판단', 'verdict', verdictBlock(d), probabilityLine(d)),
        box('위험', 'risk', riskBlock(d)));
    } else if (state.layout === 'meridian') {
      insight.append(h('div', {class: 'so-trio'},
          box('지금 할 일', 'verdict', verdictBlock(d), probabilityLine(d)),
          box('신호 신뢰도', 'confidence', confidenceBox()),
          box('위험', 'risk', riskBlock(d))),
        box(`앞으로 ${model.ok ? model.days : 22}거래일 가격 범위`, 'range', model.ok ? [rangeBar(model), methodNote(model)] : forecastMissing()));
    } else {
      const fan = box(`${model.ok ? model.days : 22}거래일 예측 구간`, 'fan', model.ok ? [fanStats(model), legend(), fanChart(model, d.chart_data || {}),
        h('details', {class: 'so-details'}, h('summary', {}, '표로 보기'), rangeTable(model)), methodNote(model)] : forecastMissing());
      if (model.ok) fan.querySelector('.so-actions').append(h('p', {class: 'so-now-price'}, '현재 ', h('b', {}, money(model.now, model.kr)),
        h('span', {class: dirClass(d.pct_change, model.kr)}, signed(d.pct_change))));
      insight.append(h('div', {class: 'so-hero'}, fan,
          h('div', {class: 'so-hero-side'},
            box('방향', 'verdict', verdictBlock(d), probabilityLine(d)),
            box('신호 신뢰도', 'confidence', confidenceBox()),
            box('위험', 'risk', riskBlock(d)))),
        model.ok ? scenarios(d, model) : null);
    }
  }

  // ── 예측 화면의 상단 요약 — 예측 그래프가 화면 밖으로 나가면 전광판 자리를 대신한다 ──
  const context = h('button', {type: 'button', class: 'so-context', hidden: true,
    onclick: () => { const fan = document.getElementById('so-i-fan'); if (fan) fan.scrollIntoView({behavior: 'smooth', block: 'start'}); }});
  function renderContext() {
    context.textContent = '';
    const d = state.result;
    const model = d && state.layout === 'horizon' ? forecastOf(d) : null;
    if (!model || !model.ok) return;
    const block = (cls, label, ...value) => h('span', {class: cls}, h('small', {}, label), h('b', {}, value));
    append(context, [
      block('so-context-price', d.company || d.symbol, money(model.now, model.kr), ' ', h('em', {class: dirClass(d.pct_change, model.kr)}, signed(d.pct_change))),
      block('so-context-range', `${model.days}일 80% 구간`, priceRange(model.p10, model.p90, model.kr)),
      block('so-context-center', '기준 경로', money(model.center, model.kr)),
      icon('up')]);
    context.setAttribute('aria-label', `${d.company || d.symbol} 예측 그래프로 올라가기. 현재 ${money(model.now, model.kr)}, ${model.days}거래일 80% 구간 ${money(model.p10, model.kr)}에서 ${money(model.p90, model.kr)}`);
  }
  let contextFrame = 0;
  function updateContext() {
    contextFrame = 0;
    const topbar = document.querySelector('.topbar');
    const fan = document.getElementById('so-i-fan');
    // offsetParent 가 없으면 다른 화면(홈·스캔)을 보고 있다.
    const bar = topbar ? topbar.getBoundingClientRect().bottom : 0;
    const show = state.layout === 'horizon' && !!topbar && !!fan && fan.offsetParent !== null && context.childNodes.length > 0
      && fan.getBoundingClientRect().bottom < Math.max(0, bar);
    // 좁은 화면은 상단바가 함께 밀려 올라가므로, 그때는 요약을 화면 위에 띄운다.
    const floating = show && bar <= 0;
    const ticker = document.getElementById('market-ticker');
    if (floating && context.parentNode !== document.body) document.body.append(context);
    else if (!floating && context.parentNode === document.body && ticker) ticker.after(context);
    context.classList.toggle('so-context-floating', floating);
    context.hidden = !show;
    root.toggleAttribute('data-so-context', show && !floating);
  }
  const queueContext = () => { if (!contextFrame) contextFrame = requestAnimationFrame(updateContext); };

  // ── 결과 머리글의 '관심 추가' ──
  const watchToggle = h('button', {type: 'button', class: 'alert-result-btn so-watch-toggle', hidden: true,
    onclick: () => { const d = state.result; if (d) toggleWatch(d.symbol, d.company || d.symbol); }});
  function renderWatchToggle() {
    const d = state.result;
    watchToggle.hidden = !(d && d.symbol);
    if (!d || !d.symbol) return;
    const on = watched(d.symbol);
    watchToggle.textContent = '';
    watchToggle.append(icon('star', on ? 'so-filled' : ''), h('span', {}, on ? '관심 해제' : '관심 추가'));
    watchToggle.setAttribute('aria-pressed', String(on));
  }

  // ── 레이아웃별 내비게이션 ──
  const NAV = [['analysis', '분석', 'search'], ['scan', '스캔', 'scan'], ['kr-longterm', '국내 장기', 'star'], ['kr-surge', '국내 급등', 'bolt'],
    ['us-longterm', '미국 장기', 'star'], ['us-surge', '미국 급등', 'bolt']];
  let activePage = 'analysis';
  function goHome() { call('showPage', 'analysis'); call('setState', 'empty'); }
  function topNav() {
    const nav = h('nav', {class: 'so-topnav', 'aria-label': '주요 메뉴'},
      h('button', {type: 'button', class: 'so-brand', onclick: goHome}, icon('logo'), 'StockOracle'),
      h('div', {class: 'so-topnav-links'},
        NAV.map(([page, label]) => h('button', {type: 'button', 'data-so-page': page, onclick: () => call('showPage', page)}, label)),
        h('button', {type: 'button', onclick: () => call('openMarketDrawer', 'KR')}, '시장 위험')));
    return nav;
  }
  const nav = topNav();
  function markNav() {
    nav.querySelectorAll('[data-so-page]').forEach(button => {
      if (button.getAttribute('data-so-page') === activePage) button.setAttribute('aria-current', 'page');
      else button.removeAttribute('aria-current');
    });
  }

  const statusLine = h('div', {class: 'so-statusline', role: 'status'});
  function renderStatusLine() {
    statusLine.textContent = '';
    const data = state.timing;
    if (!data) return;
    [['KRX', '국내'], ['US', '미국']].forEach(([key, label]) => {
      const session = (data.sessions || {})[key];
      if (session && session.label) statusLine.append(h('span', {}, `${label} ${session.label}`));
    });
    data.indices.filter(i => i.available).forEach(i => statusLine.append(h('span', {}, `${i.label} `,
      h('b', {class: dirClass(i.change_pct, i.market === 'KRX')}, signed(i.change_pct)))));
    statusLine.append(h('span', {class: 'so-statusline-note'}, '지수는 마감 기준'));
  }

  // ── 레이아웃 선택 ──
  const picker = h('div', {class: 'so-picker'});
  const pickerMenu = h('div', {class: 'so-picker-menu', role: 'menu', hidden: true},
    LAYOUTS.map(l => h('button', {type: 'button', role: 'menuitemradio', 'data-so-layout': l.key, onclick: () => { setLayout(l.key); closePicker(); }},
      h('b', {}, l.name), h('small', {}, l.hint))));
  const pickerButton = h('button', {type: 'button', class: 'icon-btn so-picker-btn', 'aria-haspopup': 'menu', 'aria-expanded': 'false',
    'aria-label': '화면 디자인 선택', title: '화면 디자인 선택',
    onclick: () => { pickerMenu.hidden = !pickerMenu.hidden; pickerButton.setAttribute('aria-expanded', String(!pickerMenu.hidden)); }}, icon('layout'));
  function closePicker() { pickerMenu.hidden = true; pickerButton.setAttribute('aria-expanded', 'false'); }
  picker.append(pickerButton, pickerMenu);
  document.addEventListener('click', event => { if (!picker.contains(event.target)) closePicker(); });
  document.addEventListener('keydown', event => { if (event.key === 'Escape') closePicker(); });

  function setLayout(key) {
    if (!LAYOUTS.some(l => l.key === key)) return;
    state.layout = key;
    root.setAttribute('data-layout', key);
    try { localStorage.setItem('so_layout', key); } catch (e) { /* 저장 불가: 이번 방문에만 적용 */ }
    // 인텔리전스는 밝은 화면이 기본이다. 사용자가 명암을 고른 적이 있으면 그 선택을 따른다.
    let chosen = null;
    try { chosen = localStorage.getItem('so_theme'); } catch (e) { chosen = null; }
    if (!chosen) root.setAttribute('data-theme', key === 'meridian' ? 'light' : 'dark');
    applyChartPreset();
    arrange();
    renderInsight();
    updateErrorTitle();
    if (watchVisible()) refreshQuotes();
    refreshMood();
  }
  function applyChartPreset() {
    if (typeof _iv === 'undefined') return;
    Object.assign(_iv.overlays, CHART_PRESET[state.layout]);
    if (_iv.data) { call('_ivControls'); call('_ivDraw'); }
  }

  // ── 오른쪽 서랍(터미널·예측) ── 평소에는 숨겨 두고, 손잡이를 누르면 고른 패널만 밀려 나온다.
  const DRAWER_LAYOUTS = ['terminal', 'horizon'];
  const drawerMode = () => DRAWER_LAYOUTS.includes(state.layout);
  const dockClose = iconButton('close', '패널 닫기', () => closeDrawer());
  const dock = h('aside', {id: 'so-dock', role: 'dialog', 'aria-modal': 'true'}, h('div', {class: 'so-dock-bar'}, dockClose));
  const scrim = h('div', {class: 'so-dock-scrim', onclick: () => closeDrawer()});
  const handles = h('div', {class: 'so-handles'}, [['watch', '관심 종목'], ['regime', '시장 국면']].map(([view, label]) =>
    h('button', {type: 'button', 'data-so-view': view, 'aria-controls': 'so-dock', 'aria-expanded': 'false',
      onclick: event => { if (dockView() === view) closeDrawer(); else openDrawer(view, event.currentTarget); }}, label)));
  const handleCount = h('b', {class: 'so-handle-count'});
  handles.firstChild.append(handleCount);
  let dockOpener = null;
  const dockView = () => dock.classList.contains('open') ? dock.getAttribute('data-view') : '';
  // 관심 종목 시세는 화면에 보일 때만 다시 묻는다.
  const watchVisible = () => !drawerMode() || dockView() === 'watch';
  function markDrawer() {
    handles.querySelectorAll('button').forEach(button =>
      button.setAttribute('aria-expanded', String(button.getAttribute('data-so-view') === dockView())));
    const open = !!dockView();
    if (open) root.setAttribute('data-so-drawer', dockView()); else root.removeAttribute('data-so-drawer');
    // 서랍 뒤의 화면은 눌리지도, 키보드 초점을 받지도 않는다.
    [document.getElementById('main'), document.getElementById('sidebar'), document.querySelector('.tabbar'), statusLine, context]
      .forEach(node => { if (node) node.toggleAttribute('inert', open); });
  }
  function openDrawer(view, opener) {
    if (!drawerMode()) return;
    if (opener || !dockView()) dockOpener = opener || document.activeElement;   // 닫으면 마지막으로 누른 곳으로
    dock.setAttribute('data-view', view);
    dock.setAttribute('aria-labelledby', `so-${view}-title`);
    dock.classList.add('open');
    dock.scrollTop = 0;
    document.body.style.overflow = 'hidden';
    markDrawer();
    dockClose.focus({preventScroll: true});
    if (view === 'watch') refreshQuotes();
  }
  function closeDrawer(options) {
    if (!dockView()) return;
    const focusWasInside = dock.contains(document.activeElement) || document.activeElement === document.body;
    dock.classList.remove('open');
    document.body.style.overflow = '';
    markDrawer();
    if (focusWasInside && !(options && options.restore === false) && dockOpener && dockOpener.isConnected) {
      dockOpener.focus({preventScroll: true});
    }
    dockOpener = null;
  }

  // ── 공포탐욕 게이지 ── 왼쪽 사이드바에 미국·한국을 위아래로 놓는다.
  // 좌표는 요청받은 참고 화면 그대로다: 중심 (300,303), 바깥 5칸 띠 191~260, 색 원호 183, 눈금 159.
  const MOOD_ZONES = [['xfear', '매우 공포'], ['fear', '공포'], ['neutral', '중립'], ['greed', '탐욕'], ['xgreed', '매우 탐욕']];
  const MOOD_COLORS = [['0', '#1c2fb8'], ['.25', '#5d6fe0'], ['.5', '#aaa7f8'], ['.75', '#df6795'], ['1', '#e3151f']];
  const moodList = h('div', {class: 'so-mood-list', 'aria-live': 'polite'});
  const mood = h('section', {class: 'so-mood', 'aria-label': '공포탐욕 지수'}, moodList);
  let moodAt = 0, moodBusy = false;
  function moodPoint(score, radius) {
    const angle = Math.PI * (1 - score / 100);
    return [300 + radius * Math.cos(angle), 303 - radius * Math.sin(angle)].map(v => Number(v.toFixed(2)));
  }
  function moodGauge(key, item, name) {
    const score = item ? Number(item.score) : null;
    const zone = item ? item.rating : '';
    const value = item ? score.toFixed(2) : '—';
    const badge = item ? item.label : '데이터 미수신';
    const node = svg('svg', {class: 'so-mood-gauge', viewBox: '38 40 524 270', role: 'img', 'aria-label': `${name} ${value} ${badge}`},
      svg('defs', {}, svg('linearGradient', {id: 'so-mood-color-' + key, gradientUnits: 'userSpaceOnUse', x1: 117, y1: 0, x2: 483, y2: 0},
        MOOD_COLORS.map(([offset, color]) => svg('stop', {offset, 'stop-color': color})))));
    const at = (point, radius) => moodPoint(point, radius).join(' ');
    MOOD_ZONES.forEach(([rating, label], index) => {
      const from = index * 20 + .2, to = index * 20 + 19.8, on = rating === zone ? ' on' : '';
      const [x, y] = moodPoint(index * 20 + 10, 226);
      const words = label.split(' ');
      node.append(svg('path', {class: `so-mood-zone so-mood-${rating}${on}`,
        d: `M${at(from, 260)}A260 260 0 0 1 ${at(to, 260)}L${at(to, 191)}A191 191 0 0 0 ${at(from, 191)}Z`}),
        svg('text', {class: 'so-mood-name' + on, x, y: y - (words.length - 1) * 14},
          words.map((word, line) => svg('tspan', {x, dy: line ? 28 : 0}, word))));
    });
    node.append(svg('path', {class: 'so-mood-arc', stroke: `url(#so-mood-color-${key})`, d: 'M117 303A183 183 0 0 1 483 303'}));
    for (let point = 5; point < 100; point += 5) {
      if (point === 50) continue;
      const [cx, cy] = moodPoint(point, 159);
      node.append(svg('circle', {class: 'so-mood-dot', cx, cy, r: 2.6}));
    }
    [[0, 143, 295], [50, 300, 146], [100, 452, 295]].forEach(([mark, x, y]) => node.append(svg('text', {class: 'so-mood-scale', x, y}, mark)));
    if (score != null) {
      const [cx, cy] = moodPoint(score, 183);
      node.append(svg('circle', {class: 'so-mood-knob', cx, cy, r: 21}), svg('circle', {class: `so-mood-knob-core so-mood-${zone}`, cx, cy, r: 12}));
    }
    const width = badge.length * 22 + 32;
    node.append(svg('text', {class: 'so-mood-score', x: 300, y: 231}, value),
      svg('rect', {class: `so-mood-badge so-mood-${zone}`, x: 300 - width / 2, y: 262, width, height: 36, rx: 18}),
      svg('text', {class: 'so-mood-badge-text', x: 300, y: 281}, badge));
    return node;
  }
  function moodCard(key, title, item) {
    const name = title + ' 공포탐욕';
    // 출처·기준일은 화면에 적지 않고 마우스를 올리면 보이게 둔다.
    const tip = item ? [item.source, item.as_of ? '기준 ' + item.as_of : '', item.stale ? '갱신 실패 · 이전 값' : '',
      ...Object.entries(item.components || {}).map(([label, score]) => `${label} ${score}`)].filter(Boolean).join(' · ') : '';
    return h('div', {class: 'so-mood-card', title: tip}, h('h3', {}, name), moodGauge(key, item, name));
  }
  async function refreshMood() {
    // 게이지가 보이지 않는 화면(터미널·인텔리전스의 넓은 화면)에서는 요청하지 않는다.
    if (moodBusy || !mood.getClientRects().length || (moodAt && Date.now() - moodAt < 1800000)) return;
    moodBusy = true;
    if (!moodAt) moodList.replaceChildren(h('p', {class: 'so-mood-missing'}, '불러오는 중…'));
    try {
      const response = await fetch('/api/market/fear-greed');
      const data = await response.json();
      if (!response.ok || data.error) throw new Error(data.error || response.status);
      moodList.replaceChildren(moodCard('us', '미국', data.us), moodCard('kr', '한국', data.kr));
      moodAt = data.us && data.kr ? Date.now() : 0;
    } catch (error) {
      if (!moodAt) moodList.replaceChildren(notice('공포탐욕 지수를 받지 못했습니다.', refreshMood));
    } finally { moodBusy = false; }
  }

  // ── 배치 ──
  function arrange() {
    const main = document.getElementById('main');
    const home = document.getElementById('state-empty');
    const sidebar = document.getElementById('sidebar');
    if (!main || !home) return;
    const layout = state.layout;
    pickerMenu.querySelectorAll('[data-so-layout]').forEach(button =>
      button.setAttribute('aria-checked', String(button.getAttribute('data-so-layout') === layout)));
    nav.remove(); statusLine.remove();
    if (drawerMode()) {
      if (watch.node.parentNode !== dock) dock.append(watch.node, regime.node);
      if (!dock.isConnected) document.body.append(scrim, dock);
      if (!handles.isConnected) main.before(handles);
    } else {
      closeDrawer({restore: false});
      scrim.remove(); dock.remove(); handles.remove();
      // 관심 종목은 맨 위, 시장 국면은 맨 아래. 현황 → 주간 예측 → 업종 → 뉴스 순서를 끊지 않는다.
      home.insertBefore(watch.node, home.firstChild);
      home.append(regime.node);
    }
    if (layout === 'meridian') { main.insertBefore(nav, main.firstChild); markNav(); }
    if (layout === 'terminal') document.body.append(statusLine);
    const metrics = document.querySelector('#state-result .metrics-grid');
    if (metrics) { if (layout === 'horizon') metrics.before(insight); else metrics.after(insight); }
    renderRegime();
    if (layout === 'classic') untidyHeadings(); else tidyHeadings(document.body);
    renderContext();
    queueContext();
  }

  function toast(text) {
    const box = h('div', {class: 'so-toast', role: 'status'}, text);
    document.body.append(box);
    setTimeout(() => box.remove(), 4000);
  }

  // ── 홈 주간 예측의 색 동그라미 이모지 → 모양이 다른 표식(색 없이도 구분). 이모지는 남겨 두고 기존 화면에서만 보인다.
  const MARKS = {'🟢': 'up', '🔴': 'down', '⚪': 'flat', '🔵': 'actual', '⛔': 'closed', '🔄': '', '⏳': ''};
  const MARK_RE = /(🟢|🔴|⚪|🔵|⛔|🔄|⏳)/gu;
  function swapMarks(host) {
    const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
    const targets = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (!node.parentElement.closest('.so-emoji') && node.nodeValue.search(MARK_RE) >= 0) targets.push(node);
    }
    targets.forEach(node => {
      const frag = document.createDocumentFragment();
      node.nodeValue.split(MARK_RE).forEach(part => {
        if (!(part in MARKS)) { frag.append(part); return; }
        frag.append(h('span', {class: 'so-emoji', 'aria-hidden': 'true'}, part));
        if (MARKS[part]) frag.append(h('i', {class: 'so-dot so-dot-' + MARKS[part], 'aria-hidden': 'true'}));
      });
      node.replaceWith(frag);
    });
  }
  function watchMarks() {
    const host = document.getElementById('weekly-forecast');
    if (!host) return;
    swapMarks(host);
    new MutationObserver(() => swapMarks(host)).observe(host, {childList: true, subtree: true, characterData: true});
  }

  // ── 새 테마의 제목 앞 장식 이모지 — 지우지 않고 감춰 두어 기존 화면으로 돌아가면 그대로 보인다.
  // 제목만 다룬다. 경고(⚠)와 국기(KR·US 구분), 본문·배지의 상태 기호는 건드리지 않는다.
  const HEADINGS = 'h2,h3,.card-title,.drawer-title,.diag-dim-label,.buy-label,.sig-cell-label,.kr-lt-status-badge,.charm-detail-name,.section-nav button,#immune-killswitch>div:first-child,#immune-crisis>div:first-child';
  const LEAD = /^\s*(?:(?!⚠)\p{Extended_Pictographic}[\uFE0F\u200D]*)+\s*/u;
  function tidyHeading(heading) {
    let node = heading.firstChild;
    while (node && node.nodeType === 3 && !node.nodeValue.trim()) node = node.nextSibling;
    if (!node || node.nodeType !== 3) return;
    const lead = node.nodeValue.match(LEAD);
    if (!lead || lead[0].length === node.nodeValue.length) return;
    node.nodeValue = node.nodeValue.slice(lead[0].length);
    node.before(h('span', {class: 'so-emoji', 'aria-hidden': 'true', 'data-so-tidy': true}, lead[0]));
  }
  function tidyHeadings(node) {
    const element = node.nodeType === 1 ? node : node.parentElement;
    if (!element || state.layout === 'classic') return;
    const own = element.closest(HEADINGS);
    if (own) tidyHeading(own);
    element.querySelectorAll(HEADINGS).forEach(tidyHeading);
  }
  function untidyHeadings() {
    document.querySelectorAll('[data-so-tidy]').forEach(span => {
      const next = span.nextSibling;
      if (next && next.nodeType === 3) { next.nodeValue = span.textContent + next.nodeValue; span.remove(); }
      else span.replaceWith(span.textContent);
    });
  }
  function watchHeadings() {
    new MutationObserver(records => records.forEach(record => record.addedNodes.forEach(node => tidyHeadings(node))))
      .observe(document.body, {childList: true, subtree: true});
  }

  // ── 로딩·오류 상태: 새 테마는 결과 모양의 뼈대와 선 아이콘을 쓴다.
  let errorTitle = null;
  function updateErrorTitle() {
    if (!errorTitle) return;
    const message = (document.getElementById('error-msg') || {}).textContent || '';
    errorTitle.textContent = state.layout !== 'classic' && message.includes('찾을 수 없') ? '검색 결과 없음' : '분석 오류';
  }
  function dressStates() {
    const loading = document.getElementById('state-loading');
    if (loading) loading.append(h('div', {class: 'so-load-skeleton so-skeleton', 'aria-hidden': 'true'}, h('i'), h('i'), h('i'), h('i'), h('i')));
    const mark = document.querySelector('#state-error .icon');
    if (mark) mark.replaceChildren(h('span', {class: 'so-emoji'}, mark.textContent), h('span', {class: 'so-error-icon'}, icon('watch')));
    errorTitle = document.querySelector('#state-error h2');
    const message = document.getElementById('error-msg');
    if (message) new MutationObserver(updateErrorTitle).observe(message, {childList: true, characterData: true, subtree: true});
  }

  // ── 시작 ──
  function init() {
    watchMarks();
    watchHeadings();
    dressStates();
    const themeToggle = document.getElementById('theme-toggle');
    if (themeToggle) themeToggle.before(picker);
    const ticker = document.getElementById('market-ticker');
    if (ticker) ticker.after(context);
    document.addEventListener('scroll', queueContext, {capture: true, passive: true});
    window.addEventListener('resize', queueContext);
    const resultState = document.getElementById('state-result');
    if (resultState) new MutationObserver(queueContext).observe(resultState, {attributes: true, attributeFilter: ['style']});
    // 토스 요약이 없는 카드는 새 테마에서 빈칸으로 두지 않는다.
    const toss = document.getElementById('r-toss-summary');
    if (toss) {
      new MutationObserver(() => {
        const text = toss.textContent.trim();
        document.getElementById('r-toss-card').classList.toggle('so-empty-card', !text || text === '-' || text.startsWith('요약 없음'));
      }).observe(toss, {childList: true, subtree: true, characterData: true});
    }
    const alertButton = document.getElementById('result-alert-btn');
    if (alertButton) alertButton.before(watchToggle);

    document.addEventListener('so:result', event => { state.result = event.detail; renderWatchToggle(); renderInsight(); });
    document.addEventListener('so:page', event => { activePage = event.detail; markNav(); queueContext(); });
    window.addEventListener('storage', event => { if (event.key === WATCH_KEY) { renderWatch(); renderWatchToggle(); refreshQuotes(); } });
    document.addEventListener('keydown', event => { if (event.key === 'Escape') closeDrawer(); });
    phone.addEventListener('change', renderInsight);

    applyChartPreset();
    const sidebar = document.getElementById('sidebar');
    if (sidebar) sidebar.append(mood);
    arrange();
    renderWatch();
    if (watchVisible()) refreshQuotes();
    refreshTiming();
    refreshMood();
    setInterval(() => { if (document.visibilityState === 'visible' && watchVisible()) refreshQuotes(); }, 60000);
    setInterval(() => { if (document.visibilityState === 'visible') { refreshTiming(); refreshMood(); } }, 600000);
    if (typeof currentData !== 'undefined' && currentData) { state.result = currentData; renderWatchToggle(); renderInsight(); }
    root.setAttribute('data-so-ready', '1');
  }

  window.SOUI = {setLayout, layouts: LAYOUTS};
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
}());
