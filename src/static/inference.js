let runId = null;
let runSessionId = 0;
let terminalStateReached = false;
let terminalSqlText = "";

let es = null;
let pollTimer = null;
let playbackTimer = null;
let rateLimitTimer = null;
let queueCountdownTimer = null;
let fallbackPolling = false;
let pollDelayMs = 250;

let historySnapshots = [];
let historyByStep = new Map();
let pendingSnapshots = [];
let donePayload = null;
let exportableRunId = null;
let gifDownloadUrl = '';
let lastSnapshotCount = 0;
let lastStatusMsg = "";
let lastCompletedSnapshots = [];
let lastCompletedTerminalSql = "";
let lastCompletedSignature = "";
let pendingRunSignature = "";
let lastChartData = null;
let tlHeatActiveStep = null;
let heatRepaintQueued = false;

let queueEtaBaseline = null;
let queueEtaSeconds = null;
let queueEtaSyncedAtMs = 0;
let queuePositionCurrent = null;
let queueDemandCurrent = '';
let queueZeroSinceMs = 0;

const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

const stepBox = document.getElementById('stepBox');
const effPill = document.getElementById('effPill');
const effText = document.getElementById('effText');
const effInfoDyn = document.getElementById('effInfoDyn');
const statusBox = document.getElementById('status');
const runBtn = document.getElementById('runBtn');
const runBtnLabel = document.getElementById('runBtnLabel');
const runBtnSub = document.getElementById('runBtnSub');
const runBtnProgress = document.getElementById('runBtnProgress');
const runForm = document.getElementById('runForm');
const timeline = document.getElementById('timeline');
const timelineSvg = document.getElementById('timelineSvg');
const timelinePlayhead = document.getElementById('timelinePlayhead');
const timelineDot = document.getElementById('timelineDot');
const timelineReadout = document.getElementById('timelineReadout');
const lgStop = document.getElementById('lgStop');
const timelinePlot = document.getElementById('timelinePlot');
const timelineHeat = document.getElementById('timelineHeat');
const tlTabCurves = document.getElementById('tlTabCurves');
const tlTabHeat = document.getElementById('tlTabHeat');
const tlTabDrafts = document.getElementById('tlTabDrafts');
const timelineDrafts = document.getElementById('timelineDrafts');
const snapSlider = document.getElementById('snapSlider');
const queueChip = document.getElementById('queueChip');
const exportGifBtn = document.getElementById('exportGifBtn');
const gifDownloadLink = document.getElementById('gifDownloadLink');
const liveTokenPre = document.getElementById('liveTokenPre');
const confWarnBanner = document.getElementById('confWarnBanner');
const promptInput = document.getElementById('prompt');
const contextInput = document.getElementById('context');
const sqlLenInput = document.getElementById('sql_len');
const maxLenInput = document.getElementById('max_len');
const earlyStopInput = document.getElementById('early_stop');
const csvInput = document.getElementById('csvInput');
const csvUploadStatus = document.getElementById('csvUploadStatus');

const viewTabs = Array.from(document.querySelectorAll('.view-tab'));
const inferencePanel = document.getElementById('view-inference');
const infoPanel = document.getElementById('view-info');
const introModal = document.getElementById('introModal');
const introDismiss = document.getElementById('introDismiss');
const introStart = document.getElementById('introStart');

const UI_MODES = {
  IDLE: 'idle',
  QUEUED: 'queued',
  RUNNING: 'running',
  FINALIZING: 'finalizing',
  RATE_LIMITED: 'rate_limited',
  ERROR: 'error',
};

const CHARS_PER_TOKEN_EST = 3.0;
const STRUCTURE_TOKEN_RESERVE = 32;
const PROMPT_BUDGET_RATIO = 0.35;

function setStatus(msg) {
  statusBox.textContent = msg || '';
}

function setQueueChip(text, state = '') {
  if (!queueChip) return;
  queueChip.textContent = text || '';
  queueChip.dataset.state = state;
}

function setRunButtonText(primary, secondary = '') {
  runBtnLabel.textContent = primary || '';
  if (runBtnSub) runBtnSub.textContent = secondary || '';
}

function cloneSnapshots(snaps) {
  return (snaps || []).map((snap) => ({ ...snap }));
}

function buildRunSignature(form) {
  const fields = [
    'prompt',
    'context',
    'steps',
    'max_len',
    'sql_len',
    'top_k',
    'top_p',
    'early_stop',
    'engine',
  ];
  const data = {};
  fields.forEach((k) => {
    data[k] = String(form.get(k) || '');
  });
  return JSON.stringify(data);
}

function replayCachedRunIfAvailable(signature) {
  if (!signature || !lastCompletedSignature || signature !== lastCompletedSignature) return false;
  if (!lastCompletedSnapshots.length) return false;
  resetRunState();
  historySnapshots = cloneSnapshots(lastCompletedSnapshots);
  historyByStep = new Map(
    historySnapshots.map((snap, idx) => {
      const step = Number(snap.step);
      return [Number.isFinite(step) ? step : idx, snap];
    }),
  );
  terminalSqlText = lastCompletedTerminalSql || '';
  donePayload = { state: 'done', status: 'replayed previous run' };
  // Attach the completed run's chart data so the replay animates with the
  // final grid geometry (labels, exact step count) instead of rediscovering it.
  if (lastChartData && Array.isArray(lastChartData.stats)) {
    donePayload.step_stats = lastChartData.stats;
    donePayload.steps_used = lastChartData.used;
    donePayload.max_steps_cap = lastChartData.cap;
    donePayload.confidence_threshold = lastChartData.threshold;
    if (lastChartData.windowTokens) donePayload.window_tokens = lastChartData.windowTokens;
  }
  setStatus('Replaying previous generation...');
  replayAllOnceAndFinalize();
  return true;
}

function formatCountdown(seconds) {
  const safe = Math.max(0, Math.ceil(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  if (mins <= 0) return `${secs}s`;
  if (mins < 60) return `${mins}m ${String(secs).padStart(2, '0')}s`;
  const hours = Math.floor(mins / 60);
  const remMins = mins % 60;
  return `${hours}h ${String(remMins).padStart(2, '0')}m`;
}

function formatElapsed(ms) {
  return formatCountdown(Math.max(0, Math.floor(ms / 1000)));
}

function parseRetryAfter(resp, bodyJson = null, fallbackSeconds = 5) {
  const bodyRetry = bodyJson && Number(bodyJson.retry_after);
  if (Number.isFinite(bodyRetry) && bodyRetry > 0) return Math.ceil(bodyRetry);
  const headerRetry = parseInt(resp.headers.get('Retry-After') || '', 10);
  if (Number.isFinite(headerRetry) && headerRetry > 0) return headerRetry;
  return fallbackSeconds;
}

function getQueueRemainingSeconds() {
  if (!Number.isFinite(queueEtaSeconds) || queueEtaSeconds <= 0 || !queueEtaSyncedAtMs) {
    return null;
  }
  const elapsed = (Date.now() - queueEtaSyncedAtMs) / 1000;
  return Math.max(0, Math.ceil(queueEtaSeconds - elapsed));
}

function stopQueueCountdown() {
  if (queueCountdownTimer) {
    clearInterval(queueCountdownTimer);
    queueCountdownTimer = null;
  }
}

function renderQueuedCountdown() {
  const posText = Number.isFinite(queuePositionCurrent) && queuePositionCurrent > 0 ? `#${queuePositionCurrent}` : '#?';
  const remaining = getQueueRemainingSeconds();

  if (!Number.isFinite(remaining)) {
    queueZeroSinceMs = 0;
    setRunButtonText(`Queued ${posText}`, 'Estimating wait');
    setQueueChip(`Queued ${posText}`, 'queued');
    setStatus(`Queued ${posText} • ~estimating`);
    setProgressIndeterminate();
    return;
  }

  if (remaining <= 0) {
    if (!queueZeroSinceMs) queueZeroSinceMs = Date.now();
    const elapsed = formatElapsed(Date.now() - queueZeroSinceMs);
    setRunButtonText('Next up', `Queued ${posText} • handoff ${elapsed}`);
    setQueueChip(`Next up ${posText}`, 'queued');
    setStatus(`Queued ${posText} • handing off to worker • ${elapsed}`);
    setProgressIndeterminate();
    return;
  }

  queueZeroSinceMs = 0;
  const countdownText = formatCountdown(remaining);
  const demand = queueDemandCurrent && queueDemandCurrent !== 'low' ? ` • ${queueDemandCurrent}` : '';
  setRunButtonText(`Queued ${posText}`, `First frame in ~${countdownText}${demand}`);
  setQueueChip(`Queued ${posText} • ${countdownText}${demand}`, 'queued');
  setStatus(`Queued ${posText} • ${countdownText}${demand}`);

  if (!Number.isFinite(queueEtaBaseline) || queueEtaBaseline <= 0 || remaining > queueEtaBaseline) {
    queueEtaBaseline = remaining;
  }
  const pct = (remaining / Math.max(queueEtaBaseline, 1)) * 100;
  setProgressValue(Math.max(0, Math.min(100, pct)));
}

function syncQueuedEstimate(queuePosition, etaSeconds, demand = '') {
  queuePositionCurrent = Number.isFinite(queuePosition) && queuePosition > 0 ? queuePosition : null;
  queueDemandCurrent = demand || '';

  if (Number.isFinite(etaSeconds) && etaSeconds > 0) {
    if (!Number.isFinite(queueEtaSeconds) || Math.abs(queueEtaSeconds - etaSeconds) > 2) {
      queueEtaBaseline = etaSeconds;
    }
    queueEtaSeconds = etaSeconds;
    queueEtaSyncedAtMs = Date.now();
    if (!Number.isFinite(queueEtaBaseline) || queueEtaBaseline <= 0 || etaSeconds > queueEtaBaseline) {
      queueEtaBaseline = etaSeconds;
    }
  } else {
    queueEtaSeconds = null;
    queueEtaSyncedAtMs = 0;
  }

  renderQueuedCountdown();

  if (!queueCountdownTimer) {
    queueCountdownTimer = setInterval(() => {
      renderQueuedCountdown();
    }, 250);
  }
}

function setProgressHidden() {
  runBtn.dataset.progress = 'hidden';
  runBtn.style.setProperty('--pct', '0%');
  runBtnProgress.style.width = '0%';
}

function setProgressIndeterminate() {
  runBtn.dataset.progress = 'indeterminate';
  runBtnProgress.style.width = '36%';
}

function setProgressValue(pct) {
  runBtn.dataset.progress = 'visible';
  const clamped = Math.max(0, Math.min(100, pct || 0));
  runBtn.style.setProperty('--pct', `${clamped}%`);
  runBtnProgress.style.width = `${Math.round(clamped)}%`;
}

function setUiState(mode, data = {}) {
  runBtn.dataset.mode = mode;

  if (mode === UI_MODES.IDLE) {
    stopQueueCountdown();
    runBtn.disabled = false;
    queueZeroSinceMs = 0;
    setRunButtonText('Run Generation', '');
    setProgressHidden();
    setQueueChip('', '');
    return;
  }

  if (mode === UI_MODES.QUEUED) {
    runBtn.disabled = true;
    syncQueuedEstimate(data.queuePosition, data.etaSeconds, data.demand || '');
    return;
  }

  if (mode === UI_MODES.RUNNING) {
    stopQueueCountdown();
    runBtn.disabled = true;
    const stepLabel = data.stepLabel || 'Running';
    const isStep = Number.isFinite(data.progressPct);
    const primary = data.primaryLabel || (isStep ? stepLabel : stepLabel);
    const secondary = data.secondaryLabel || (isStep ? 'Rendering diffusion steps' : 'Preparing first preview');
    setRunButtonText(primary, secondary);
    setQueueChip('Running', 'running');

    if (isStep) {
      setProgressValue(Math.max(5, data.progressPct));
    } else {
      setProgressIndeterminate();
    }
    return;
  }

  if (mode === UI_MODES.FINALIZING) {
    stopQueueCountdown();
    runBtn.disabled = true;
    setRunButtonText('Finalizing', 'Preparing final output');
    setQueueChip('Finalizing', 'running');
    setProgressIndeterminate();
    return;
  }

  if (mode === UI_MODES.RATE_LIMITED) {
    stopQueueCountdown();
    runBtn.disabled = true;
    setRunButtonText('Rate limited', `Retry in ${data.remaining || 0}s`);
    setQueueChip('Rate limited', 'rate_limited');
    setProgressValue(data.progressPct || 100);
    return;
  }

  if (mode === UI_MODES.ERROR) {
    stopQueueCountdown();
    runBtn.disabled = true;
    setRunButtonText('Run Failed', 'Check status below');
    setQueueChip('Error', 'rate_limited');
    setProgressHidden();
  }
}

function stopTransports() {
  fallbackPolling = false;
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  if (es) {
    es.close();
    es = null;
  }
}

function clearLowConfidenceBanner() {
  if (!confWarnBanner) return;
  confWarnBanner.hidden = true;
  confWarnBanner.textContent = '';
}

function updateLowConfidenceBanner(payload) {
  if (!confWarnBanner) return;
  const stats = (payload && Array.isArray(payload.step_stats) && payload.step_stats.length)
    ? payload.step_stats
    : (lastChartData && Array.isArray(lastChartData.stats) ? lastChartData.stats : []);
  let gate = null;
  let mean = null;
  if (stats.length) {
    const last = stats[stats.length - 1];
    if (Number.isFinite(Number(last.min_p))) gate = Number(last.min_p);
    if (Number.isFinite(Number(last.mean_p))) mean = Number(last.mean_p);
  } else if (historySnapshots.length) {
    const lastSnap = historySnapshots[historySnapshots.length - 1];
    if (Number.isFinite(Number(lastSnap.min_p))) gate = Number(lastSnap.min_p);
    if (Number.isFinite(Number(lastSnap.mean_p))) mean = Number(lastSnap.mean_p);
  }
  const used = Number(payload && payload.steps_used);
  const cap = Number(payload && payload.max_steps_cap);
  const hitCap = Number.isFinite(used) && Number.isFinite(cap) && cap > 0 && used >= cap;
  if (gate !== null && (gate < 0.70 || (hitCap && gate < 0.85))) {
    const gPct = Math.round(gate * 100);
    const mPart = mean !== null ? `, mean ${Math.round(mean * 100)}%` : '';
    const capPart = hitCap ? ' and hit the step cap without early-stop' : '';
    confWarnBanner.textContent =
      `Low confidence (gate ${gPct}%${mPart})${capPart} — this compact SQL diffusion model is uncertain on this query, so verify the SQL before use.`;
    confWarnBanner.hidden = false;
  } else {
    clearLowConfidenceBanner();
  }
}

function resetRunState() {
  clearLowConfidenceBanner();
  stopTransports();
  if (playbackTimer) {
    clearInterval(playbackTimer);
    playbackTimer = null;
  }
  if (rateLimitTimer) {
    clearInterval(rateLimitTimer);
    rateLimitTimer = null;
  }
  stopQueueCountdown();

  runId = null;
  exportableRunId = null;
  clearGifDownloadLink();
  if (exportGifBtn) exportGifBtn.disabled = true;
  runSessionId += 1;
  terminalStateReached = false;
  terminalSqlText = '';

  pollDelayMs = 250;
  lastSnapshotCount = 0;
  lastStatusMsg = '';
  donePayload = null;

  historySnapshots = [];
  historyByStep = new Map();
  pendingSnapshots = [];
  tokenSlots = [];
  while (liveTokenPre.firstChild) liveTokenPre.removeChild(liveTokenPre.firstChild);

  queueEtaBaseline = null;
  queueEtaSeconds = null;
  queueEtaSyncedAtMs = 0;
  queuePositionCurrent = null;
  queueDemandCurrent = '';
  queueZeroSinceMs = 0;

  // Keep the timeline + GIF controls in the layout at all times; just disable
  // them until a run completes, so nothing appears/disappears mid-generation.
  setTimelineIdle();
  setEfficiencyIdle();
  setUiState(UI_MODES.IDLE);
}

// Token slot state — each entry is {element, text, isMask}
let tokenSlots = [];

function tokenizeSql(sql) {
  const parts = (sql || '').split(/(\s+|_{2,}|[(),*=<>!;])/);
  return parts.filter((t) => t.length > 0);
}

function isMaskToken(tok) {
  return /^_{2,}$/.test(tok);
}

const SQL_KEYWORDS = new Set(['SELECT', 'FROM', 'WHERE', 'GROUP', 'BY', 'ORDER', 'HAVING',
  'LIMIT', 'OFFSET', 'JOIN', 'INNER', 'LEFT', 'RIGHT', 'OUTER', 'FULL', 'ON', 'AND', 'OR',
  'NOT', 'IN', 'AS', 'INSERT', 'INTO', 'VALUES', 'UPDATE', 'SET', 'DELETE', 'CREATE', 'TABLE',
  'DISTINCT', 'UNION', 'ALL', 'ASC', 'DESC', 'BETWEEN', 'LIKE', 'IS', 'NULL', 'EXISTS',
  'CASE', 'WHEN', 'THEN', 'ELSE', 'END']);
const SQL_FUNCS = new Set(['COUNT', 'SUM', 'AVG', 'MIN', 'MAX', 'ROUND', 'ABS', 'COALESCE',
  'UPPER', 'LOWER', 'LENGTH', 'NOW', 'DATE', 'CAST']);

// Pretty-print the query across lines so it reads like an editor instead of one
// long shrinking line. Only rewrites existing whitespace (keeps token count
// stable so the per-token reveal animation isn't disturbed).
function formatSqlForDisplay(sql) {
  if (!sql) return sql;
  const base = String(sql).replace(/\s+/g, ' ').trim();
  // Split out single-quoted string literals (incl. '' escapes and an unterminated
  // quote mid-animation) so we never insert line breaks inside a value.
  const parts = base.split(/('(?:[^']|'')*'?)/);
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 1) continue; // odd indices are quoted literals — leave intact
    parts[i] = parts[i]
      .replace(/\s+\b(FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|UNION(?: ALL)?|INNER JOIN|LEFT JOIN|RIGHT JOIN|FULL JOIN|OUTER JOIN|JOIN|VALUES|SET)\b/gi, '\n$1')
      .replace(/\s+\b(AND|OR)\b/gi, '\n  $1');
  }
  return parts.join('');
}

function classifyToken(tok) {
  const t = (tok || '').trim();
  if (!t) return '';
  const up = t.toUpperCase();
  if (SQL_KEYWORDS.has(up)) return ' keyword';
  if (SQL_FUNCS.has(up)) return ' fn';
  if (/^'.*'$/.test(t) || /^".*"$/.test(t)) return ' str';
  if (/^[(),*=<>!;.+/-]+$/.test(t)) return ' punct';
  return '';
}

function getOrCreateSlot(index) {
  if (tokenSlots[index]) return tokenSlots[index];
  const span = document.createElement('span');
  span.className = 'tok';
  liveTokenPre.appendChild(span);
  tokenSlots[index] = { element: span, text: null, isMask: null };
  return tokenSlots[index];
}

function updateTokenDisplay(sql) {
  const tokens = tokenizeSql(formatSqlForDisplay(sql));

  // If the pre has stale non-span content (e.g. text node from renderImmediate), nuke it
  if (tokenSlots.length === 0 && liveTokenPre.firstChild) {
    liveTokenPre.textContent = '';
  }

  // Remove excess slots from the end
  while (tokenSlots.length > tokens.length) {
    const removed = tokenSlots.pop();
    liveTokenPre.removeChild(removed.element);
  }

  tokens.forEach((tok, i) => {
    const slot = getOrCreateSlot(i);
    const mask = isMaskToken(tok);

    if (slot.text === tok) return;
    slot.text = tok;

    const typeClass = mask ? '' : classifyToken(tok);
    if (mask) {
      if (!slot.isMask) {
        slot.element.style.minWidth = `max(${tok.length}ch, 2ch)`;
      }
      slot.element.className = 'tok masked';
      slot.element.textContent = tok;
    } else if (slot.isMask) {
      // Mask → resolved: fade in
      slot.element.className = 'tok resolving' + typeClass;
      slot.element.textContent = tok;
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          slot.element.className = 'tok resolved' + typeClass;
          setTimeout(() => { slot.element.style.minWidth = ''; }, 200);
        });
      });
    } else {
      slot.element.className = 'tok resolved' + typeClass;
      slot.element.textContent = tok;
    }

    slot.isMask = mask;
  });

  fitLiveFont();
}

function fitLiveFont() {
  const box = liveTokenPre.closest('.live-box') || liveTokenPre.parentElement;
  const cs = getComputedStyle(box);
  const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
  const padY = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
  const availW = Math.max(200, box.clientWidth - padX);
  const availH = Math.max(160, box.clientHeight - padY);
  const text = liveTokenPre.textContent || '';
  const lines = text.split('\n');
  const longest = lines.reduce((m, line) => Math.max(m, line.length), 0) || 12;
  const nLines = Math.max(lines.length, 1);
  const isMobile = window.innerWidth <= 980;
  const minFont = isMobile ? 15 : 18;
  const maxFont = isMobile ? 26 : 34;
  // Fit to both width (~0.62em per mono glyph) and height (line-height 1.7),
  // then clamp to a comfortable, stable range so the font doesn't jump per frame.
  const byWidth = availW / (longest * 0.62);
  const byHeight = availH / (nLines * 1.7);
  const size = Math.floor(Math.min(byWidth, byHeight));
  liveTokenPre.style.fontSize = `${Math.max(minFont, Math.min(maxFont, size))}px`;
}

window.addEventListener('resize', fitLiveFont);

function renderImmediate(text) {
  // Clear all token slots and reset to plain text (used for status messages)
  while (tokenSlots.length) {
    const removed = tokenSlots.pop();
    liveTokenPre.removeChild(removed.element);
  }
  liveTokenPre.textContent = text || '(empty)';
  fitLiveFont();
}

function extractSQL(s) {
  const safe = String(s || '');
  const start = safe.lastIndexOf('<SQL>');
  if (start === -1) {
    return '';
  }
  const bodyStart = start + 5;
  const end = safe.indexOf('</SQL>', bodyStart);
  if (end === -1) {
    return safe.substring(bodyStart).trim();
  }
  return safe.substring(bodyStart, end).trim();
}

function normalizeSQLDisplay(sql) {
  if (!sql) return '(empty)';
  const raw = String(sql).replace(/\r/g, '');
  return raw.trim() || '(empty)';
}

function sanitizeFinalSql(sql) {
  if (!sql) return '';
  let out = String(sql);
  // Normalize zero-width / NBSP style spacing artifacts first.
  out = out.replace(/[\u200B-\u200D\uFEFF]/g, '').replace(/\u00A0/g, ' ');
  // Collapse letter-spaced special tags like "< p a d >", "< / s >", "< m a s k >", "[ p a d ]".
  out = out
    .replace(/<\s*\/?\s*p\s*a\s*d\s*>/gi, ' ')
    .replace(/\[\s*p\s*a\s*d\s*\]/gi, ' ')
    .replace(/<\s*\/?\s*s\s*>/gi, ' ')
    .replace(/<\s*m\s*a\s*s\s*k\s*>/gi, ' ');
  return out
    // Remove common special/pad tokens that must never appear in terminal output.
    .replace(/<\s*\/?\s*pad\s*>/gi, ' ')
    .replace(/\[\s*pad\s*\]/gi, ' ')
    .replace(/<\s*\/?\s*s\s*>/gi, ' ')
    .replace(/<\s*mask\s*>/gi, ' ')
    // Remove contiguous underscore masks like "____"
    .replace(/\s*_{2,}\s*/g, ' ')
    // Remove tokenized/space-separated underscore runs like "_ _ _ _"
    .replace(/(?:^|\s)(?:_+\s+){1,}_+(?=\s|$)/g, ' ')
    // Remove any remaining standalone underscore-only tokens
    .replace(/(?:^|\s)_+(?=\s|$)/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function snapshotText(snap) {
  return normalizeSQLDisplay(snap.sql_only || extractSQL(snap.text || ''));
}

const GIF_SIZE = 560;
const GIF_SANS = '-apple-system, system-ui, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif';
const GIF_MONO = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Monaco, Consolas, monospace';

// Build a smooth 256-colour palette: a neutral gray ramp plus white→ink ramps
// for every UI colour, so anti-aliased text edges map to near colours instead
// of banding against a 16-colour table.
function buildGifPalette() {
  const inks = [
    [15, 23, 42],    // text
    [90, 102, 119],  // muted
    [31, 111, 235],  // accent blue
    [26, 127, 75],   // green (strings)
    [124, 58, 237],  // purple (functions)
    [180, 35, 63],   // danger
    [167, 111, 29],  // warn
    [196, 208, 226], // mask fill
    [219, 226, 238], // border
    [120, 135, 158], // slate
  ];
  const pal = [[255, 255, 255], [238, 241, 248], [241, 245, 252]]; // bg + surfaces
  for (let i = 1; i <= 20; i += 1) {            // neutral gray ramp
    const v = Math.round(255 - (i / 20) * 255);
    pal.push([v, v, v]);
  }
  const steps = 18;
  for (const ink of inks) {                      // white → ink ramps (AA)
    for (let i = 1; i <= steps; i += 1) {
      const t = i / steps;
      pal.push([
        Math.round(255 + (ink[0] - 255) * t),
        Math.round(255 + (ink[1] - 255) * t),
        Math.round(255 + (ink[2] - 255) * t),
      ]);
    }
  }
  const used = pal.length;
  while (pal.length < 256) pal.push([0, 0, 0]);
  pal.used = used;
  return pal;
}

const GIF_PALETTE = buildGifPalette();
const GIF_PALETTE_LEN = GIF_PALETTE.used;
const _gifColorCache = new Map();

function gifNearestPaletteIndex(r, g, b) {
  const key = (r << 16) | (g << 8) | b;
  const cached = _gifColorCache.get(key);
  if (cached !== undefined) return cached;
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < GIF_PALETTE_LEN; i += 1) {
    const p = GIF_PALETTE[i];
    const dr = r - p[0];
    const dg = g - p[1];
    const db = b - p[2];
    const dist = dr * dr + dg * dg + db * db;
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
      if (dist === 0) break;
    }
  }
  _gifColorCache.set(key, best);
  return best;
}

function gifBytesFromCanvas(ctx, width, height) {
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const indexed = new Uint8Array(width * height);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 1) {
    indexed[j] = gifNearestPaletteIndex(rgba[i], rgba[i + 1], rgba[i + 2]);
  }
  return indexed;
}

function pushWordWrapped(ctx, text, x, y, maxWidth, lineHeight, maxLines = 3) {
  const words = String(text || '').split(/\s+/).filter(Boolean);
  const lines = [];
  let line = '';
  for (const word of words) {
    const next = line ? `${line} ${word}` : word;
    if (ctx.measureText(next).width <= maxWidth || !line) {
      line = next;
    } else {
      lines.push(line);
      line = word;
      if (lines.length >= maxLines) break;
    }
  }
  if (line && lines.length < maxLines) lines.push(line);
  lines.forEach((row, idx) => ctx.fillText(row, x, y + idx * lineHeight));
  return y + lines.length * lineHeight;
}

function gifFormatSqlLines(sql, ctx, maxWidth, maxLines) {
  const formatted = formatSqlForDisplay(String(sql || '').trim() || '____');
  const rawLines = formatted.split('\n');
  const lines = [];
  for (const raw of rawLines) {
    let line = '';
    for (const part of raw.split(/(\s+)/)) {
      const next = line + part;
      if (ctx.measureText(next).width <= maxWidth || !line) {
        line = next;
      } else {
        lines.push(line.trimEnd());
        line = part.trimStart();
        if (lines.length >= maxLines) return lines;
      }
    }
    lines.push(line.trimEnd());
    if (lines.length >= maxLines) return lines;
  }
  return lines;
}

function renderGifFrame(ctx, snap, prompt, size = GIF_SIZE) {
  const W = size, H = size;
  const M = Math.round(size * 0.046);            // outer margin
  const cardX = M, cardY = M, cardW = W - 2 * M, cardH = H - 2 * M;
  const padX = cardX + 34;
  const contentW = cardW - 68;
  const term = isTerminalSnapshot(snap);
  const sql = term ? sanitizeFinalSql(snapshotText(snap)) : snapshotText(snap);
  const step = Number(snap.step) || 0;
  const total = Math.max(1, Number(snap.total_steps) || step || 1);
  // The terminal frame is complete even when early stop finished before the cap.
  const done = term || step >= total;
  const frac = done ? 1 : Math.max(0, Math.min(1, step / total));

  ctx.textBaseline = 'alphabetic';
  // backdrop + card
  ctx.fillStyle = '#eef1f8';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(cardX, cardY, cardW, cardH);
  ctx.strokeStyle = '#dbe2ee';
  ctx.lineWidth = 2;
  ctx.strokeRect(cardX + 1, cardY + 1, cardW - 2, cardH - 2);

  // header: accent mark + title
  let y = cardY + 56;
  ctx.fillStyle = '#1f6feb';
  ctx.fillRect(padX, y - 19, 16, 16);
  ctx.fillStyle = '#0f172a';
  ctx.font = `800 30px ${GIF_SANS}`;
  ctx.fillText('Text → SQL Diffusion', padX + 28, y);

  // prompt (max 2 lines)
  ctx.fillStyle = '#5a6677';
  ctx.font = `500 20px ${GIF_SANS}`;
  y = pushWordWrapped(ctx, prompt || 'SQL generation', padX, y + 34, contentW, 28, 2);

  // divider
  y += 12;
  ctx.strokeStyle = '#e8edf6';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, y);
  ctx.lineTo(padX + contentW, y);
  ctx.stroke();

  // progress bar + step label
  y += 30;
  const barH = 12;
  ctx.fillStyle = '#eff3fa';
  ctx.fillRect(padX, y, contentW, barH);
  ctx.fillStyle = done ? '#1a7f4b' : '#1f6feb';
  ctx.fillRect(padX, y, Math.max(barH, contentW * frac), barH);
  ctx.fillStyle = done ? '#1a7f4b' : '#5a6677';
  ctx.font = `700 17px ${GIF_SANS}`;
  const label = done
    ? (step > 0 ? `✓ done in ${step} step${step === 1 ? '' : 's'}` : '✓ done')
    : `denoising · step ${step} / ${total}`;
  ctx.fillText(label, padX, y + barH + 27);

  // SQL body — syntax-highlighted, with boxy mask tiles
  y += barH + 56;
  ctx.font = `700 25px ${GIF_MONO}`;
  const lineH = 36;
  const maxLines = Math.max(4, Math.floor((cardY + cardH - 40 - y) / lineH));
  const lines = gifFormatSqlLines(sql, ctx, contentW, maxLines);
  for (const line of lines) {
    let x = padX;
    for (const tok of tokenizeSql(line)) {
      const txt = tok || '';
      const w = ctx.measureText(txt).width;
      if (isMaskToken(txt)) {
        ctx.fillStyle = '#c4d0e2';
        ctx.fillRect(x + 1, y - 20, Math.max(14, w - 2), 26);
      } else {
        const cls = classifyToken(txt);
        if (cls.includes('keyword')) ctx.fillStyle = '#1f6feb';
        else if (cls.includes('fn')) ctx.fillStyle = '#7c3aed';
        else if (cls.includes('str')) ctx.fillStyle = '#1a7f4b';
        else if (cls.includes('punct')) ctx.fillStyle = '#5a6677';
        else ctx.fillStyle = '#0f172a';
        ctx.fillText(txt, x, y);
      }
      x += w;
    }
    y += lineH;
  }

  // footer
  ctx.fillStyle = '#aab4c4';
  ctx.font = `600 14px ${GIF_SANS}`;
  ctx.fillText('diffusion-llm · masked-diffusion text-to-SQL', padX, cardY + cardH - 22);
}

function gifWriteShort(out, value) {
  out.push(value & 255, (value >> 8) & 255);
}

function gifWriteSubBlocks(out, bytes) {
  for (let i = 0; i < bytes.length; i += 255) {
    const chunk = bytes.slice(i, i + 255);
    out.push(chunk.length, ...chunk);
  }
  out.push(0);
}

function gifLzwEncode(indices, minCodeSize = 8) {
  const clearCode = 1 << minCodeSize;
  const eoiCode = clearCode + 1;
  let codeSize = minCodeSize + 1;
  let dict = new Map();
  let next = eoiCode + 1;
  const bytes = [];
  let bitBuf = 0;
  let bitLen = 0;

  function writeCode(code) {
    bitBuf |= code << bitLen;
    bitLen += codeSize;
    while (bitLen >= 8) {
      bytes.push(bitBuf & 255);
      bitBuf >>= 8;
      bitLen -= 8;
    }
  }

  // Standard variable-width GIF LZW with a real dictionary, so the large flat
  // UI regions compress strongly (keeps high-res GIFs small). Code-size bump
  // ordering follows the canonical (omggif) encoder: widen *before* assigning
  // the code that reaches 2^codeSize, otherwise the decoder desyncs.
  writeCode(clearCode);
  if (!indices.length) { writeCode(eoiCode); if (bitLen > 0) bytes.push(bitBuf & 255); return bytes; }
  let prefix = indices[0];
  for (let i = 1; i < indices.length; i += 1) {
    const k = indices[i];
    const key = (prefix << 8) | k;
    const found = dict.get(key);
    if (found !== undefined) {
      prefix = found;
    } else {
      writeCode(prefix);
      if (next === 4096) {
        writeCode(clearCode);
        dict = new Map();
        next = eoiCode + 1;
        codeSize = minCodeSize + 1;
      } else {
        if (next >= (1 << codeSize) && codeSize < 12) codeSize += 1;
        dict.set(key, next);
        next += 1;
      }
      prefix = k;
    }
  }
  writeCode(prefix);
  writeCode(eoiCode);
  if (bitLen > 0) bytes.push(bitBuf & 255);
  return bytes;
}

function buildGifBlob(frames, prompt) {
  const canvas = document.createElement('canvas');
  canvas.width = GIF_SIZE;
  canvas.height = GIF_SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const out = [];
  'GIF89a'.split('').forEach((ch) => out.push(ch.charCodeAt(0)));
  gifWriteShort(out, GIF_SIZE);
  gifWriteShort(out, GIF_SIZE);
  out.push(0xf7, 0, 0);
  GIF_PALETTE.forEach((rgb) => out.push(rgb[0], rgb[1], rgb[2]));
  out.push(0x21, 0xff, 0x0b);
  'NETSCAPE2.0'.split('').forEach((ch) => out.push(ch.charCodeAt(0)));
  out.push(0x03, 0x01, 0x00, 0x00, 0x00);

  frames.forEach((snap, idx) => {
    renderGifFrame(ctx, snap, prompt, GIF_SIZE);
    const delay = idx === 0 ? 60 : (idx === frames.length - 1 ? 300 : 20);
    out.push(0x21, 0xf9, 0x04, 0x00);
    gifWriteShort(out, delay);
    out.push(0x00, 0x00);
    out.push(0x2c);
    gifWriteShort(out, 0);
    gifWriteShort(out, 0);
    gifWriteShort(out, GIF_SIZE);
    gifWriteShort(out, GIF_SIZE);
    out.push(0x00, 0x08);
    gifWriteSubBlocks(out, gifLzwEncode(gifBytesFromCanvas(ctx, GIF_SIZE, GIF_SIZE), 8));
  });
  out.push(0x3b);
  return new Blob([new Uint8Array(out)], { type: 'image/gif' });
}

function selectGifFrames(frames, maxFrames = 24) {
  if (frames.length <= maxFrames) return frames;
  const out = [];
  const lastIdx = frames.length - 1;
  for (let i = 0; i < maxFrames; i += 1) {
    const idx = Math.round((i / (maxFrames - 1)) * lastIdx);
    if (!out.length || out[out.length - 1] !== frames[idx]) out.push(frames[idx]);
  }
  return out;
}

function clearGifDownloadLink() {
  if (gifDownloadUrl) {
    URL.revokeObjectURL(gifDownloadUrl);
    gifDownloadUrl = '';
  }
  if (gifDownloadLink) {
    gifDownloadLink.removeAttribute('href');
    gifDownloadLink.classList.remove('visible');
  }
}

function setGifDownloadLink(url) {
  clearGifDownloadLink();
  gifDownloadUrl = url;
  if (gifDownloadLink) {
    gifDownloadLink.href = url;
    gifDownloadLink.classList.add('visible');
  }
}

function exportGifInBrowser() {
  const frames = cloneSnapshots(historySnapshots);
  if (terminalSqlText) {
    const last = frames[frames.length - 1] || {};
    if (!isTerminalSnapshot(last) || sanitizeFinalSql(snapshotText(last)) !== terminalSqlText) {
      frames.push({
        step: Number(last.step) || Number(last.total_steps) || frames.length,
        total_steps: Number(last.total_steps) || Number(last.step) || frames.length,
        sql_only: terminalSqlText,
        text: `<SQL>${terminalSqlText}</SQL>`,
      });
    }
  }
  if (!frames.length) throw new Error('No animation frames available.');
  const blob = buildGifBlob(selectGifFrames(frames, 18), promptInput ? promptInput.value : '');
  const url = URL.createObjectURL(blob);
  setGifDownloadLink(url);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'text2sql-diffusion.gif';
  document.body.appendChild(a);
  a.click();
  a.remove();
  return blob.size;
}

// Diffusion runs count denoising steps out of a cap; the Qwen engines count verifier passes (one token each for
// plain AR, an accepted draft plus one token for the diffusion drafter).
function stepLabel(snap) {
  if (!snap) return '';
  const ms = Number(snap.elapsed_ms);
  const time = Number.isFinite(ms) && ms > 0 ? ` · ${ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`}` : '';
  if (!snap.engine || snap.engine === 'diffusion') return `Step ${snap.step} / ${snap.total_steps}${time}`;
  const tokens = Number(snap.n_tokens) || 0;
  if (snap.engine === 'qwen_dflash' && Number(snap.drafted)) {
    return `Pass ${snap.step} · ${tokens} tokens · kept ${snap.accepted}/${snap.drafted} drafted${time}`;
  }
  return `Pass ${snap.step} · ${tokens} tokens${time}`;
}

function isTerminalSnapshot(snap) {
  if (!snap) return false;
  const step = Number(snap.step);
  const total = Number(snap.total_steps);
  return Number.isFinite(step) && Number.isFinite(total) && total > 0 && step === total;
}

function upsertSnapshot(snap) {
  if (!snap || terminalStateReached) return;
  const step = Number.isFinite(Number(snap.step)) ? Number(snap.step) : historySnapshots.length;
  if (historyByStep.has(step)) return;
  historyByStep.set(step, snap);
  historySnapshots = Array.from(historyByStep.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, v]) => v);
}

// --- Efficiency vs autoregressive decoding (in forward passes / "steps") ---
// Masked diffusion fills the whole SQL window in a bounded number of steps,
// independent of output length, and confidence-based early stopping can finish
// well before the step cap. An autoregressive decoder emits ~1 token per forward
// pass, so it needs roughly one step per generated token. We compare the AR token
// estimate against the actual diffusion steps used (last snapshot's `step`).
function computeEfficiency() {
  const sql = (terminalSqlText || '').trim();
  if (!sql) return null;

  let steps = 0;
  if (historySnapshots.length) {
    const last = historySnapshots[historySnapshots.length - 1] || {};
    steps = Number(last.step) || Number(last.total_steps) || (historySnapshots.length - 1) || historySnapshots.length;
  }
  if (!steps) {
    const stepsEl = document.getElementById('steps');
    steps = stepsEl ? parseInt(stepsEl.value, 10) : 0;
  }
  if (!steps || steps < 1) return null;

  // Autoregressive steps ≈ number of generated tokens (subword estimate).
  const arSteps = Math.max(1, Math.round(sql.length / CHARS_PER_TOKEN_EST));
  return { steps, arSteps, ratio: arSteps / steps };
}

function setEfficiencyIdle() {
  if (!effPill) return;
  if (effText) effText.textContent = 'vs traditional: —';
  effPill.dataset.state = 'idle';
  if (effInfoDyn) effInfoDyn.textContent = 'Run a generation to see this run’s step savings.';
}

function updateEfficiencyReadoutAr(last) {
  const passes = Number(last.step) || 1;
  const tokens = Number(last.n_tokens) || passes;
  const r = tokens / passes;
  if (last.engine === 'qwen_dflash') {
    if (effText) effText.textContent = `${r.toFixed(1)}× fewer passes vs AR`;
    effPill.dataset.state = r >= 1.05 ? 'good' : 'neutral';
    if (effInfoDyn) {
      effInfoDyn.textContent = `This run: the diffusion drafter proposed blocks of tokens and Qwen verified each block `
        + `in one pass, keeping ${tokens} tokens in ${passes} passes; plain autoregressive decoding needs one pass `
        + `per token (${tokens} here). Same output as plain Qwen.`;
    }
  } else {
    if (effText) effText.textContent = `${passes} passes (1 per token)`;
    effPill.dataset.state = 'neutral';
    if (effInfoDyn) {
      effInfoDyn.textContent = `This run: autoregressive decoding, one forward pass per token (${tokens} tokens).`;
    }
  }
}

function updateEfficiencyReadout() {
  if (!effPill) return;
  const last = historySnapshots.length ? historySnapshots[historySnapshots.length - 1] : null;
  if (last && last.engine && last.engine !== 'diffusion') { updateEfficiencyReadoutAr(last); return; }
  const eff = computeEfficiency();
  if (!eff) { setEfficiencyIdle(); return; }
  const r = eff.ratio;
  if (r >= 1.05) {
    // "vs AR" = versus traditional autoregressive (token-by-token) decoding; tooltip spells it out.
    if (effText) effText.textContent = `${r.toFixed(1)}× fewer steps vs AR`;
    effPill.dataset.state = 'good';
  } else {
    if (effText) effText.textContent = `${eff.steps} steps`;
    effPill.dataset.state = 'neutral';
  }
  if (effInfoDyn) {
    effInfoDyn.textContent = `This run: ${eff.steps} diffusion steps filled the SQL window in parallel; `
      + `autoregressive decoding emits ~1 token/step (~${eff.arSteps} steps here) → `
      + `${r.toFixed(2)}× ${r >= 1 ? 'fewer' : 'more'} forward passes.`;
  }
}

// --- Token-confidence-over-steps chart ---------------------------------------
const SVG_NS = 'http://www.w3.org/2000/svg';
function numOrNull(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function chartDataFromPayload(p) {
  const stats = p && Array.isArray(p.step_stats) ? p.step_stats.filter((s) => s && Number.isFinite(Number(s.step))) : null;
  if (!stats || !stats.length) return null;
  const used = numOrNull(p.steps_used) || stats.length;
  const cap = Math.max(numOrNull(p.max_steps_cap) || used, used);
  const windowTokens = Array.isArray(p.window_tokens) && p.window_tokens.length ? p.window_tokens : null;
  return { stats, threshold: numOrNull(p.confidence_threshold), cap, used, windowTokens };
}

// --- Interactive confidence timeline ----------------------------------------
// One component scrubs the denoising steps *and* visualises per-step token
// confidence. The x-axis is the denoising *step* over the full budget [0..cap],
// so the saved region (steps early-stop skipped) stays visible on the right. The
// range input is driven by step (not snapshot index): steps 0..used map 1:1 to
// snapshots, and steps beyond `used` clamp to the final result, so the native
// thumb and the drawn playhead stay perfectly aligned.
// The "gate" line is the hardest still-masked token's confidence (what early
// stop watches); the "mean" line is the typical remaining token.
const TL_VB_W = 1000, TL_VB_H = 140, TL_PT = 16, TL_PB = 16;
let timelineData = null;
let liveTL = null;

function clamp01(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return n < 0 ? 0 : n > 1 ? 1 : n;
}

function tlYVB(p) {
  return TL_PT + (1 - clamp01(p)) * (TL_VB_H - TL_PT - TL_PB);
}

function tlXStep(step, cap) {
  return cap <= 0 ? 0 : (Math.max(0, Math.min(step, cap)) / cap) * TL_VB_W;
}

function setTimelineIdle() {
  timelineData = null;
  liveTL = null;
  if (snapSlider) {
    snapSlider.disabled = true;
    snapSlider.value = '0';
    snapSlider.max = '0';
  }
  tlHeatActiveStep = null;
  tlDraftStep = null;
  if (timelineDrafts) timelineDrafts.replaceChildren();
  if (lgStop) lgStop.textContent = 'early-stop';
  if (timelineSvg) timelineSvg.replaceChildren();
  if (timelineHeat) {
    const ctx = timelineHeat.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, timelineHeat.width, timelineHeat.height);
  }
  if (timeline) {
    timeline.dataset.state = 'idle';
    timeline.dataset.hasConf = '0';
    timeline.dataset.hasStop = '0';
    timeline.dataset.hasGrid = '0';
    timeline.dataset.hasDrafts = '0';
    applyTlView();
  }
  if (timelineReadout) timelineReadout.textContent = '—';
}

function buildTimelineData(chartData) {
  const snaps = historySnapshots;
  if (!snaps.length) return null;
  const statByStep = new Map();
  if (chartData && Array.isArray(chartData.stats)) {
    chartData.stats.forEach((s) => {
      const st = Number(s.step);
      if (Number.isFinite(st)) statByStep.set(st, s);
    });
  }
  const stepToIdx = new Map();
  const points = snaps.map((snap, idx) => {
    const step = Number.isFinite(Number(snap.step)) ? Number(snap.step) : idx;
    const stat = statByStep.get(step);
    stepToIdx.set(step, idx);
    return {
      idx,
      step,
      minP: stat ? clamp01(stat.min_p) : null,
      meanP: stat ? clamp01(stat.mean_p) : null,
    };
  });
  const last = points[points.length - 1];
  const used = chartData && Number.isFinite(chartData.used) ? chartData.used : last.step;
  const lastTotal = Number(snaps[snaps.length - 1].total_steps);
  const cap = chartData && Number.isFinite(chartData.cap)
    ? Math.max(chartData.cap, used)
    : Math.max(Number.isFinite(lastTotal) ? lastTotal : used, used);
  const threshold = chartData && chartData.threshold != null ? clamp01(chartData.threshold) : null;
  const hasConf = points.some((p) => p.minP != null);
  return {
    points, stepToIdx, used, cap, threshold, hasConf,
    stats: chartData ? chartData.stats : null,
    windowTokens: chartData ? chartData.windowTokens : null,
  };
}

// Map a step on the scrubber to the snapshot that should be shown. Steps beyond
// `used` (inside the saved region) resolve to the final committed snapshot.
function snapshotForStep(step) {
  if (!timelineData) return { snap: null, idx: 0, point: null };
  const { points, stepToIdx, used } = timelineData;
  const target = Math.min(step, used);
  let idx = stepToIdx.has(target) ? stepToIdx.get(target) : points.length - 1;
  // Nearest lower step if an exact match is missing (defensive).
  if (!stepToIdx.has(target)) {
    for (let s = target; s >= 0; s -= 1) {
      if (stepToIdx.has(s)) { idx = stepToIdx.get(s); break; }
    }
  }
  return { snap: historySnapshots[idx], idx, point: points[idx] };
}

function svgNode(name, attrs) {
  const node = document.createElementNS(SVG_NS, name);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  return node;
}

function renderTimeline(data) {
  if (!timelineSvg) return;
  timelineSvg.replaceChildren();
  const { points, used, cap, threshold, hasConf } = data;
  const baseY = tlYVB(0);

  // faint gridlines at 0 / 50 / 100%
  [0, 0.5, 1].forEach((g) => {
    timelineSvg.appendChild(svgNode('line', {
      x1: 0, x2: TL_VB_W, y1: tlYVB(g), y2: tlYVB(g),
      stroke: '#e3e9f3', 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke',
    }));
  });

  // saved-steps region (early stop finished before the cap) — drawn first so the
  // curve and threshold sit on top of the shading. Suppressed while the run is
  // still animating (we don't yet know where it will stop).
  if (!data.live && used < cap) {
    const xs = tlXStep(used, cap);
    timelineSvg.appendChild(svgNode('rect', {
      x: xs, y: 0, width: Math.max(0, TL_VB_W - xs), height: TL_VB_H,
      fill: '#1f6feb', opacity: 0.06,
    }));
    timelineSvg.appendChild(svgNode('line', {
      x1: xs, x2: xs, y1: 0, y2: TL_VB_H,
      stroke: '#1f6feb', 'stroke-width': 1.5, 'stroke-dasharray': '4 4',
      opacity: 0.5, 'vector-effect': 'non-scaling-stroke',
    }));
  }

  if (!hasConf) {
    // No confidence telemetry — keep a clean centred scrubber baseline.
    timelineSvg.appendChild(svgNode('line', {
      x1: 0, x2: tlXStep(used, cap), y1: TL_VB_H / 2, y2: TL_VB_H / 2,
      stroke: '#cfd8e6', 'stroke-width': 2, 'vector-effect': 'non-scaling-stroke',
    }));
    return;
  }

  // threshold line (early-stop gate level)
  if (threshold != null) {
    const yt = tlYVB(threshold);
    timelineSvg.appendChild(svgNode('line', {
      x1: 0, x2: TL_VB_W, y1: yt, y2: yt,
      stroke: '#a76f1d', 'stroke-width': 1.4, 'stroke-dasharray': '6 5',
      'vector-effect': 'non-scaling-stroke',
    }));
  }

  // Gate value for a point: step 0 (all masked) has no stat → treat as 0 so the
  // curve rises from the baseline; later gaps reuse the previous known value.
  let prevMin = 0;
  let prevMean = 0;
  const withVals = points.map((p) => {
    const minP = p.minP != null ? p.minP : (p.idx === 0 ? 0 : prevMin);
    const meanP = p.meanP != null ? p.meanP : (p.idx === 0 ? 0 : prevMean);
    prevMin = minP; prevMean = meanP;
    return { x: tlXStep(p.step, cap), minP, meanP };
  });

  const gatePts = withVals.map((p) => `${p.x.toFixed(1)},${tlYVB(p.minP).toFixed(1)}`);
  const meanPts = withVals.map((p) => `${p.x.toFixed(1)},${tlYVB(p.meanP).toFixed(1)}`);
  const lastX = withVals[withVals.length - 1].x.toFixed(1);

  // area under the gate line
  timelineSvg.appendChild(svgNode('polygon', {
    points: `0,${baseY.toFixed(1)} ${gatePts.join(' ')} ${lastX},${baseY.toFixed(1)}`,
    fill: '#1f6feb', opacity: 0.10,
  }));
  // mean line (dashed, context)
  timelineSvg.appendChild(svgNode('polyline', {
    points: meanPts.join(' '), fill: 'none', stroke: '#8a94a6',
    'stroke-width': 1.5, 'stroke-dasharray': '5 4', 'vector-effect': 'non-scaling-stroke',
  }));
  // gate line (hero)
  timelineSvg.appendChild(svgNode('polyline', {
    points: gatePts.join(' '), fill: 'none', stroke: '#1f6feb',
    'stroke-width': 2.4, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
    'vector-effect': 'non-scaling-stroke',
  }));
}

// --- Token heatmap view -------------------------------------------------------
// Alternative rendering of the same timeline: x = denoising step, y = token
// position in the SQL window. Masked cells are shaded by that token's calibrated
// confidence (pale -> accent blue); the step where a token locks in flashes
// strong green and stays pale green afterwards. Same scrubber, same playhead.
const HEAT_COMMIT = [26, 127, 75];     // #1a7f4b — cell where the token commits
const HEAT_COMMIT_PALE = [205, 234, 219]; // committed & settled
const HEAT_CONF_LO = [231, 237, 248];  // masked, no confidence yet
const HEAT_CONF_HI = [31, 111, 235];   // masked, confidence ~1

function heatRgb(rgb, alpha) {
  return alpha == null ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})` : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;
}

function heatConfColor(p) {
  const t = clamp01(p);
  const mix = (i) => Math.round(HEAT_CONF_LO[i] + (HEAT_CONF_HI[i] - HEAT_CONF_LO[i]) * t);
  return `rgb(${mix(0)},${mix(1)},${mix(2)})`;
}

// Normalise step_stats into per-step columns for painting/hover. Returns null
// when the run carries no per-position telemetry (old cached runs). `rowCap`
// (the query's committed content length) trims the PAD tail while a run is
// still live and the final token labels are unknown.
function buildHeatGrid(stats, windowTokens, rowCap) {
  if (!Array.isArray(stats)) return null;
  const cols = stats
    .filter((s) => s && Number.isFinite(Number(s.step)) && Array.isArray(s.pos) && s.pos.length)
    .map((s) => ({
      step: Number(s.step),
      maskP: new Map(s.pos.map((p, i) => [p, clamp01(Array.isArray(s.pos_p) ? s.pos_p[i] : 0)])),
      commit: new Set(Array.isArray(s.commit_pos) ? s.commit_pos : []),
    }))
    .sort((a, b) => a.step - b.step);
  if (!cols.length) return null;
  let rowCount = Array.isArray(windowTokens) && windowTokens.length ? windowTokens.length : 0;
  if (!rowCount && Number.isFinite(Number(rowCap)) && rowCap > 0) rowCount = Number(rowCap);
  if (!rowCount) {
    cols.forEach((c) => c.maskP.forEach((_, p) => { rowCount = Math.max(rowCount, p + 1); }));
  }
  if (!rowCount) return null;
  // Last step that committed each row (targeted-remask can re-open a row, so a
  // later masked sighting clears an earlier commit).
  const committedAt = new Array(rowCount).fill(null);
  cols.forEach((c) => {
    c.maskP.forEach((_, p) => { if (p < rowCount) committedAt[p] = null; });
    c.commit.forEach((p) => { if (p < rowCount) committedAt[p] = c.step; });
  });
  return { cols, colByStep: new Map(cols.map((c) => [c.step, c])), rowCount, committedAt };
}

function heatGridFor(data) {
  if (!data) return null;
  if (data._heatGrid === undefined) {
    data._heatGrid = buildHeatGrid(data.stats, data.windowTokens, data.liveTokens);
  }
  return data._heatGrid;
}

const HEAT_MONO = '"DejaVu Sans Mono", ui-monospace, Menlo, Monaco, Consolas, monospace';

// The trace is transposed relative to a naive heatmap: x = token position in
// reading order (mirrors the SQL in the live box above), y = denoising step,
// top to bottom. Token count grows horizontally where there is room, so the
// plot height is fixed no matter how long the query gets; the y-axis is
// bounded by the steps actually used. The scrubbed step renders as a
// highlighted row. (tlHeatActiveStep / heatRepaintQueued live with the other
// module state at the top of the file.)
function queueHeatRepaint() {
  if (heatRepaintQueued) return;
  heatRepaintQueued = true;
  requestAnimationFrame(() => {
    heatRepaintQueued = false;
    if (timeline && timeline.dataset.view === 'heat' && timelineData) {
      renderHeatTimeline(timelineData);
    }
  });
}

function renderHeatTimeline(data) {
  if (!timelineHeat || !data) return;
  const w = timelineHeat.clientWidth;
  const h = timelineHeat.clientHeight;
  if (!w || !h) return; // hidden — rendered again when the view becomes visible
  const dpr = window.devicePixelRatio || 1;
  timelineHeat.width = Math.round(w * dpr);
  timelineHeat.height = Math.round(h * dpr);
  const ctx = timelineHeat.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, w, h);
  const grid = heatGridFor(data);
  if (!grid) return;

  const { rowCount: tokens, colByStep } = grid;
  // `revealed` — rows the animation has reached (0 on the step-0 frame);
  // `layoutSteps` — rows the grid is laid out for. When the final step count
  // is already known (post-run replay), lay out for it from the first frame
  // so the grid fills in without reflowing.
  const revealed = Math.max(0, Number(data.used) || 0);
  const layoutSteps = Math.max(1, revealed, Number(data.totalUsed) || 0);
  const used = Math.max(1, revealed); // interaction clamp (scrub/hover)
  const cap = Math.max(layoutSteps, Number(data.cap) || 0);
  const labels = Array.isArray(data.windowTokens)
    ? data.windowTokens.map((t) => String(t || '').trim())
    : null;

  const gutterW = 22; // step numbers
  const rightPad = 4;
  const gridX0 = gutterW;
  const gridW = Math.max(10, w - gutterW - rightPad);
  const colW = gridW / tokens;
  // Reserve the label row whenever columns are wide enough to label. No live
  // height gate here: during the tab-switch height transition a gate on `h`
  // would flip partway and pop the labels in, reflowing every cell. The heat
  // plot's settled height is always tall enough for the axis.
  const showAxis = !!labels && colW >= 8;
  const axisH = showAxis ? 38 : 6;
  const gridY0 = 4;
  const gridH = Math.max(10, h - gridY0 - axisH);
  const rowH = gridH / layoutSteps;
  const active = tlHeatActiveStep == null
    ? revealed
    : Math.max(0, Math.min(tlHeatActiveStep, revealed));
  data._heatLayout = { gutterW, gridX0, gridW, gridY0, gridH, axisH, rowH, colW, used, cap, layoutSteps, tokens };

  // cells
  const gapX = colW >= 3 ? 1 : 0;
  const gapY = rowH >= 4 ? 1 : 0;
  const committed = new Array(tokens).fill(false);
  let lastCol = null;
  for (let s = 1; s <= revealed; s += 1) {
    const col = colByStep.get(s);
    const eff = col || lastCol; // live snapshots may skip dedup'd steps
    if (col) col.maskP.forEach((_, p) => { if (p < tokens) committed[p] = false; });
    const y = gridY0 + (s - 1) * rowH;
    const ch = Math.max(0.5, rowH - gapY);
    for (let p = 0; p < tokens; p += 1) {
      let fill;
      if (col && col.commit.has(p)) fill = heatRgb(HEAT_COMMIT);
      else if (committed[p]) fill = heatRgb(HEAT_COMMIT_PALE);
      else if (eff && eff.maskP.has(p)) fill = heatConfColor(eff.maskP.get(p));
      else fill = heatConfColor(0);
      ctx.fillStyle = fill;
      ctx.fillRect(gridX0 + p * colW, y, Math.max(0.5, colW - gapX), ch);
    }
    if (col) {
      col.commit.forEach((p) => { if (p < tokens) committed[p] = true; });
      lastCol = col;
    }
  }

  // rows the replay has not reached yet: faint placeholders holding the layout
  if (layoutSteps > revealed) {
    ctx.fillStyle = '#f2f6fb';
    for (let s = revealed + 1; s <= layoutSteps; s += 1) {
      ctx.fillRect(gridX0, gridY0 + (s - 1) * rowH, gridW, Math.max(0.5, rowH - gapY));
    }
  }

  // step numbers in the gutter (sparse when rows get thin)
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const every = Math.max(1, Math.ceil(10 / rowH));
  for (let s = 1; s <= layoutSteps; s += 1) {
    if (s !== 1 && s !== layoutSteps && s !== active && (s - 1) % every !== 0) continue;
    const isActive = s === active;
    ctx.fillStyle = isActive ? '#1f6feb' : (s > revealed ? '#c4cdda' : '#8a94a6');
    ctx.font = `${isActive ? 700 : 600} 9px ${GIF_SANS}`;
    ctx.fillText(String(s), gridX0 - 6, gridY0 + (s - 0.5) * rowH);
  }
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';

  // scrubbed-step highlight
  if (active >= 1) {
    ctx.strokeStyle = '#1f6feb';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(gridX0 - 0.75, gridY0 + (active - 1) * rowH - 0.75, gridW + 1.5, rowH + 0.5);
  }

  // Token labels under their columns, matplotlib-style rotated ticks. The
  // rotated baselines are colW*cos45 apart, so when columns get narrow only
  // every k-th column is labelled — labels never overlap each other. (The
  // early-stop note lives in the legend row, not on the canvas, for the same
  // reason: nothing drawn here can collide with it.)
  if (showAxis) {
    const yTop = gridY0 + gridH + 7;
    const maxLabelPx = (axisH - 8) / 0.707;
    const fontPx = colW >= 14 ? 9.5 : 8.5;
    const labelEvery = colW * 0.707 >= fontPx ? 1 : Math.ceil(fontPx / (colW * 0.707));
    ctx.fillStyle = '#5a6677';
    ctx.font = `600 ${fontPx}px ${HEAT_MONO}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let p = 0; p < tokens; p += 1) {
      if (p % labelEvery !== 0) continue;
      let t = labels[p];
      if (!t) continue;
      while (t.length > 1 && ctx.measureText(t).width > maxLabelPx) t = t.slice(0, -1);
      ctx.save();
      ctx.translate(gridX0 + (p + 0.5) * colW, yTop);
      ctx.rotate(-Math.PI / 4);
      ctx.fillText(t, 0, 0);
      ctx.restore();
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
  }
}

// In heat view the scrubber covers only the steps that actually ran — the
// saved budget is one frozen final state, nothing to scrub.
function syncScrubberToView() {
  if (!snapSlider || !timelineData || timelineData.live) return;
  const heat = timeline && timeline.dataset.view === 'heat';
  snapSlider.max = String(heat ? timelineData.used : timelineData.cap);
  if (heat && parseInt(snapSlider.value, 10) > timelineData.used) {
    snapSlider.value = String(timelineData.used);
  }
  if (!snapSlider.disabled) {
    updateTimelinePlayhead(parseInt(snapSlider.value, 10) || 0);
  }
}

// View preference persists across runs; the heatmap only activates when the
// current run actually carries per-position telemetry.
let tlViewPref = 'curves';
try {
  const saved = localStorage.getItem('tlView');
  if (saved === 'heat' || saved === 'drafts') tlViewPref = saved;
} catch (e) { /* no-op */ }

// Redraw the heatmap on every frame across the plot's height transition
// (CSS `transition: height 180ms`). The canvas is a raster: a single draw
// would be sized for the pre-transition height and then stretched as the plot
// grows, which looks blurry and jerky. Repainting each frame keeps it crisp
// and lets the grid grow smoothly. Only kicked when *entering* heat view.
let heatResizeRaf = 0;
function animateHeatIn() {
  cancelAnimationFrame(heatResizeRaf);
  const start = performance.now();
  const step = (t) => {
    if (!timeline || timeline.dataset.view !== 'heat' || !timelineData) return;
    renderHeatTimeline(timelineData);
    if (t - start < 240) heatResizeRaf = requestAnimationFrame(step); // ~180ms transition + margin
  };
  heatResizeRaf = requestAnimationFrame(step);
}

let tlViewCurrent = null;
function applyTlView() {
  if (!timeline) return;
  const hasGrid = timeline.dataset.hasGrid === '1';
  const hasDrafts = timeline.dataset.hasDrafts === '1';
  const eff = tlViewPref === 'drafts' && hasDrafts ? 'drafts' : (tlViewPref === 'heat' && hasGrid ? 'heat' : 'curves');
  const enteringHeat = eff === 'heat' && tlViewCurrent !== 'heat';
  timeline.dataset.view = eff;
  tlViewCurrent = eff;
  [tlTabCurves, tlTabHeat, tlTabDrafts].forEach((btn) => {
    if (!btn) return;
    const active = btn.dataset.tlview === eff;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  if (eff === 'drafts') {
    renderDrafts(timelineData);
  } else if (eff === 'heat' && timelineData) {
    if (enteringHeat) animateHeatIn();               // smooth across the height grow
    else requestAnimationFrame(() => renderHeatTimeline(timelineData));
    requestAnimationFrame(syncScrubberToView);
  } else if (timelineData) {
    syncScrubberToView();
  }
}

function setTlView(v) {
  tlViewPref = v === 'heat' || v === 'drafts' ? v : 'curves';
  try { localStorage.setItem('tlView', tlViewPref); } catch (e) { /* no-op */ }
  applyTlView();
}

function syncTimelineGridState(data) {
  if (!timeline) return;
  const hasGrid = !!(data && data.stats && data.stats.some((s) => s && Array.isArray(s.pos) && s.pos.length));
  const hasDrafts = !!(data && data.stats && data.stats.some((s) => s && Array.isArray(s.draft)));
  timeline.dataset.hasGrid = hasGrid ? '1' : '0';
  timeline.dataset.hasDrafts = hasDrafts ? '1' : '0';
  applyTlView();
}

function renderTimelineView(data) {
  renderTimeline(data); // SVG curves stay warm so switching back is instant
  if (timeline && timeline.dataset.view === 'heat') renderHeatTimeline(data);
  if (timeline && timeline.dataset.view === 'drafts') renderDrafts(data);
}

// Draft trace for Qwen + diffusion drafter: one row per verifier pass. Blue = tokens the diffusion drafter
// proposed and Qwen accepted, orange = Qwen's own token (its correction at the first disagreement, or the token
// after a fully accepted block), struck = drafted tokens thrown away (red: the one Qwen disagreed with).
function draftChip(text, cls) {
  // a token's leading space becomes a gap between chips, so a row reads like the SQL it adds
  const el = document.createElement('span');
  const spaced = /^\s/.test(text);
  el.className = `dr-chip ${cls}${spaced ? ' dr-sp' : ''}`;
  el.textContent = spaced ? text.trimStart() || '␣' : text;
  return el;
}

function draftTokensThrough(step) {
  const stats = timelineData && Array.isArray(timelineData.stats) ? timelineData.stats : [];
  return stats.filter((st) => st && Array.isArray(st.draft) && Number(st.step) <= step)
    .reduce((n, st) => n + (Number(st.kept) || 0) + 1, 0);
}

function renderDrafts(data) {
  if (!timelineDrafts) return;
  const stats = (data && Array.isArray(data.stats) ? data.stats : [])
    .filter((st) => st && Array.isArray(st.draft))
    .sort((a, b) => Number(a.step) - Number(b.step));
  const rows = stats.map((st) => {
    const row = document.createElement('div');
    row.className = 'dr-row';
    row.dataset.step = String(st.step);
    const pass = document.createElement('span');
    pass.className = 'dr-pass';
    pass.textContent = `pass ${st.step}`;
    const chips = document.createElement('span');
    chips.className = 'dr-chips';
    const kept = Math.max(0, Number(st.kept) || 0);
    st.draft.slice(0, kept).forEach((t) => chips.appendChild(draftChip(t, 'dr-acc')));
    chips.appendChild(draftChip(st.fix != null ? st.fix : '', 'dr-fix'));
    const dropped = st.draft.slice(kept);
    if (dropped.length) {
      const gap = document.createElement('span');
      gap.className = 'dr-gap';
      chips.appendChild(gap);
      // runs of the same discarded token (typically end markers past the end of the SQL) collapse to one chip
      for (let i = 0; i < dropped.length;) {
        let j = i + 1;
        while (i > 0 && j < dropped.length && dropped[j] === dropped[i]) j += 1;
        const chip = draftChip(dropped[i], i === 0 ? 'dr-drop dr-miss' : 'dr-drop');
        if (j - i > 1) chip.textContent += ` ×${j - i}`;
        chips.appendChild(chip);
        i = j;
      }
    }
    const summary = document.createElement('span');
    summary.className = 'dr-kept';
    summary.innerHTML = st.draft.length
      ? `<b>${kept}</b>/${st.draft.length} kept · +${kept + 1}`
      : 'first token · +1';
    row.append(pass, chips, summary);
    return row;
  });
  timelineDrafts.replaceChildren(...rows);
  markDraftRows(data && data.live ? null : tlDraftStep);
}

let tlDraftStep = null;
function markDraftRows(step) {
  if (!timelineDrafts) return;
  timelineDrafts.querySelectorAll('.dr-row').forEach((row) => {
    row.classList.toggle('dr-future', step != null && Number(row.dataset.step) > step);
  });
}

function updateTimelinePlayhead(stepVal) {
  if (!timelineData || !timelinePlayhead) return;
  const { cap, used } = timelineData;
  const step = Math.max(0, Math.min(stepVal, cap));
  if (timeline && timeline.dataset.view === 'heat') {
    // heat view: the scrubbed step is a highlighted row, redrawn on the canvas
    tlHeatActiveStep = step;
    queueHeatRepaint();
  } else if (timeline && timeline.dataset.view === 'drafts') {
    // drafts view: passes after the scrubbed one fade out (none while the run is live)
    tlDraftStep = timelineData.live ? null : step;
    markDraftRows(tlDraftStep);
  } else {
    timelinePlayhead.style.left = `${cap <= 0 ? 50 : (step / cap) * 100}%`;
  }

  const { point } = snapshotForStep(step);
  if (timelineDot) {
    const gate = point && point.minP != null ? point.minP : (timelineData.hasConf ? 0 : 0.5);
    timelineDot.style.top = `${(tlYVB(gate) / TL_VB_H) * 100}%`;
  }

  if (timelineReadout && timeline && timeline.dataset.view === 'drafts') {
    const tokens = draftTokensThrough(step);
    timelineReadout.innerHTML = `<span class="ro-step">Pass ${step} / ${cap}</span> · ${tokens} tokens`
      + (step > 0 ? ` · <span class="ro-gate">${(tokens / step).toFixed(1)}</span> per pass` : '');
  } else if (timelineReadout) {
    if (step > used) {
      timelineReadout.innerHTML =
        `<span class="ro-step">Step ${step} / ${cap}</span> · early-stopped at ${used}`;
    } else if (!point || point.minP == null) {
      timelineReadout.innerHTML =
        `<span class="ro-step">Step ${step} / ${cap}</span> · start`;
    } else {
      const gatePct = Math.round(point.minP * 100);
      const meanPct = Math.round((point.meanP != null ? point.meanP : point.minP) * 100);
      timelineReadout.innerHTML =
        `<span class="ro-step">Step ${step} / ${cap}</span>`
        + ` · gate <span class="ro-gate">${gatePct}%</span>`
        + ` · mean <span class="ro-mean">${meanPct}%</span>`;
    }
  }
}

function showTimeline(payload) {
  const chartData = chartDataFromPayload(payload) || lastChartData;
  if (chartData) lastChartData = chartData;
  timelineData = buildTimelineData(chartData);
  if (!timelineData) { setTimelineIdle(); return; }

  if (timeline) {
    timeline.dataset.state = 'ready';
    timeline.dataset.hasConf = timelineData.hasConf ? '1' : '0';
    timeline.dataset.hasStop = timelineData.used < timelineData.cap ? '1' : '0';
  }
  if (lgStop) {
    lgStop.textContent = timelineData.used < timelineData.cap
      ? `early-stop @ ${timelineData.used} · ${timelineData.cap - timelineData.used} saved`
      : 'early-stop';
  }
  syncTimelineGridState(timelineData);
  renderTimelineView(timelineData);
  if (snapSlider) {
    snapSlider.max = String(timelineData.cap);
    snapSlider.value = String(timelineData.used);
    snapSlider.disabled = false;
  }
  updateTimelinePlayhead(timelineData.used);
}

// Grow the confidence curve in sync with the live token reveal: each animated
// snapshot carries its step's confidence, so we upsert a point and re-render the
// partial curve with the playhead riding the newest step. The saved-region and
// scrubbing are deferred to showTimeline() once the run is done.
function ensureLiveTL(snap) {
  const cap = Number(snap.total_steps);
  const thr = snap.conf_threshold != null ? clamp01(snap.conf_threshold) : null;
  if (!liveTL) {
    liveTL = {
      stepToIdx: new Map(),
      points: [],
      gridStats: new Map(),
      contentEnd: 0,
      cap: Number.isFinite(cap) ? cap : 0,
      threshold: thr,
      hasConf: false,
    };
  }
  if (Number.isFinite(cap)) liveTL.cap = Math.max(liveTL.cap, cap);
  if (thr != null) liveTL.threshold = thr;
  return liveTL;
}

function upsertLivePoint(step, minP, meanP) {
  if (liveTL.stepToIdx.has(step)) {
    const p = liveTL.points[liveTL.stepToIdx.get(step)];
    if (minP != null) p.minP = minP;
    if (meanP != null) p.meanP = meanP;
  } else {
    liveTL.points.push({ idx: liveTL.points.length, step, minP, meanP });
    liveTL.stepToIdx.set(step, liveTL.points.length - 1);
  }
  if (minP != null) liveTL.hasConf = true;
}

// Merge a snapshot's step telemetry into the live model. Snapshots carry every
// stat produced since the previous emitted frame (`stats_delta`), so frames the
// server deduplicated still deliver their commits/confidences here. Called for
// every received snapshot — including ones the animator skips while catching up.
function mergeLiveTimelineStats(snap) {
  if (!snap) return;
  ensureLiveTL(snap);
  const deltas = Array.isArray(snap.stats_delta)
    ? snap.stats_delta
    // pre-stats_delta cache entries: single stat attached to the snapshot
    : (Array.isArray(snap.pos) && snap.pos.length
      ? [{ step: snap.step, pos: snap.pos, pos_p: snap.pos_p, commit_pos: snap.commit_pos, min_p: snap.min_p, mean_p: snap.mean_p }]
      : []);
  deltas.forEach((st) => {
    const sn = Number(st && st.step);
    if (!Number.isFinite(sn)) return;
    if (Array.isArray(st.pos) && st.pos.length) liveTL.gridStats.set(sn, st);
    upsertLivePoint(sn, st.min_p != null ? clamp01(st.min_p) : null, st.mean_p != null ? clamp01(st.mean_p) : null);
  });
  const ce = Number(snap.content_end);
  if (Number.isFinite(ce)) liveTL.contentEnd = Math.max(liveTL.contentEnd, ce);
}

function appendLiveTimeline(snap) {
  if (!snap || !timeline) return;
  const step = Number(snap.step);
  if (!Number.isFinite(step)) return;
  ensureLiveTL(snap);
  mergeLiveTimelineStats(snap);
  upsertLivePoint(
    step,
    snap.min_p != null ? clamp01(snap.min_p) : null,
    snap.mean_p != null ? clamp01(snap.mean_p) : null,
  );

  liveTL.points.sort((a, b) => a.step - b.step);
  liveTL.points.forEach((p, i) => { p.idx = i; liveTL.stepToIdx.set(p.step, i); });

  // During the post-run replay the final payload is already in hand, so the
  // trace animates with its exact final geometry: correct token count, labels,
  // and complete per-step stats — only the reveal advances with the replay.
  const finalChart = donePayload ? chartDataFromPayload(donePayload) : null;

  timelineData = {
    points: liveTL.points,
    stepToIdx: liveTL.stepToIdx,
    used: step,
    cap: Math.max(liveTL.cap, step),
    threshold: liveTL.threshold,
    hasConf: liveTL.hasConf,
    stats: finalChart && finalChart.stats ? finalChart.stats
      : (liveTL.gridStats.size ? Array.from(liveTL.gridStats.values()) : null),
    windowTokens: finalChart ? finalChart.windowTokens : null,
    totalUsed: finalChart ? finalChart.used : null,
    liveTokens: !finalChart && liveTL.contentEnd ? liveTL.contentEnd : null,
    live: true,
  };
  timeline.dataset.state = 'ready';
  timeline.dataset.hasConf = liveTL.hasConf ? '1' : '0';
  timeline.dataset.hasStop = '0';
  syncTimelineGridState(timelineData);
  renderTimelineView(timelineData);
  updateTimelinePlayhead(step);
}

function applySnapshotAnimated(snap) {
  if (!snap) return;
  const isTerm = isTerminalSnapshot(snap);
  const text = isTerm
    ? sanitizeFinalSql(snapshotText(snap))
    : snapshotText(snap);
  updateTokenDisplay(text);
  stepBox.textContent = stepLabel(snap);
  appendLiveTimeline(snap);
}

function applySnapshotImmediate(snap) {
  if (!snap) return;
  const text = isTerminalSnapshot(snap)
    ? sanitizeFinalSql(snapshotText(snap))
    : snapshotText(snap);
  updateTokenDisplay(text);
  stepBox.textContent = stepLabel(snap);
}

function ensurePlayback() {
  if (playbackTimer) return;
  playbackTimer = setInterval(() => {
    if (!pendingSnapshots.length) {
      clearInterval(playbackTimer);
      playbackTimer = null;
      maybeFinalize();
      return;
    }
    applySnapshotAnimated(pendingSnapshots.shift());
    maybeFinalize();
  }, 60);
}

function enqueueAnimated(snap) {
  if (!snap) return;
  pendingSnapshots.push(snap);
  ensurePlayback();
}

function replayAllOnceAndFinalize() {
  setUiState(UI_MODES.FINALIZING);
  // Replay all non-terminal history steps, then append one canonical terminal frame.
  pendingSnapshots = historySnapshots.filter((snap) => !isTerminalSnapshot(snap));
  const terminalFromHistory = historySnapshots.find((snap) => isTerminalSnapshot(snap));
  const terminalStep = terminalFromHistory
    ? Number(terminalFromHistory.step)
    : (historySnapshots.length ? Number(historySnapshots[historySnapshots.length - 1].step) : 0);
  const terminalTotal = terminalFromHistory
    ? Number(terminalFromHistory.total_steps)
    : (historySnapshots.length ? Number(historySnapshots[historySnapshots.length - 1].total_steps) : terminalStep);
  const resolvedTerminalText = terminalSqlText || (terminalFromHistory ? sanitizeFinalSql(snapshotText(terminalFromHistory)) : '');
  if (resolvedTerminalText) {
    if (!terminalSqlText) terminalSqlText = resolvedTerminalText;
    // keep the engine fields (Qwen runs: passes, tokens, drafts) for the step label and efficiency readout
    const lastSnap = terminalFromHistory || historySnapshots[historySnapshots.length - 1] || {};
    const engineFields = {};
    ['engine', 'n_tokens', 'drafted', 'accepted', 'elapsed_ms'].forEach((k) => { if (lastSnap[k] != null) engineFields[k] = lastSnap[k]; });
    pendingSnapshots.push({
      ...engineFields,
      step: Number.isFinite(terminalStep) ? terminalStep : 0,
      total_steps: Number.isFinite(terminalTotal) ? terminalTotal : (Number.isFinite(terminalStep) ? terminalStep : 0),
      sql_only: resolvedTerminalText,
      text: `<SQL>${resolvedTerminalText}</SQL>`,
    });
  }
  if (!pendingSnapshots.length) {
    maybeFinalize();
    return;
  }
  ensurePlayback();
}

function maybeFinalize() {
  if (!donePayload || pendingSnapshots.length) return;
  finishRun(donePayload);
  donePayload = null;
}

function finishRun(payload) {
  stopTransports();
  terminalStateReached = true;

  if (payload && payload.sql_only) {
    terminalSqlText = sanitizeFinalSql(payload.sql_only);
  }
  if (!terminalSqlText && historySnapshots.length > 0) {
    const lastTerminal = historySnapshots.find((s) => isTerminalSnapshot(s));
    const lastSnap = lastTerminal || historySnapshots[historySnapshots.length - 1];
    terminalSqlText = sanitizeFinalSql(snapshotText(lastSnap));
  }
  if (payload && payload.state === 'error') {
    pendingRunSignature = '';
    setStatus(payload.status || 'Run failed.');
    renderImmediate('Run failed. Check status for details.');
    setUiState(UI_MODES.ERROR);
    setTimeout(() => setUiState(UI_MODES.IDLE), 600);
    return;
  }

  if (payload && payload.state === 'timed_out') {
    pendingRunSignature = '';
    setStatus(payload.status || 'Run timed out.');
    renderImmediate('Run timed out.');
    setUiState(UI_MODES.IDLE);
    return;
  }

  if (payload && payload.state === 'stopped') {
    pendingRunSignature = '';
    setStatus(payload.status || 'Run stopped.');
    renderImmediate('Run stopped.');
    setUiState(UI_MODES.IDLE);
    return;
  }

  if (historySnapshots.length > 0) {
    lastCompletedSnapshots = cloneSnapshots(historySnapshots);
    lastCompletedTerminalSql = terminalSqlText || '';
    if (pendingRunSignature) lastCompletedSignature = pendingRunSignature;
  }
  pendingRunSignature = '';

  setStatus('Completed.');

  if (historySnapshots.length > 0) {
    showTimeline(payload);
    if (terminalSqlText) {
      updateTokenDisplay(terminalSqlText);
    } else {
      applySnapshotImmediate(historySnapshots[historySnapshots.length - 1]);
    }
  } else if (terminalSqlText) {
    setTimelineIdle();
    updateTokenDisplay(terminalSqlText);
  }

  if (exportGifBtn && historySnapshots.length > 0 && runId) {
    exportableRunId = runId;
    exportGifBtn.disabled = false;
  }

  updateEfficiencyReadout();
  updateLowConfidenceBanner(payload);
  setUiState(UI_MODES.IDLE);
}

function parseStepProgress(statusMsg) {
  if (!statusMsg) return null;
  const m = statusMsg.match(/step\s+(\d+)\/(\d+)/i);
  if (!m) return null;
  const step = parseInt(m[1], 10);
  const total = parseInt(m[2], 10);
  if (!Number.isFinite(step) || !Number.isFinite(total) || total <= 0) return null;
  return {
    label: `Step ${step}/${total}`,
    progressPct: Math.round((step / total) * 100),
  };
}

function runningStatusLabel(statusMsg) {
  const msg = String(statusMsg || '').toLowerCase();
  if (msg.includes('worker claimed')) return 'Worker claimed';
  if (msg.includes('loading model') || msg.includes('loading model/tokenizer')) return 'Loading model and tokenizer';
  if (msg.includes('effective sequence length')) return 'Preparing input';
  if (msg.includes('sql window')) return 'Preparing SQL window';
  if (msg.includes('starting denoising')) return 'Starting denoising';
  if (msg.includes('building gif')) return 'Building GIF';
  return 'Preparing first preview';
}

function firstPreviewSecondary(data = {}) {
  const snapCount = Number(data.snapshot_count);
  if (Number.isFinite(snapCount) && snapCount > 0) return '';

  const remaining = Number(data.first_frame_remaining_seconds);
  if (Number.isFinite(remaining) && remaining > 0) {
    return `First preview in ~${formatCountdown(remaining)}`;
  }

  const elapsed = Number(data.running_elapsed_seconds);
  if (Number.isFinite(elapsed) && elapsed > 0) {
    return `First preview pending • ${formatElapsed(elapsed * 1000)}`;
  }

  const avg = Number(data.avg_first_frame_seconds);
  if (Number.isFinite(avg) && avg > 0) {
    return `First preview usually ~${formatCountdown(avg)}`;
  }

  return 'Preparing first preview';
}

function setQueuedUi(queuePosition, etaSeconds, _etaConfidence, demand = '') {
  setUiState(UI_MODES.QUEUED, {
    queuePosition,
    etaSeconds,
    demand,
  });
}

function updateRunningUi(statusMsg, data = {}) {
  const step = parseStepProgress(statusMsg);
  if (step) {
    setUiState(UI_MODES.RUNNING, { stepLabel: step.label, progressPct: step.progressPct });
    setStatus(`Running • ${step.label}`);
  } else {
    const label = runningStatusLabel(statusMsg);
    const secondary = firstPreviewSecondary(data);
    setUiState(UI_MODES.RUNNING, { stepLabel: label, secondaryLabel: secondary });
    setStatus(`Running • ${label}${secondary ? ` • ${secondary}` : ''}`);
  }
}

async function startRateLimitCooldown(retryAfterSeconds, message) {
  if (rateLimitTimer) {
    clearInterval(rateLimitTimer);
    rateLimitTimer = null;
  }
  const totalMs = (Number.isFinite(retryAfterSeconds) && retryAfterSeconds > 0 ? Math.ceil(retryAfterSeconds) : 5) * 1000;
  const startMs = Date.now();
  setStatus(message || 'Rate limited. Please retry shortly.');
  setUiState(UI_MODES.RATE_LIMITED, { remaining: Math.ceil(totalMs / 1000), progressPct: 100 });

  rateLimitTimer = setInterval(() => {
    const elapsed = Date.now() - startMs;
    const remainingMs = totalMs - elapsed;
    if (remainingMs <= 0) {
      clearInterval(rateLimitTimer);
      rateLimitTimer = null;
      setStatus('Ready.');
      setUiState(UI_MODES.IDLE);
      return;
    }
    const remaining = Math.ceil(remainingMs / 1000);
    const pct = Math.max(0, (remainingMs / totalMs) * 100);
    setUiState(UI_MODES.RATE_LIMITED, { remaining, progressPct: pct });
  }, 250);
}

async function pollRunState(id) {
  if (terminalStateReached) return;

  try {
    const resp = await fetch(`/run/${id}?after=${encodeURIComponent(lastSnapshotCount)}`, { cache: 'no-store' });
    if (!resp.ok) {
      if (resp.status === 429) {
        let bodyJson = null;
        try {
          bodyJson = await resp.json();
        } catch (_ignored) {}
        const retryAfter = parseRetryAfter(resp, bodyJson, 3);
        await startRateLimitCooldown(retryAfter, bodyJson && bodyJson.message ? bodyJson.message : 'Rate limited while polling.');
      }
      return;
    }

    const data = await resp.json();
    const list = data.snapshots || [];

    for (const snap of list) {
      upsertSnapshot(snap);
      // The animator only plays a subset while catching up, but every
      // snapshot's step telemetry must land in the live timeline model.
      mergeLiveTimelineStats(snap);
    }

    if (list.length === 1) {
      enqueueAnimated(list[0]);
    } else if (list.length > 1) {
      enqueueAnimated(list[0]);
      enqueueAnimated(list[list.length - 1]);
    }

    if (Number.isFinite(data.snapshot_count)) {
      lastSnapshotCount = data.snapshot_count;
    } else {
      lastSnapshotCount += list.length;
    }

    if (data.state === 'queued') {
      setQueuedUi(data.queue_position, data.eta_seconds, data.eta_confidence, data.demand);
      pollDelayMs = 350;
    } else if (data.state === 'running') {
      updateRunningUi(data.status || '', data);
      pollDelayMs = data.snapshot_count > 0 ? 250 : 350;
    } else if (data.state === 'stopping') {
      setUiState(UI_MODES.RUNNING, { stepLabel: 'stopping' });
      setStatus('Stopping...');
      pollDelayMs = 300;
    }

    if (data.status && data.status !== lastStatusMsg) {
      lastStatusMsg = data.status;
    }

    if (data.done) {
      stopTransports();
      terminalStateReached = true;
      donePayload = data;
      if (data.sql_only) {
        terminalSqlText = sanitizeFinalSql(data.sql_only);
      } else if (historySnapshots.length > 0) {
        terminalSqlText = sanitizeFinalSql(snapshotText(historySnapshots[historySnapshots.length - 1]));
      }
      replayAllOnceAndFinalize();
    }
  } catch (_err) {
    // polling exception — will retry on next interval
  }
}

function startPollingFallback(id) {
  if (fallbackPolling || terminalStateReached) return;
  fallbackPolling = true;
  if (es) {
    es.close();
    es = null;
  }

  const loop = async () => {
    if (!fallbackPolling || terminalStateReached) return;
    await pollRunState(id);
    if (!fallbackPolling || terminalStateReached) return;
    pollTimer = setTimeout(loop, pollDelayMs);
  };

  loop();
}

function openStream(id, sessionId) {
  if (es) {
    es.close();
    es = null;
  }

  es = new EventSource(`/stream/${id}`);

  es.onerror = () => {
    if (terminalStateReached || sessionId !== runSessionId) return;
    startPollingFallback(id);
  };

  es.addEventListener('snapshot', (ev) => {
    if (terminalStateReached || sessionId !== runSessionId) return;
    const snap = JSON.parse(ev.data);
    upsertSnapshot(snap);
    enqueueAnimated(snap);
    lastSnapshotCount = historySnapshots.length;
  });

  es.addEventListener('status', (ev) => {
    if (terminalStateReached || sessionId !== runSessionId) return;
    const info = JSON.parse(ev.data);
    if (!info || !info.msg) return;

    lastStatusMsg = info.msg;
    if (info.state === 'queued') {
      setQueuedUi(info.queue_position, info.eta_seconds, info.eta_confidence, info.demand);
      return;
    }
    updateRunningUi(info.msg, info);
  });

  es.addEventListener('done', (ev) => {
    if (terminalStateReached || sessionId !== runSessionId) return;
    stopTransports();
    terminalStateReached = true;

    const payload = JSON.parse(ev.data) || {};
    donePayload = payload;
    if (payload.sql_only) {
      terminalSqlText = sanitizeFinalSql(payload.sql_only);
    } else if (historySnapshots.length > 0) {
      terminalSqlText = sanitizeFinalSql(snapshotText(historySnapshots[historySnapshots.length - 1]));
    }
    replayAllOnceAndFinalize();
  });
}

runForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const active = document.activeElement === promptInput ? promptInput : (document.activeElement === contextInput ? contextInput : null);
  applyCharLimits(active);
  const form = new FormData(runForm);
  // Normalise the checkbox to an explicit 1/0 (unchecked boxes are omitted from FormData).
  form.set('early_stop', earlyStopInput && earlyStopInput.checked ? '1' : '0');
  const runSignature = buildRunSignature(form);
  if (replayCachedRunIfAvailable(runSignature)) {
    return;
  }
  pendingRunSignature = runSignature;
  resetRunState();

  renderImmediate('Queueing request...');
  setUiState(UI_MODES.QUEUED, { queuePosition: null, etaSeconds: null });
  setStatus('Submitting run...');

  try {
    const resp = await fetch('/start', { method: 'POST', body: form });
    if (!resp.ok) {
      const bodyText = await resp.text();
      let bodyJson = null;
      try {
        bodyJson = JSON.parse(bodyText);
      } catch (_ignored) {}

      if (resp.status === 429 || (resp.status === 503 && bodyJson && bodyJson.error === 'queue_full')) {
        const retryAfter = parseRetryAfter(resp, bodyJson, resp.status === 503 ? 8 : 5);
        const msg = bodyJson && bodyJson.message ? bodyJson.message : 'Please retry shortly.';
        pendingRunSignature = '';
        await startRateLimitCooldown(retryAfter, msg);
        return;
      }

      const msg = bodyJson && bodyJson.message ? bodyJson.message : bodyText;
      pendingRunSignature = '';
      setStatus(`Error: ${msg}`);
      setUiState(UI_MODES.ERROR);
      setTimeout(() => setUiState(UI_MODES.IDLE), 800);
      return;
    }

    const payload = await resp.json();
    runId = payload.run_id;
    if (payload.cache_hit) {
      setStatus('Replaying cached result...');
      setUiState(UI_MODES.RUNNING, { stepLabel: 'cached replay' });
      await pollRunState(runId);
      return;
    }
    setQueuedUi(payload.queue_position, payload.eta_seconds, payload.eta_confidence, payload.demand);
    openStream(runId, runSessionId);
  } catch (err) {
    pendingRunSignature = '';
    setStatus(`Error: ${err}`);
    setUiState(UI_MODES.ERROR);
    setTimeout(() => setUiState(UI_MODES.IDLE), 800);
  }
});

const engineSelect = document.getElementById('engine');
const engineHint = document.getElementById('engineHint');
const ENGINE_HINTS = {
  diffusion: 'Fills the whole SQL window in parallel over a few denoising steps.',
  qwen: 'Writes the SQL one token per forward pass.',
  qwen_dflash: 'A small diffusion model drafts blocks of tokens; Qwen checks each block in one pass. Same output as Qwen alone.',
};
function syncEngine() {
  const engine = engineSelect ? engineSelect.value : 'diffusion';
  runForm.dataset.engine = engine;
  if (engineHint) engineHint.textContent = ENGINE_HINTS[engine] || '';
  try { localStorage.setItem('engine', engine); } catch (_) { /* storage unavailable */ }
}
if (engineSelect) {
  try {
    const saved = localStorage.getItem('engine');
    if (saved && Array.from(engineSelect.options).some((o) => o.value === saved)) engineSelect.value = saved;
  } catch (_) { /* storage unavailable */ }
  engineSelect.addEventListener('change', () => {
    syncEngine();
    if (engineSelect.value === 'qwen_dflash') setTlView('drafts');
  });
  syncEngine();
}

snapSlider.addEventListener('input', () => {
  if (!timelineData) return;
  const step = parseInt(snapSlider.value, 10);
  const { snap } = snapshotForStep(step);
  if (!snap) return;

  if (terminalSqlText && step >= timelineData.used) {
    updateTokenDisplay(terminalSqlText);
    stepBox.textContent = stepLabel(snap);
  } else {
    applySnapshotImmediate(snap);
  }

  updateTimelinePlayhead(step);
});

// --- Heatmap view wiring ------------------------------------------------------
[tlTabCurves, tlTabHeat, tlTabDrafts].forEach((btn) => {
  if (btn) btn.addEventListener('click', () => setTlView(btn.dataset.tlview));
});
applyTlView();

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

// Hovering a heatmap cell explains it in the readout: which token, its
// confidence at that step, and when it locked in. Scrubbing restores the
// step/gate/mean readout via updateTimelinePlayhead.
function describeHeatCell(ev) {
  if (!timeline || timeline.dataset.view !== 'heat') return;
  if (!timelineData || !timelineReadout) return;
  const grid = heatGridFor(timelineData);
  if (!grid) return;
  const lay = timelineData._heatLayout;
  if (!lay) return;
  const rect = timelineHeat.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const x = ev.clientX - rect.left;
  const y = ev.clientY - rect.top;
  const pos = Math.max(0, Math.min(lay.tokens - 1, Math.floor((x - lay.gridX0) / lay.colW)));
  const step = Math.max(1, Math.min(lay.used, Math.floor((y - lay.gridY0) / lay.rowH) + 1));

  const rawTok = timelineData.windowTokens ? String(timelineData.windowTokens[pos] || '').trim() : '';
  const tokLabel = rawTok ? `»${rawTok}«` : `pos ${pos}`;
  const lockStep = grid.committedAt[pos];
  let stateLabel;
  if (lockStep != null && step >= lockStep) {
    stateLabel = step === lockStep ? `locks @ step ${lockStep}` : `locked @ step ${lockStep}`;
  } else {
    // nearest recorded step at or before the hovered row
    let p = null;
    for (let s = step; s >= 1; s -= 1) {
      const col = grid.colByStep.get(s);
      if (col) { p = col.maskP.has(pos) ? col.maskP.get(pos) : null; break; }
    }
    stateLabel = p != null ? `masked · ${Math.round(p * 100)}%` : 'masked';
  }
  timelineReadout.innerHTML =
    `<span class="ro-step">Step ${step}</span> · ${escapeHtml(tokLabel)} · ${stateLabel}`;
}

// In heat view steps run top-to-bottom, so the native horizontal seek of the
// range input would fight the visual: clicking row 3 must select step 3, not
// whatever the click's x-position maps to. Take over pointer seeking and map
// the y-coordinate instead; keyboard arrows keep working natively.
let heatScrubPointer = null;

function heatPointerScrub(ev) {
  if (!timelineData || !timelineData._heatLayout) return;
  const lay = timelineData._heatLayout;
  const rect = timelineHeat.getBoundingClientRect();
  if (!rect.height) return;
  const y = ev.clientY - rect.top;
  const step = Math.max(1, Math.min(lay.used, Math.floor((y - lay.gridY0) / lay.rowH) + 1));
  if (String(step) !== snapSlider.value) {
    snapSlider.value = String(step);
    snapSlider.dispatchEvent(new Event('input', { bubbles: true }));
  }
}

if (snapSlider && timelineHeat) {
  snapSlider.addEventListener('pointerdown', (ev) => {
    if (!timeline || timeline.dataset.view !== 'heat' || snapSlider.disabled) return;
    ev.preventDefault();
    heatScrubPointer = ev.pointerId;
    try { snapSlider.setPointerCapture(ev.pointerId); } catch (e) { /* no-op */ }
    snapSlider.focus();
    heatPointerScrub(ev);
  });
  snapSlider.addEventListener('pointermove', (ev) => {
    if (heatScrubPointer !== ev.pointerId) return;
    heatPointerScrub(ev);
  });
  const endHeatScrub = (ev) => {
    if (heatScrubPointer !== ev.pointerId) return;
    heatScrubPointer = null;
    try { snapSlider.releasePointerCapture(ev.pointerId); } catch (e) { /* no-op */ }
  };
  snapSlider.addEventListener('pointerup', endHeatScrub);
  snapSlider.addEventListener('pointercancel', endHeatScrub);
}

if (timelinePlot) {
  timelinePlot.addEventListener('mousemove', describeHeatCell);
  timelinePlot.addEventListener('mouseleave', () => {
    if (!timelineData || !snapSlider) return;
    if (timeline && timeline.dataset.view !== 'heat') return;
    updateTimelinePlayhead(parseInt(snapSlider.value, 10) || timelineData.used);
  });
  // The plot height animates when switching views; repaint once it settles
  // (row height — and with it the label gutter — depends on the final height).
  timelinePlot.addEventListener('transitionend', (ev) => {
    if (ev.propertyName !== 'height') return;
    if (timeline && timeline.dataset.view === 'heat' && timelineData) {
      renderHeatTimeline(timelineData);
      syncScrubberToView();
    }
  });
}

window.addEventListener('resize', () => {
  if (timeline && timeline.dataset.view === 'heat' && timelineData) {
    requestAnimationFrame(() => {
      renderHeatTimeline(timelineData);
      syncScrubberToView();
    });
  }
});

function guessType(value) {
  if (/^[\d]+$/.test(value)) return 'INT';
  if (/^[\d\.]+$/.test(value) && value.includes('.')) return 'FLOAT';
  return 'TEXT';
}

function processCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  if (!lines.length) return;

  const headers = lines[0].split(',');
  let dataRow = null;
  for (let i = 1; i < lines.length; i += 1) {
    if (lines[i].trim()) {
      dataRow = lines[i].split(',');
      break;
    }
  }
  if (!dataRow) dataRow = headers.map(() => '');

  const types = dataRow.map(guessType);
  const colDefs = headers.map((h, i) => `  ${h} ${types[i] || 'TEXT'}`).join(',\n');
  const createStmt = `CREATE TABLE table_name (\n${colDefs}\n);`;
  if (contextInput) {
    contextInput.value = createStmt;
    applyCharLimits(contextInput);
  }
  if (csvUploadStatus) {
    csvUploadStatus.textContent = `${headers.length} col${headers.length === 1 ? '' : 's'} imported`;
  }
}

// Slider live-value display
function bindSlider(inputId, displayId, fmt) {
  const input = document.getElementById(inputId);
  const display = document.getElementById(displayId);
  if (!input || !display) return;
  const update = () => { display.textContent = fmt ? fmt(input.value) : input.value; };
  update();
  input.addEventListener('input', update);
}

bindSlider('steps',   'stepsVal',  null);
bindSlider('sql_len', 'sqlLenVal', null);
bindSlider('top_k',   'topKVal',   null);
bindSlider('top_p',   'topPVal',   (v) => parseFloat(v).toFixed(2));

const promptCount = document.getElementById('promptCount');
const contextCount = document.getElementById('contextCount');

function computeCharHeuristicLimits() {
  const maxLen = Math.max(8, parseInt(maxLenInput && maxLenInput.value ? maxLenInput.value : '512', 10) || 512);
  const sqlLen = Math.max(1, parseInt(sqlLenInput && sqlLenInput.value ? sqlLenInput.value : '64', 10) || 64);
  const effectiveSqlReserve = Math.max(sqlLen, 16);
  const textTokenBudget = Math.max(32, maxLen - effectiveSqlReserve - STRUCTURE_TOKEN_RESERVE);
  const combinedCharBudget = Math.floor(textTokenBudget * CHARS_PER_TOKEN_EST);
  const promptCharCap = Math.max(120, Math.floor(combinedCharBudget * PROMPT_BUDGET_RATIO));
  const contextCharCap = Math.max(240, combinedCharBudget - promptCharCap);
  return { promptCharCap, contextCharCap, combinedCharBudget };
}

function truncateFieldTail(field, targetLen) {
  if (!field) return;
  const safeTarget = Math.max(0, targetLen);
  const oldVal = field.value || '';
  if (oldVal.length <= safeTarget) return;
  const selectionStart = typeof field.selectionStart === 'number' ? field.selectionStart : oldVal.length;
  const selectionEnd = typeof field.selectionEnd === 'number' ? field.selectionEnd : oldVal.length;
  const nextVal = oldVal.slice(0, safeTarget);
  field.value = nextVal;
  const nextStart = Math.min(selectionStart, nextVal.length);
  const nextEnd = Math.min(selectionEnd, nextVal.length);
  try {
    field.setSelectionRange(nextStart, nextEnd);
  } catch (_ignored) {}
}

function enforceCombinedBudget(activeField, limits) {
  if (!promptInput || !contextInput) return;
  const overflow = (promptInput.value.length + contextInput.value.length) - limits.combinedCharBudget;
  if (overflow <= 0) return;
  if (activeField === promptInput) {
    truncateFieldTail(promptInput, promptInput.value.length - overflow);
    return;
  }
  if (activeField === contextInput) {
    truncateFieldTail(contextInput, contextInput.value.length - overflow);
    return;
  }
  // Non-input caller (e.g. slider change): trim context first, then prompt.
  const cutContext = Math.min(overflow, contextInput.value.length);
  truncateFieldTail(contextInput, contextInput.value.length - cutContext);
  const remaining = (promptInput.value.length + contextInput.value.length) - limits.combinedCharBudget;
  if (remaining > 0) {
    truncateFieldTail(promptInput, promptInput.value.length - remaining);
  }
}

function updateCharCounters(limits) {
  if (promptInput && promptCount) {
    const len = promptInput.value.length;
    promptCount.textContent = `${len} / ${limits.promptCharCap}`;
    promptCount.className = 'char-count' +
      (len >= limits.promptCharCap ? ' at-limit' : len >= limits.promptCharCap * 0.85 ? ' near-limit' : '');
  }
  if (contextInput && contextCount) {
    const len = contextInput.value.length;
    contextCount.textContent = `${len} / ${limits.contextCharCap}`;
    contextCount.className = 'char-count' +
      (len >= limits.contextCharCap ? ' at-limit' : len >= limits.contextCharCap * 0.85 ? ' near-limit' : '');
  }
}

function applyCharLimits(activeField = null) {
  if (!promptInput || !contextInput) return;
  const limits = computeCharHeuristicLimits();
  if (activeField === promptInput) {
    truncateFieldTail(promptInput, limits.promptCharCap);
  } else if (activeField === contextInput) {
    truncateFieldTail(contextInput, limits.contextCharCap);
  } else {
    truncateFieldTail(promptInput, limits.promptCharCap);
    truncateFieldTail(contextInput, limits.contextCharCap);
  }
  enforceCombinedBudget(activeField, limits);
  updateCharCounters(limits);
}

if (promptInput) {
  promptInput.addEventListener('input', () => {
    applyCharLimits(promptInput);
  });
}
if (contextInput) {
  contextInput.addEventListener('input', () => {
    applyCharLimits(contextInput);
  });
}
if (sqlLenInput) {
  sqlLenInput.addEventListener('input', () => {
    const active = document.activeElement === promptInput ? promptInput : (document.activeElement === contextInput ? contextInput : null);
    applyCharLimits(active);
  });
}

applyCharLimits();

if (csvInput) csvInput.addEventListener('change', (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  if (csvUploadStatus) csvUploadStatus.textContent = file.name;
  const reader = new FileReader();
  reader.onload = (e) => processCSV(e.target.result);
  reader.readAsText(file);
});

function activateView(viewName) {
  viewTabs.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === viewName);
  });
  inferencePanel.classList.toggle('active', viewName === 'inference');
  infoPanel.classList.toggle('active', viewName === 'info');
}

viewTabs.forEach((btn) => {
  btn.addEventListener('click', () => {
    activateView(btn.dataset.view);
  });
});

function closeIntroModal() {
  introModal.classList.remove('visible');
  sessionStorage.setItem('diffusion_intro_seen', '1');
}

if (introDismiss) introDismiss.addEventListener('click', closeIntroModal);
if (introStart) {
  introStart.addEventListener('click', () => {
    activateView('inference');
    closeIntroModal();
  });
}

if (introModal && !sessionStorage.getItem('diffusion_intro_seen')) {
  introModal.classList.add('visible');
}

if (exportGifBtn) {
  exportGifBtn.addEventListener('click', async () => {
    if (exportGifBtn.disabled) return;
    const label = exportGifBtn.innerHTML;
    exportGifBtn.disabled = true;
    exportGifBtn.textContent = 'Building GIF...';
    const resetLabel = () => {
      exportGifBtn.innerHTML = label;
      exportGifBtn.disabled = false;
    };
    try {
      const size = exportGifInBrowser();
      setStatus(`GIF ready (${Math.max(1, Math.round(size / 1024))} KB). If the download did not start, use the Download ready link.`);
      setTimeout(resetLabel, 1200);
    } catch (err) {
      exportGifBtn.textContent = 'Export failed';
      setStatus(err && err.message ? err.message : 'GIF export failed.');
      setTimeout(() => { exportGifBtn.innerHTML = label; }, 1600);
      exportGifBtn.disabled = false;
    }
  });
}

fitLiveFont();
setUiState(UI_MODES.IDLE);
setStatus('Ready.');
renderImmediate('Ready for generation. Submit a prompt to start.');

// --- Info tips (ⓘ) ----------------------------------------------------------
// Hover on desktop, tap-to-pin on touch, focusable for keyboard. The popover is
// position:fixed and placed in JS so it never clips against the card's
// overflow:hidden and always stays inside the viewport on any screen size.
(function initInfoTips() {
  const tips = Array.from(document.querySelectorAll('.info-tip'));
  if (!tips.length) return;
  let pinned = null;

  function place(btn, pop) {
    const b = btn.getBoundingClientRect();
    const r = pop.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const M = 8;
    const spaceBelow = vh - b.bottom;
    const dir = (spaceBelow < r.height + 16 && b.top > spaceBelow) ? 'up' : 'down';
    const top = dir === 'down' ? b.bottom + 10 : b.top - 10 - r.height;
    let left = b.left + b.width / 2 - r.width / 2;
    left = Math.max(M, Math.min(left, vw - M - r.width));
    pop.dataset.dir = dir;
    pop.style.top = `${Math.round(top)}px`;
    pop.style.left = `${Math.round(left)}px`;
    const center = b.left + b.width / 2 - left;
    const arrowX = Math.max(12, Math.min(center, r.width - 12));
    pop.style.setProperty('--arrow-x', `${Math.round(arrowX - 7)}px`);
  }

  function open(tip) {
    const btn = tip.querySelector('.info-btn');
    const pop = tip.querySelector('.info-pop');
    if (!btn || !pop) return;
    place(btn, pop);
    pop.setAttribute('data-show', '');
    btn.setAttribute('aria-expanded', 'true');
  }

  function close(tip) {
    const btn = tip.querySelector('.info-btn');
    const pop = tip.querySelector('.info-pop');
    if (pop) pop.removeAttribute('data-show');
    if (btn) btn.setAttribute('aria-expanded', 'false');
    if (pinned === tip) pinned = null;
  }

  function closeAll() {
    tips.forEach(close);
    pinned = null;
  }

  tips.forEach((tip) => {
    const btn = tip.querySelector('.info-btn');
    if (!btn) return;
    tip.addEventListener('mouseenter', () => { if (!pinned) open(tip); });
    tip.addEventListener('mouseleave', () => { if (pinned !== tip) close(tip); });
    btn.addEventListener('focus', () => { if (!pinned) open(tip); });
    btn.addEventListener('blur', () => { if (pinned !== tip) close(tip); });
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      if (pinned === tip) { close(tip); return; }
      closeAll();
      pinned = tip;
      open(tip);
    });
  });

  document.addEventListener('click', (ev) => {
    if (pinned && !ev.target.closest('.info-tip')) closeAll();
  });
  document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') closeAll(); });
  window.addEventListener('scroll', () => { if (pinned) closeAll(); }, true);
  window.addEventListener('resize', () => { if (pinned) closeAll(); });
})();

(function initPresets() {
  const strip = document.getElementById('presetStrip');
  if (!strip || !promptInput || !contextInput) return;
  const chips = Array.from(strip.querySelectorAll('.preset-chip'));
  const syncActive = () => {
    const pNow = promptInput.value.trim();
    const cNow = contextInput.value.trim();
    chips.forEach((btn) => {
      const match = (btn.dataset.prompt || '').trim() === pNow && (btn.dataset.context || '').trim() === cNow;
      btn.classList.toggle('active', match);
    });
  };
  chips.forEach((btn) => {
    btn.addEventListener('click', () => {
      promptInput.value = btn.dataset.prompt || '';
      contextInput.value = btn.dataset.context || '';
      promptInput.dispatchEvent(new Event('input', { bubbles: true }));
      contextInput.dispatchEvent(new Event('input', { bubbles: true }));
      clearLowConfidenceBanner();
      syncActive();
    });
  });
  promptInput.addEventListener('input', syncActive);
  contextInput.addEventListener('input', syncActive);
})();
