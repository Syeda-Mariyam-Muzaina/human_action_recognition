// ─── State ─────────────────────────────────────────────────
let apiUrl = localStorage.getItem('apiUrl') || 'http://localhost:8000';
let events = [];
let stats = { total: 0, conf_sum: 0, high: 0, walking: 0, sitting: 0, standing: 0 };
let currentRiskFilter = 'ALL';

// ─── Navigation ─────────────────────────────────────────────
function showPage(name, sideNavEl, topNavId) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.getElementById('page-' + name)?.classList.add('active');
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  if (sideNavEl) sideNavEl.classList.add('active');
  else {
    // Find matching nav item
    document.querySelectorAll('.nav-item').forEach(n => {
      if (n.getAttribute('onclick')?.includes("'" + name + "'")) n.classList.add('active');
    });
  }
  document.querySelectorAll('.topbar-link').forEach(b => b.classList.remove('active'));
  const tbId = topNavId || name;
  document.getElementById('tb-' + tbId)?.classList.add('active');

  if (name === 'eventlogs') renderFullLogs();
  if (name === 'playback') renderPlaybackEvents();
}

// ─── Upload & Drag/Drop ─────────────────────────────────────
const dropZone = document.getElementById('upload-zone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('video/')) analyzeVideo(file);
});

function handleUpload(e) {
  const file = e.target.files[0];
  if (file) analyzeVideo(file);
}

async function analyzeVideo(file) {
  // Show video preview
  const url = URL.createObjectURL(file);
  const vid = document.getElementById('preview-video');
  vid.src = url; vid.classList.add('show');

  // Show loading
  document.getElementById('result-empty').style.display = 'none';
  document.getElementById('result-content').classList.remove('show');
  document.getElementById('loading-overlay').classList.add('show');

  const formData = new FormData();
  formData.append('file', file);

  try {
    const apiBase = document.getElementById('api-url')?.value || apiUrl;
    const res = await fetch(`${apiBase}/predict`, { method: 'POST', body: formData });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    showResult(data);
  } catch (err) {
    // Demo mode for UI preview
    const demoClasses = ['sitting', 'standing', 'walking'];
    const action = demoClasses[Math.floor(Math.random() * 3)];
    const conf = Math.floor(Math.random() * 25 + 70);
    const demo = {
      action, confidence: conf,
      all_scores: { sitting: action==='sitting'?conf:Math.floor(Math.random()*20), standing: action==='standing'?conf:Math.floor(Math.random()*20), walking: action==='walking'?conf:Math.floor(Math.random()*20) },
      frames_analyzed: 20, video_duration: (Math.random()*10+2).toFixed(1),
      risk_level: conf > 88 ? 'HIGH' : conf > 75 ? 'MEDIUM' : 'NORMAL',
      filename: file.name, timestamp: new Date().toLocaleTimeString(),
      _demo: true
    };
    showResult(demo);
  } finally {
    document.getElementById('loading-overlay').classList.remove('show');
  }
}

function showResult(data) {
  document.getElementById('result-content').classList.add('show');
  const action = data.action || 'unknown';
  const conf = data.confidence || 0;
  const risk = data.risk_level || 'NORMAL';

  const label = document.getElementById('result-action-label');
  label.textContent = action.toUpperCase();
  label.className = 'result-action action-' + action.toLowerCase();

  document.getElementById('conf-pct').textContent = conf + '%';
  setTimeout(() => { document.getElementById('conf-fill').style.width = conf + '%'; }, 50);

  const riskBadge = document.getElementById('result-risk-badge');
  riskBadge.textContent = ''; riskBadge.className = 'risk-badge risk-' + risk;
  const dot = document.createElement('div'); dot.className = 'risk-dot';
  riskBadge.appendChild(dot); riskBadge.appendChild(document.createTextNode(risk));

  // Scores grid
  const sg = document.getElementById('scores-grid'); sg.innerHTML = '';
  if (data.all_scores) {
    Object.entries(data.all_scores).forEach(([k, v]) => {
      sg.innerHTML += `<div class="score-item"><div class="score-item-label">${k}</div><div class="score-item-val">${v}%</div></div>`;
    });
  }

  // Meta
  document.getElementById('result-meta').innerHTML = `
    <div class="meta-chip">⚡ ${data.frames_analyzed} frames</div>
    <div class="meta-chip">⏱ ${data.video_duration}s</div>
    <div class="meta-chip">📂 ${(data.filename||'').substring(0,20)}</div>
    ${data._demo ? '<div class="meta-chip" style="color:#f59e0b">⚠ Demo mode (no backend)</div>' : ''}
  `;

  // Log event
  const ev = { time: data.timestamp || new Date().toLocaleTimeString(), file: data.filename || 'upload', action, confidence: conf, risk };
  events.unshift(ev);

  // Update stats
  stats.total++;
  stats.conf_sum += conf;
  if (risk === 'HIGH') stats.high++;
  if (action in stats) stats[action]++;

  updateStats();
  renderEventLog();
  updateFreqBars();

  // Anomaly
  if (risk === 'HIGH') {
    document.getElementById('anomaly-status').innerHTML = `
      <div style="font-weight:600;color:var(--critical);margin-bottom:4px;">⚠ High Risk Activity Detected</div>
      <div style="font-size:12px;color:var(--text-muted);">Action: ${action.toUpperCase()} | Confidence: ${conf}% | File: ${data.filename}</div>
    `;
    document.getElementById('anomaly-status').style.cssText = 'background:var(--critical-bg);border:1px solid #fecaca;border-radius:var(--radius-sm);padding:14px;border-left:4px solid var(--critical);';
  }
}

function updateStats() {
  document.getElementById('stat-total').textContent = stats.total;
  document.getElementById('stat-conf').textContent = stats.total ? Math.round(stats.conf_sum / stats.total) + '%' : '—';
  document.getElementById('stat-high').textContent = stats.high;
}

function updateFreqBars() {
  const max = Math.max(stats.walking, stats.sitting, stats.standing, 1);
  const h = (v) => Math.max(8, (v / max) * 90) + 'px';
  document.getElementById('bar-walking').style.height = h(stats.walking);
  document.getElementById('bar-sitting').style.height = h(stats.sitting);
  document.getElementById('bar-standing').style.height = h(stats.standing);
}

function renderEventLog() {
  const tbody = document.getElementById('event-log-body');
  const dash = document.getElementById('dashboard-log-body');
  if (!events.length) { tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:28px;">No events yet.</td></tr>'; return; }
  const rows = events.map(e => `
    <tr>
      <td class="td-time">${e.time}</td>
      <td style="font-family:var(--font-mono);font-size:12px;">ATM-0492-B</td>
      <td class="td-action">${e.action}</td>
      <td style="font-family:var(--font-mono);">${e.confidence}%</td>
      <td><span class="risk-badge risk-${e.risk}"><div class="risk-dot"></div>${e.risk}</span></td>
    </tr>`).join('');
  tbody.innerHTML = rows;
  dash.innerHTML = rows;
  document.getElementById('event-count').textContent = events.length + ' event' + (events.length !== 1 ? 's' : '');
}

function renderFullLogs(filter) {
  const f = filter || currentRiskFilter;
  const tbody = document.getElementById('full-log-body');
  let filtered = f === 'ALL' ? events : events.filter(e => e.risk === f);
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:28px;">No events match this filter.</td></tr>';
    document.getElementById('logs-range').textContent = 'No matching events';
    return;
  }
  document.getElementById('logs-range').textContent = `Displaying ${filtered.length} of ${events.length} incidents`;
  tbody.innerHTML = filtered.map(e => `
    <tr>
      <td class="td-time">${e.time}</td>
      <td style="font-family:var(--font-mono);font-size:12px;">ATM-0492-B<br><span style="color:var(--text-muted);font-size:10px;">MAIN LOBBY</span></td>
      <td><span class="risk-badge risk-${e.risk}"><div class="risk-dot"></div>${e.risk}</span></td>
      <td class="td-action">${e.action}</td>
      <td style="font-family:var(--font-mono);">${e.confidence}%</td>
    </tr>`).join('');
}

function filterRisk(risk, btn) {
  currentRiskFilter = risk;
  document.querySelectorAll('#page-eventlogs .filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderFullLogs(risk);
}

function filterEvents() {
  // Basic search filter on event log table
  const q = document.getElementById('searchInput').value.toLowerCase();
  document.querySelectorAll('#event-log-body tr, #dashboard-log-body tr').forEach(row => {
    row.style.display = row.textContent.toLowerCase().includes(q) ? '' : 'none';
  });
}

function renderPlaybackEvents() {
  const wrap = document.getElementById('playback-events');
  if (!events.length) { wrap.innerHTML = '<div style="text-align:center;color:var(--text-muted);font-size:13px;padding:20px;">Analyze a video to see event intelligence.</div>'; return; }
  wrap.innerHTML = events.slice(0, 6).map((e, i) => `
    <div style="background:${e.risk === 'HIGH' ? 'var(--critical-bg)' : e.risk === 'MEDIUM' ? 'var(--elevated-bg)' : 'var(--nominal-bg)'};border:1px solid ${e.risk === 'HIGH' ? '#fecaca' : e.risk === 'MEDIUM' ? '#fde68a' : '#a7f3d0'};border-radius:var(--radius-sm);padding:14px;border-left:3px solid ${e.risk === 'HIGH' ? 'var(--critical)' : e.risk === 'MEDIUM' ? 'var(--elevated)' : 'var(--nominal)'};">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <span style="font-size:12px;font-family:var(--font-mono);font-weight:700;">${e.time}</span>
        <span class="risk-badge risk-${e.risk}" style="font-size:9px;"><div class="risk-dot"></div>${e.risk}</span>
      </div>
      <div style="font-weight:600;font-size:13px;text-transform:capitalize;">${e.action} Detected</div>
      <div style="font-size:11px;color:var(--text-muted);">Confidence: ${e.confidence}% • ${e.file}</div>
    </div>`).join('');
}

function loadPlayback(e) {
  const file = e.target.files[0];
  if (!file) return;
  const vid = document.getElementById('playback-video');
  vid.src = URL.createObjectURL(file);
  vid.style.display = 'block';
  document.getElementById('playback-placeholder').style.display = 'none';
  document.getElementById('playback-ts').textContent = new Date().toLocaleString();
}

function toggleFilter(btn) {
  btn.classList.toggle('active');
}

async function checkHealth() {
  const el = document.getElementById('health-status');
  el.textContent = 'Checking…'; el.style.color = 'var(--text-muted)';
  try {
    const res = await fetch(`${document.getElementById('api-url').value}/health`);
    const data = await res.json();
    el.textContent = '● Online — ' + (data.model || 'OK'); el.style.color = 'var(--nominal)';
  } catch {
    el.textContent = '● Offline (start uvicorn)'; el.style.color = 'var(--critical)';
  }
}

function saveApiUrl() {
  apiUrl = document.getElementById('api-url').value;
  localStorage.setItem('apiUrl', apiUrl);
  alert('API URL saved: ' + apiUrl);
}

function generateReport() {
  if (!events.length) { alert('No events to report yet. Analyze a video first!'); return; }
  const lines = ['VIGILANT SENTINEL AI — HAR REPORT', '=' .repeat(40),
    `Generated: ${new Date().toLocaleString()}`, `Total Events: ${events.length}`,
    `High Risk: ${stats.high}`, '', 'EVENTS:', '-'.repeat(40),
    ...events.map(e => `${e.time} | ${e.action.toUpperCase()} | ${e.confidence}% | ${e.risk} | ${e.file}`)
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'har_report_' + Date.now() + '.txt'; a.click();
}

// Init
document.getElementById('api-url').value = apiUrl;