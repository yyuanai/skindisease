/* ===== DermAI — app.js ===== */
/* Loads model.json + weights.bin + metadata.json via TensorFlow.js */

'use strict';

// ─── State ───────────────────────────────────────────────────────────────────
let model = null;
let classLabels = [];
let modelInputSize = [224, 224]; // default; overridden by metadata
let currentPage = 'home';
let cameraStream = null;
let facingMode = 'environment';
let scanHistory = JSON.parse(localStorage.getItem('dermai_history') || '[]');
let lastResultData = null;
let totalScans = parseInt(localStorage.getItem('dermai_total_scans') || '0');

// ─── Paths (place model.json, metadata.json, weights.bin in same folder) ─────
const MODEL_URL      = './model.json';
const METADATA_URL   = './metadata.json';

// ─── Init ─────────────────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  updateClock();
  setInterval(updateClock, 30000);
  renderHistory();
  updateStats();

  // Splash → app
  setTimeout(() => {
    const splash = document.getElementById('splash');
    const app    = document.getElementById('app');
    splash.classList.add('fade-out');
    setTimeout(() => {
      splash.style.display = 'none';
      app.classList.remove('hidden');
      loadModel();
    }, 600);
  }, 2400);
});

// ─── Clock ────────────────────────────────────────────────────────────────────
function updateClock() {
  const now = new Date();
  document.getElementById('statusTime').textContent =
    now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

// ─── Model Loading ────────────────────────────────────────────────────────────
async function loadModel() {
  setModelStatus('loading', 'Loading AI Model', 'Fetching metadata…');

  try {
    // 1. Load metadata (class labels + optional input size)
    const metaRes = await fetch(METADATA_URL);
    if (!metaRes.ok) throw new Error(`metadata.json fetch failed: ${metaRes.status}`);
    const meta = await metaRes.json();

    // Support various metadata shapes (Teachable Machine, custom, etc.)
    classLabels = meta.labels || meta.classes || meta.classLabels || [];
    if (meta.imageSize)        modelInputSize = [meta.imageSize, meta.imageSize];
    if (meta.inputShape)       modelInputSize = [meta.inputShape[1], meta.inputShape[2]];
    if (meta.input_shape)      modelInputSize = [meta.input_shape[1], meta.input_shape[2]];

    if (!classLabels.length) throw new Error('No class labels found in metadata.json');

    document.getElementById('classCount').textContent = classLabels.length;
    setModelStatus('loading', 'Loading AI Model', `Found ${classLabels.length} skin conditions — loading weights…`);

    // 2. Load TF.js model (model.json references weights.bin automatically)
    model = await tf.loadLayersModel(MODEL_URL);

    // 3. Warm-up pass to avoid cold-start lag on first prediction
    const warmup = tf.zeros([1, modelInputSize[0], modelInputSize[1], 3]);
    const warmRes = model.predict(warmup);
    tf.dispose([warmup, warmRes]);

    setModelStatus('ready', 'Model Ready', `${classLabels.length} conditions · ${modelInputSize[0]}×${modelInputSize[1]} input`);
  } catch (err) {
    console.error('[DermAI] Model load error:', err);
    setModelStatus('error', 'Model Failed to Load', err.message || 'Check console for details');
  }
}

function setModelStatus(state, label, sub) {
  const card  = document.getElementById('modelStatusCard');
  const icon  = document.getElementById('modelStatusIcon');
  const lbl   = document.getElementById('modelStatusLabel');
  const subEl = document.getElementById('modelStatusSub');

  icon.className = `model-status-icon ${state}`;
  lbl.textContent = label;
  subEl.textContent = sub;

  const iconSVGs = {
    loading: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a9 9 0 11-6.219-8.56"/></svg>`,
    ready:   `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg>`,
    error:   `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
  };
  icon.innerHTML = iconSVGs[state] || iconSVGs.loading;
}

// ─── Navigation ───────────────────────────────────────────────────────────────
function navigateTo(page) {
  if (currentPage === page) return;

  // Stop camera if leaving camera page
  if (currentPage === 'camera' && page !== 'camera') stopCamera();

  document.getElementById(`page-${currentPage}`).classList.remove('active');
  document.getElementById(`nav-${currentPage}`)?.classList.remove('active');

  currentPage = page;

  document.getElementById(`page-${page}`).classList.add('active');
  document.getElementById(`nav-${page}`)?.classList.add('active');

  if (page === 'camera') startCamera();
  if (page === 'history') renderHistory();
}

// ─── Camera ───────────────────────────────────────────────────────────────────
async function startCamera() {
  const video    = document.getElementById('cameraVideo');
  const errCard  = document.getElementById('cameraPermError');
  errCard.classList.add('hidden');
  video.classList.remove('hidden');

  try {
    if (cameraStream) stopCamera();
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 1280 } },
      audio: false,
    });
    video.srcObject = cameraStream;
  } catch (err) {
    console.error('[DermAI] Camera error:', err);
    video.classList.add('hidden');
    errCard.classList.remove('hidden');
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(t => t.stop());
    cameraStream = null;
  }
  const video = document.getElementById('cameraVideo');
  video.srcObject = null;
}

function switchCamera() {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  if (cameraStream) startCamera();
}

async function captureAndPredict() {
  if (!model) return alert('Model is still loading. Please wait.');
  const video  = document.getElementById('cameraVideo');
  const canvas = document.getElementById('cameraCanvas');
  canvas.width  = video.videoWidth  || 224;
  canvas.height = video.videoHeight || 224;
  canvas.getContext('2d').drawImage(video, 0, 0);

  const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
  await runPrediction(dataUrl);
}

// ─── Upload ───────────────────────────────────────────────────────────────────
function handleFileUpload(event) {
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    const url = e.target.result;
    document.getElementById('previewImg').src = url;
    document.getElementById('uploadZone').classList.add('hidden');
    document.getElementById('uploadPreview').classList.remove('hidden');
  };
  reader.readAsDataURL(file);
}

function clearUpload() {
  document.getElementById('previewImg').src = '';
  document.getElementById('fileInput').value = '';
  document.getElementById('uploadPreview').classList.add('hidden');
  document.getElementById('uploadZone').classList.remove('hidden');
}

async function analyzeUpload() {
  if (!model) return alert('Model is still loading. Please wait.');
  const img = document.getElementById('previewImg');
  if (!img.src) return;
  await runPrediction(img.src);
}

// ─── Prediction Pipeline ──────────────────────────────────────────────────────
async function runPrediction(imageDataUrl) {
  showAnalyzing('Preprocessing image…');

  try {
    // Load image into an HTMLImageElement for TF
    const img = await loadImageElement(imageDataUrl);
    updateAnalyzing('Running neural network…');

    const predictions = await predict(img);
    updateAnalyzing('Ranking results…');

    await sleep(300); // brief UX pause
    hideAnalyzing();

    showResult(imageDataUrl, predictions);
  } catch (err) {
    hideAnalyzing();
    console.error('[DermAI] Prediction error:', err);
    alert(`Prediction failed: ${err.message}`);
  }
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload  = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

async function predict(imgEl) {
  return tf.tidy(() => {
    // Preprocess: resize → [0,1] or [-1,1] normalisation
    const tensor = tf.browser.fromPixels(imgEl)
      .resizeBilinear(modelInputSize)
      .toFloat()
      .div(tf.scalar(255))        // scale to [0, 1]
      .expandDims(0);             // add batch dim → [1, H, W, 3]

    const rawOutput = model.predict(tensor);
    const probabilities = rawOutput.dataSync(); // Float32Array

    // Build sorted predictions array
    const preds = classLabels.map((label, i) => ({
      label: formatLabel(label),
      probability: probabilities[i] || 0,
    }));

    preds.sort((a, b) => b.probability - a.probability);
    return preds;
  });
}

// Label display map — maps raw TM labels to clean UI names
const LABEL_DISPLAY_MAP = {
  'Tinea Ringworm Candidiasis and other Fungal Infect': 'Fungal Infection',
  'Seborrheic Keratoses and other Benign Tumors ':      'Seborrheic Keratoses & Benign Tumors',
  'Psoriasis pictures Lichen Planus and related disea': 'Psoriasis / Lichen Planus',
  'Atopic Dermatitis':                                  'Atopic Dermatitis',
  'Warts Molluscum and other Viral Infections':         'Warts / Molluscum (Viral)',
};

// Subtitle / description shown in result modal under the disease name
const LABEL_DETAIL_MAP = {
  'Fungal Infection':                    'Tinea, Ringworm, Candidiasis & related fungal conditions',
  'Seborrheic Keratoses & Benign Tumors':'Seborrheic keratoses and other benign skin growths',
  'Psoriasis / Lichen Planus':           'Psoriasis, Lichen Planus & related inflammatory diseases',
  'Atopic Dermatitis':                   'Chronic inflammatory eczema affecting the skin barrier',
  'Warts / Molluscum (Viral)':           'Warts, Molluscum contagiosum & other viral skin infections',
};

function formatLabel(raw) {
  const trimmed = raw.trim();
  // Try exact map lookup first
  if (LABEL_DISPLAY_MAP[trimmed]) return LABEL_DISPLAY_MAP[trimmed];
  if (LABEL_DISPLAY_MAP[raw])     return LABEL_DISPLAY_MAP[raw];

  // Fallback: strip leading index, snake_case → spaces, Title Case
  return raw
    .trim()
    .replace(/^\d+\s*/, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, c => c.toUpperCase());
}

function getLabelDetail(displayLabel) {
  return LABEL_DETAIL_MAP[displayLabel] || '';
}

// ─── Result Modal ─────────────────────────────────────────────────────────────
function showResult(imageDataUrl, predictions) {
  const top = predictions[0];
  const confidencePct = Math.round(top.probability * 100);

  // Store for save
  lastResultData = { imageDataUrl, predictions, timestamp: Date.now() };

  // Populate modal
  document.getElementById('resultImg').src = imageDataUrl;
  document.getElementById('resultDisease').textContent = top.label;

  // Show detail subtitle if available
  const detail = getLabelDetail(top.label);
  let detailEl = document.getElementById('resultDiseaseDetail');
  if (!detailEl) {
    detailEl = document.createElement('p');
    detailEl.id = 'resultDiseaseDetail';
    detailEl.style.cssText = 'font-size:12px;color:var(--text-muted);font-weight:500;margin-top:4px;line-height:1.5';
    document.getElementById('resultDisease').insertAdjacentElement('afterend', detailEl);
  }
  detailEl.textContent = detail;
  document.getElementById('confidenceBadge').textContent = `${confidencePct}%`;
  document.getElementById('confidenceVal').textContent   = `${confidencePct}%`;

  // Animate confidence bar
  const bar = document.getElementById('confidenceBar');
  bar.style.width = '0%';
  requestAnimationFrame(() => {
    setTimeout(() => { bar.style.width = `${confidencePct}%`; }, 80);
  });

  // Top-N predictions
  const topN = predictions.slice(0, 5);
  const container = document.getElementById('topPredictions');
  container.innerHTML = '';
  topN.forEach((p, i) => {
    const pct = Math.round(p.probability * 100);
    const el = document.createElement('div');
    el.className = 'pred-item';
    el.innerHTML = `
      <span class="pred-rank">#${i + 1}</span>
      <span class="pred-name">${p.label}</span>
      <div class="pred-bar-wrap">
        <div class="pred-bar-fill" style="width:0%" data-pct="${pct}"></div>
      </div>
      <span class="pred-pct">${pct}%</span>`;
    container.appendChild(el);
  });

  // Animate sub-bars
  requestAnimationFrame(() => {
    setTimeout(() => {
      container.querySelectorAll('.pred-bar-fill').forEach(bar => {
        bar.style.width = bar.dataset.pct + '%';
      });
    }, 150);
  });

  document.getElementById('resultModal').classList.remove('hidden');

  // Increment scan count
  totalScans++;
  localStorage.setItem('dermai_total_scans', totalScans);
  updateStats();
}

function closeModal() {
  document.getElementById('resultModal').classList.add('hidden');
  lastResultData = null;
}

// ─── Save to History ──────────────────────────────────────────────────────────
function saveToHistory() {
  if (!lastResultData) return;
  const { imageDataUrl, predictions, timestamp } = lastResultData;
  const top = predictions[0];

  const entry = {
    id: Date.now(),
    imageDataUrl,
    disease: top.label,
    confidence: Math.round(top.probability * 100),
    timestamp,
  };

  scanHistory.unshift(entry);
  if (scanHistory.length > 50) scanHistory = scanHistory.slice(0, 50); // cap at 50
  localStorage.setItem('dermai_history', JSON.stringify(scanHistory));

  closeModal();
  renderHistory();
  navigateTo('history');
}

// ─── History ──────────────────────────────────────────────────────────────────
function renderHistory() {
  const list  = document.getElementById('historyList');
  const empty = document.getElementById('historyEmpty');

  list.innerHTML = '';

  if (!scanHistory.length) {
    empty.style.display = 'flex';
    document.getElementById('clearAllBtn').style.display = 'none';
    return;
  }

  empty.style.display = 'none';
  document.getElementById('clearAllBtn').style.display = 'block';

  scanHistory.forEach(entry => {
    const el = document.createElement('div');
    el.className = 'history-item';
    el.innerHTML = `
      <img class="history-thumb" src="${entry.imageDataUrl}" alt="${entry.disease}" />
      <div class="history-info">
        <p class="history-disease">${entry.disease}</p>
        <p class="history-conf">${entry.confidence}% confidence</p>
        <p class="history-time">${formatTime(entry.timestamp)}</p>
      </div>
      <button class="history-del" onclick="deleteHistoryEntry(${entry.id})" aria-label="Delete">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
          <polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/>
          <path d="M10 11v6M14 11v6M9 6V4h6v2"/>
        </svg>
      </button>`;
    list.appendChild(el);
  });
}

function deleteHistoryEntry(id) {
  scanHistory = scanHistory.filter(e => e.id !== id);
  localStorage.setItem('dermai_history', JSON.stringify(scanHistory));
  renderHistory();
}

function clearAllHistory() {
  if (!confirm('Clear all scan history?')) return;
  scanHistory = [];
  localStorage.setItem('dermai_history', JSON.stringify(scanHistory));
  renderHistory();
}

function formatTime(ts) {
  const d = new Date(ts);
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' }) + ' · ' +
         d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

// ─── Stats ────────────────────────────────────────────────────────────────────
function updateStats() {
  document.getElementById('totalScans').textContent = totalScans;
  document.getElementById('classCount').textContent = classLabels.length || '—';
}

// ─── Analyzing Overlay ────────────────────────────────────────────────────────
function showAnalyzing(step) {
  document.getElementById('analyzingStep').textContent = step;
  document.getElementById('analyzingOverlay').classList.remove('hidden');
}

function updateAnalyzing(step) {
  document.getElementById('analyzingStep').textContent = step;
}

function hideAnalyzing() {
  document.getElementById('analyzingOverlay').classList.add('hidden');
}

// ─── Info Modal ───────────────────────────────────────────────────────────────
function showInfo() {
  document.getElementById('infoModal').classList.remove('hidden');
}

function closeInfoModal() {
  document.getElementById('infoModal').classList.add('hidden');
}

// ─── Helpers ──────────────────────────────────────────────────────────────────
function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}