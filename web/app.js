'use strict';

/* ───────────── Configuration ───────────── */
const CONFIG = {
  modelUrl: 'saarthi_speed_v4_int8.onnx',
  scalerUrl: 'scaler.json',
  styleUrl: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
  start: [77.2090, 28.6139],         // Default (New Delhi) until Live Mode triggers
  dt: 0.1,                           // 10 Hz
  window: 50,
  features: 9,
  gnssPhaseTicks: 150,               // 15s auto-drop in simulation
  chartPoints: 120,
  trailPoints: 1200,
  maxGaugeKmh: 140,
  stopSpeedMs: 0.5,                  // GPS speed below this counts as stationary
  quietAccelStd: 0.15,               // m/s², IMU "at rest" thresholds (tune on device)
  quietGyro: 0.03,                   // rad/s
};

const SCALER = {
  x_mean:  [0, 0, 9.81, 0, 0, 0, 0, 0, 0],
  x_scale: [2, 2, 2,    0.2, 0.2, 0.2, 40, 40, 40],
  v_mean: 35,
  v_std: 15,
};

const state = {
  tick: 0,
  phaseTick: 0,
  gnssLocked: true,
  isLive: false,                     // Tracks if we are using real device sensors
  session: null,
  mock: false,
  busy: false,
  buffer: [],
  truth: { pos: [...CONFIG.start], speed: 32, heading: 45, prevSpeed: 32, yawRate: 0 },
  startPos: [...CONFIG.start],       // Tracks the real start point
  ai:    { pos: [...CONFIG.start], speed: null, heading: null },
  needleAngle: 0,
  aiAnnounced: false,
  hasFix: false,                     // first live GPS fix received
  stationary: false,
  motion: [],                        // recent raw live IMU samples
  lastSample: 0,                     // time of last 10 Hz live sample (ms)
  epoch: 0,                          // bumps on mode switch to discard old inferences
};

const $ = (id) => document.getElementById(id);

/* ───────────── Logging ───────────── */
function log(message, level = '') {
  const li = document.createElement('li');
  const time = document.createElement('time');
  time.textContent = new Date().toLocaleTimeString('en-GB');
  const text = document.createElement('span');
  text.className = level;
  text.textContent = message;
  li.append(time, text);
  const box = $('log');
  box.append(li);
  while (box.children.length > 100) box.firstChild.remove();
  box.scrollTop = box.scrollHeight;
}

/* ───────────── Geo helpers ───────────── */
const R = 6371000;
const rad = (d) => d * Math.PI / 180;

function move([lng, lat], headingDeg, metres) {
  const dLat = (metres * Math.cos(rad(headingDeg))) / R;
  const dLng = (metres * Math.sin(rad(headingDeg))) / (R * Math.cos(rad(lat)));
  return [lng + dLng * 180 / Math.PI, lat + dLat * 180 / Math.PI];
}

function distance(a, b) {
  const x = rad(b[0] - a[0]) * Math.cos(rad((a[1] + b[1]) / 2));
  const y = rad(b[1] - a[1]);
  return Math.hypot(x, y) * R;
}

/* ───────────── Simulator (Used if not Live) ───────────── */
const noise = (s) => (Math.random() - 0.5) * 2 * s;

function stepTruth() {
  const t = state.truth;
  const time = state.tick * CONFIG.dt;
  t.prevSpeed = t.speed;
  t.speed = 35 + 10 * Math.sin(time / 9) + 3 * Math.sin(time / 2.7);
  t.yawRate = 6 * Math.sin(time / 7);
  t.heading = (t.heading + t.yawRate * CONFIG.dt + 360) % 360;
  t.pos = move(t.pos, t.heading, (t.speed / 3.6) * CONFIG.dt);
}

function fakeImu() {
  const t = state.truth;
  const v = t.speed / 3.6;
  const forward = (t.speed - t.prevSpeed) / 3.6 / CONFIG.dt;
  const yaw = rad(t.yawRate);
  const h = rad(t.heading);
  return [
    v * yaw + noise(0.15),
    forward + noise(0.15),
    9.81 + noise(0.25),
    yaw + noise(0.01), noise(0.01), noise(0.01),
    -30 * Math.sin(h) + noise(1),
     30 * Math.cos(h) + noise(1),
    -35 + noise(1),
  ];
}

/* ───────────── Model ───────────── */
const normalise = (raw) =>
  Float32Array.from(raw, (v, i) => (v - SCALER.x_mean[i]) / SCALER.x_scale[i]);

function decode(out) {
  return {
    speed: out[0] * SCALER.v_std + SCALER.v_mean,
    heading: (Math.atan2(out[1], out[2]) * 180 / Math.PI + 360) % 360,
  };
}

async function loadScaler() {
  try {
    const res = await fetch(CONFIG.scalerUrl, { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const s = await res.json();
    const okArray = (a) => Array.isArray(a) && a.length === CONFIG.features && a.every(Number.isFinite);
    if (!okArray(s.x_mean) || !okArray(s.x_scale) || s.x_scale.includes(0) ||
        !Number.isFinite(s.v_mean) || !Number.isFinite(s.v_std)) {
      throw new Error('invalid contents');
    }
    Object.assign(SCALER, s);
    log('Scaler loaded from scaler.json', 'ok');
  } catch (err) {
    log(`Using PLACEHOLDER scaler (scaler.json: ${err.message})`, 'warn');
  }
}

async function loadModel() {
  try {
    if (!window.ort) throw new Error('ONNX Runtime script not loaded');
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    ort.env.wasm.numThreads = 1;
    state.session = await ort.InferenceSession.create(CONFIG.modelUrl, {
      executionProviders: ['wasm'],
    });
    $('modelBadge').textContent = 'Model: ONNX (WASM)';
    log('Model Loaded', 'ok');
  } catch (err) {
    useMock(`Model load failed: ${err.message}`);
  }
}

function useMock(reason) {
  state.session = null;
  state.mock = true;
  $('modelBadge').textContent = 'MOCK PREDICTOR (not AI)';
  $('modelBadge').style.color = 'var(--ai)';
  log(reason, 'error');
}

async function infer() {
  if (state.mock) {
    return {
      speed: state.truth.speed * 1.03 + noise(1),
      heading: (state.truth.heading + 2 + noise(1.5) + 360) % 360,
    };
  }
  const data = new Float32Array(CONFIG.window * CONFIG.features);
  state.buffer.forEach((row, i) => data.set(row, i * CONFIG.features));
  const input = new ort.Tensor('float32', data, [1, CONFIG.window, CONFIG.features]);
  const results = await state.session.run({ [state.session.inputNames[0]]: input });
  const out = results[state.session.outputNames[0]].data;
  if (out.length !== 3 || !Array.from(out).every(Number.isFinite)) {
    throw new Error('unexpected model output');
  }
  return decode(out);
}

/* ───────────── LIVE MODE (Real GPS + Sensors) ───────────── */
function resetTracks() {
  trails.truth = [];
  trails.ai = [];
  if (chart) {
    chart.data.labels = [];
    chart.data.datasets.forEach((d) => { d.data = []; });
    chart.update('none');
  }
}

function startLiveMode() {
  if (state.isLive) return;
  if (!navigator.geolocation) {
    log('Geolocation is not supported by your browser', 'error');
    return;
  }

  // Drop everything the simulation produced
  state.isLive = true;
  state.epoch++;
  state.hasFix = false;
  state.stationary = true;
  state.gnssLocked = true;
  state.tick = 0;
  state.buffer = [];
  state.motion = [];
  Object.assign(state.truth, { speed: 0, prevSpeed: 0, yawRate: 0, heading: null });
  Object.assign(state.ai, { speed: 0, heading: null });
  resetTracks();
  updateGauges();                      // clear the simulated readings now
  $('drift').textContent = '0.0 m';
  setBadge('GNSS: SEARCHING', 'badge-wait');
  $('liveBtn').disabled = true;
  $('liveBtn').textContent = 'Live Mode On';
  log('Switching to LIVE Device Mode...', 'ok');
  log('Requesting Live GPS...', 'warn');

  navigator.geolocation.watchPosition(handlePosition, (err) => {
    log(`GPS Error: ${err.message}`, 'error');
  }, { enableHighAccuracy: true, maximumAge: 0 });

  // Must be called directly from the click for iOS to show its prompt
  if (typeof DeviceMotionEvent === 'undefined') {
    log('Motion sensors not supported on this device', 'error');
  } else if (typeof DeviceMotionEvent.requestPermission === 'function') {
    DeviceMotionEvent.requestPermission()
      .then((result) => {
        if (result !== 'granted') return log('Motion permission denied', 'error');
        window.addEventListener('devicemotion', handleMotion);
        log('Motion listener attached (iOS)', 'ok');
      })
      .catch((err) => log(`Motion permission error: ${err.message}`, 'error'));
  } else {
    window.addEventListener('devicemotion', handleMotion);
    log('Motion listener attached', 'ok');
  }
}

function handlePosition({ coords }) {
  const newPos = [coords.longitude, coords.latitude];
  const speed = coords.speed ?? 0;   // null is treated as stationary
  const stopped = !(speed >= CONFIG.stopSpeedMs);
  const first = !state.hasFix;

  // At rest, ignore GPS wander that is within the reported accuracy
  const jitter = !first && stopped &&
    distance(state.truth.pos, newPos) <= Math.max(coords.accuracy || 0, 5);
  if (!jitter) state.truth.pos = newPos;

  state.truth.speed = stopped ? 0 : speed * 3.6;
  // heading is NaN/null at rest; 0 (due north) is a valid value
  if (!stopped && Number.isFinite(coords.heading)) state.truth.heading = coords.heading;
  if (state.gnssLocked) state.stationary = stopped;

  if (first) {
    state.hasFix = true;
    state.startPos = [...newPos];
    state.ai.pos = [...newPos];
    if (state.gnssLocked) setBadge('GNSS: LOCKED', 'badge-ok');
    marker?.setLngLat(newPos);
    map?.flyTo({ center: newPos, zoom: 16 });
    log('Live GPS Lock Acquired. Map centered to your location.', 'ok');
  }
}

function handleMotion(event) {
  const acc = event.accelerationIncludingGravity;
  const rot = event.rotationRate;
  if (!state.isLive || !acc || !rot || acc.x === null) return;

  // devicemotion fires at ~60 Hz; the model window expects 10 Hz
  const now = performance.now();
  if (now - state.lastSample < CONFIG.dt * 1000 - 5) return;
  state.lastSample = now;

  const imu = [
    acc.x || 0, acc.y || 0, acc.z || 0,
    rad(rot.alpha || 0), rad(rot.beta || 0), rad(rot.gamma || 0),  // deg/s → rad/s
    // devicemotion has no magnetometer: use the mean so it normalises to 0
    SCALER.x_mean[6], SCALER.x_mean[7], SCALER.x_mean[8],
  ];

  state.motion.push(imu);
  if (state.motion.length > 20) state.motion.shift();   // last 2 s
  state.buffer.push(normalise(imu));
  if (state.buffer.length > CONFIG.window) state.buffer.shift();
}

/* True when the last 2 s of IMU data show no vibration or rotation. */
function imuQuiet() {
  const m = state.motion;
  if (m.length < 20) return false;
  const mags = m.map((s) => Math.hypot(s[0], s[1], s[2]));
  const mean = mags.reduce((a, b) => a + b, 0) / mags.length;
  const std = Math.sqrt(mags.reduce((a, b) => a + (b - mean) ** 2, 0) / mags.length);
  return std < CONFIG.quietAccelStd &&
    m.every((s) => Math.hypot(s[3], s[4], s[5]) < CONFIG.quietGyro);
}

/* ───────────── Map ───────────── */
let map = null;
let marker = null;
let mapReady = false;
const trails = { truth: [], ai: [] };

const lineData = (segments) => ({
  type: 'Feature',
  geometry: { type: 'MultiLineString', coordinates: segments.filter((s) => s.length > 1) },
});

function addPoint(name, pos, newSegment) {
  const segments = trails[name];
  if (newSegment || !segments.length) segments.push([]);
  segments[segments.length - 1].push([...pos]);
  let total = segments.reduce((n, s) => n + s.length, 0);
  while (total-- > CONFIG.trailPoints) {
    segments[0].shift();
    if (!segments[0].length) segments.shift();
  }
}

function initMap() {
  if (!window.maplibregl) return log('MapLibre failed to load', 'error');
  try {
    map = new maplibregl.Map({
      container: 'map', style: CONFIG.styleUrl, center: CONFIG.start, zoom: 16,
    });
  } catch (err) {
    return log(`Map unavailable: ${err.message}`, 'error');
  }
  map.addControl(new maplibregl.NavigationControl(), 'top-right');

  const el = document.createElement('div');
  el.innerHTML = '<svg class="vehicle" viewBox="0 0 24 24"><path d="M12 2 20 21 12 17 4 21Z"/></svg>';
  marker = new maplibregl.Marker({ element: el, rotationAlignment: 'map' })
    .setLngLat(CONFIG.start).addTo(map);

  map.on('load', () => {
    for (const [name, color] of [['truth', '#00f3ff'], ['ai', '#ff9900']]) {
      map.addSource(name, { type: 'geojson', data: lineData(trails[name]) });
      map.addLayer({
        id: name, type: 'line', source: name,
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': color, 'line-width': 4, 'line-opacity': 0.85 },
      });
    }
    mapReady = true;
    log('Map ready', 'ok');
  });
  map.once('error', (e) => log(`Map error: ${e.error?.message ?? 'unknown'}`, 'warn'));
}

function updateMap() {
  if (!marker) return;
  const locked = state.gnssLocked;
  const pos = locked ? state.truth.pos : state.ai.pos;
  const heading = locked ? state.truth.heading : state.ai.heading ?? state.truth.heading;
  marker.setLngLat(pos).setRotation(heading ?? 0);
  marker.getElement().firstChild.classList.toggle('lost', !locked);

  if (state.tick % 5 === 0) {
    if (mapReady) {
      map.getSource('truth').setData(lineData(trails.truth));
      map.getSource('ai').setData(lineData(trails.ai));
    }
    // Only auto-follow if we are NOT in live mode (to prevent fighting the user)
    if (!state.isLive) {
      map.easeTo({ center: pos, duration: 480, easing: (t) => t });
    }
  }
}

/* ───────────── Chart ───────────── */
let chart = null;

function initChart() {
  if (!window.Chart) return log('Chart.js failed to load', 'error');
  Chart.defaults.color = '#94a3b8';
  Chart.defaults.font.family = 'Inter, system-ui, sans-serif';
  const line = (label, color, extra = {}) => ({
    label, data: [], borderColor: color, backgroundColor: color,
    borderWidth: 2, pointRadius: 0, spanGaps: false, ...extra,
  });
  chart = new Chart($('chart'), {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        line('GNSS Position (Truth)', '#00f3ff', { borderWidth: 4 }),
        line('AI Dead Reckoning (Prediction)', '#ff9900', { borderDash: [6, 4] }),
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { title: { display: true, text: 'time (s)' }, ticks: { maxTicksLimit: 12 }, grid: { color: 'rgba(255,255,255,.05)' } },
        y: {
          min: 0, suggestedMax: 10,    // keeps a sane axis when all values are 0
          title: { display: true, text: 'metres' },
          ticks: { callback: (v) => Number(v.toFixed(2)) },
          grid: { color: 'rgba(255,255,255,.07)' },
        },
      },
    },
  });
}

function updateChart() {
  if (!chart || state.tick % 5 !== 0) return;
  const { labels, datasets } = chart.data;
  labels.push((state.tick * CONFIG.dt).toFixed(1));
  const metres = (pos) => Math.round(distance(state.startPos, pos) * 100) / 100;
  datasets[0].data.push(state.gnssLocked ? metres(state.truth.pos) : null);
  datasets[1].data.push(metres(state.ai.pos));
  if (labels.length > CONFIG.chartPoints) {
    labels.shift();
    datasets.forEach((d) => d.data.shift());
  }
  chart.update('none');
}

/* ───────────── Gauges ───────────── */
const DIRS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];

function updateGauges() {
  // Live + locked shows measured GNSS values; otherwise the predictor's
  const fromGnss = state.isLive && state.gnssLocked;
  const { speed, heading } = fromGnss ? state.truth : state.ai;
  document.body.dataset.source = fromGnss ? 'gnss' : 'ai';
  const source = fromGnss ? 'GNSS' : state.mock ? 'MOCK' : 'AI';
  $('speedSource').textContent = state.isLive && state.stationary ? `${source} · STATIONARY` : source;

  if (speed !== null) {
    const shown = Math.max(0, speed);
    $('speedValue').textContent = Math.round(shown);
    const fill = Math.min(shown / CONFIG.maxGaugeKmh, 1);
    $('speedArc').style.strokeDashoffset = 100 - fill * 100;
    $('speedArc').style.opacity = fill > 0 ? 1 : 0;   // no stray dot at 0
  }

  $('needle').style.visibility = heading === null ? 'hidden' : 'visible';
  if (heading === null) {
    $('headingValue').textContent = '--';
    $('headingDir').textContent = 'NO FIX';
    return;
  }
  const delta = ((heading - state.needleAngle) % 360 + 540) % 360 - 180;
  state.needleAngle += delta;
  $('needle').style.transform = `rotate(${state.needleAngle}deg)`;
  $('headingValue').textContent = `${Math.round(heading) % 360}°`;
  $('headingDir').textContent = DIRS[Math.round(heading / 45) % 8];
}

/* ───────────── GNSS state ───────────── */
let breakTrail = false;

function setBadge(text, cls) {
  const badge = $('gnssBadge');
  badge.textContent = text;
  badge.className = `badge ${cls}`;
}

function setGnss(locked) {
  if (state.isLive && !state.hasFix) return log('Waiting for first GPS fix', 'warn');
  state.gnssLocked = locked;
  state.phaseTick = 0;
  setBadge(locked ? 'GNSS: LOCKED' : 'GNSS: LOST - AI ACTIVE', locked ? 'badge-ok' : 'badge-lost');
  $('toggleBtn').textContent = locked ? 'Simulate GNSS Drop' : 'Restore GNSS';
  breakTrail = true;

  if (locked) {
    const error = distance(state.truth.pos, state.ai.pos);
    log(`GNSS Reacquired. Drift before correction: ${error.toFixed(1)} m`, 'ok');
    state.ai.pos = [...state.truth.pos];
    if (state.isLive) state.stationary = state.truth.speed === 0;
  } else {
    // Start from the last fix; held until the predictor produces a value
    if (state.isLive) {
      state.ai.speed = state.truth.speed;
      state.ai.heading = state.truth.heading;
    }
    log('GNSS Lost', 'error');
    log(state.session || state.mock ? 'AI Inference Running' : 'Model still loading', 'warn');
  }
}

/* ───────────── Main 10 Hz loop ───────────── */
async function tick() {
  if (state.isLive && !state.hasFix) return;   // nothing real to draw yet
  state.tick++;
  state.phaseTick++;

  if (!state.isLive) {
    stepTruth();
    state.buffer.push(normalise(fakeImu()));
    if (state.buffer.length > CONFIG.window) state.buffer.shift();
    if (state.phaseTick >= CONFIG.gnssPhaseTicks) setGnss(!state.gnssLocked);
  }

  // During a live outage, stay stopped only if we were stopped AND the IMU is quiet.
  // (Quiet IMU alone is not proof: smooth cruising can look similar.)
  if (state.isLive && !state.gnssLocked && state.stationary && state.motion.length >= 20) {
    state.stationary = imuQuiet();
  }
  const held = state.isLive && !state.gnssLocked && state.stationary;
  if (held) state.ai.speed = 0;                 // heading stays as it was

  const ready = state.buffer.length === CONFIG.window && (state.session || state.mock);
  if (ready && !held && !state.busy) {
    state.busy = true;
    const epoch = state.epoch;
    try {
      const result = await infer();
      if (epoch === state.epoch) Object.assign(state.ai, result);
      if (!state.aiAnnounced) {
        log(state.mock ? 'Mock predictor running' : 'AI Inference Running', 'ok');
        state.aiAnnounced = true;
      }
    } catch (err) {
      useMock(`Inference failed: ${err.message}`);
    } finally {
      state.busy = false;
    }
    if (epoch !== state.epoch) return;
  }

  if (state.gnssLocked) {
    state.ai.pos = [...state.truth.pos];
  } else if (state.ai.speed !== null) {
    state.ai.pos = move(state.ai.pos, state.ai.heading, (Math.max(0, state.ai.speed) / 3.6) * CONFIG.dt);
  }

  addPoint(state.gnssLocked ? 'truth' : 'ai', state.gnssLocked ? state.truth.pos : state.ai.pos, breakTrail);
  breakTrail = false;

  $('drift').textContent = `${distance(state.truth.pos, state.ai.pos).toFixed(1)} m`;
  updateGauges();
  updateMap();
  updateChart();
}

/* ───────────── Boot ───────────── */
async function boot() {
  log('SAARTHI starting…');
  initMap();
  initChart();
  
  $('toggleBtn').addEventListener('click', () => setGnss(!state.gnssLocked));
  $('liveBtn').addEventListener('click', startLiveMode);

  await loadScaler();
  setInterval(tick, CONFIG.dt * 1000);
  log('Simulated IMU stream started at 10 Hz');
  await loadModel();
}

boot();