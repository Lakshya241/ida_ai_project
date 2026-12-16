import { t } from './i18n.js?v=6';

const STATE = {
  lastResult: null,
  lastInput: null,
};

const PRESETS = {
  mandya: {
    state: 'Karnataka', district: 'Mandya', season: 'Kharif', area_ha: 2.5,
    n: 85, p: 42, k: 43, ph: 6.6, temp: 24.5, humidity: 80, rainfall: 210,
  },
  ludhiana: {
    state: 'Punjab', district: 'Ludhiana', season: 'Rabi', area_ha: 3.5,
    n: 75, p: 45, k: 35, ph: 7.6, temp: 18.0, humidity: 62, rainfall: 45,
  },
  nashik: {
    state: 'Maharashtra', district: 'Nashik', season: 'Kharif', area_ha: 3.0,
    n: 55, p: 32, k: 38, ph: 7.1, temp: 27.5, humidity: 68, rainfall: 135,
  },
};

function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
  ));
}

function fmtInr(num) {
  return '₹' + Math.round(Number(num || 0)).toLocaleString('en-IN');
}

function bindSliderDisplay(sliderId, badgeId, suffix = '') {
  const el = document.getElementById(sliderId);
  const badge = document.getElementById(badgeId);
  if (!el || !badge) return;
  const sync = () => { badge.textContent = `${el.value}${suffix}`; };
  el.addEventListener('input', sync);
  sync();
}

async function fetchJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(errText || `HTTP ${resp.status}`);
  }
  return resp.json();
}

async function populateStatesAndDistricts(defaultState = 'Karnataka', defaultDistrict = 'Mandya') {
  const stSelect = document.getElementById('in-state');
  const dtSelect = document.getElementById('in-district');
  const { states } = await fetchJson('/api/states');
  stSelect.innerHTML = states.map((s) => `<option value="${escHtml(s)}">${escHtml(s)}</option>`).join('');
  stSelect.value = states.includes(defaultState) ? defaultState : states[0];
  await loadDistrictsForState(stSelect.value, defaultDistrict);
}

async function loadDistrictsForState(stateName, preferredDistrict = null) {
  const dtSelect = document.getElementById('in-district');
  const { districts } = await fetchJson(`/api/districts?state=${encodeURIComponent(stateName)}`);
  dtSelect.innerHTML = districts.map((d) => `<option value="${escHtml(d)}">${escHtml(d)}</option>`).join('');
  if (preferredDistrict && districts.includes(preferredDistrict)) {
    dtSelect.value = preferredDistrict;
  } else if (districts.length) {
    dtSelect.value = districts[0];
  }
}

async function autofillLocalClimate() {
  const autoChk = document.getElementById('chk-autofill');
  if (!autoChk || !autoChk.checked) return;
  const state = document.getElementById('in-state').value;
  const district = document.getElementById('in-district').value;
  const season = document.getElementById('in-season').value;
  const prof = await fetchJson(
    `/api/district-profile?state=${encodeURIComponent(state)}&district=${encodeURIComponent(district)}&season=${encodeURIComponent(season)}`
  );
  setField('in-ph', prof.ph, 'val-ph');
  setField('in-temp', prof.temp, 'val-temp', '°C');
  setField('in-hum', prof.humidity, 'val-hum', '%');
  setField('in-rain', prof.rainfall, 'val-rain', ' mm');
}

function setField(id, val, badgeId, suffix = '') {
  const el = document.getElementById(id);
  const b = document.getElementById(badgeId);
  if (el) el.value = val;
  if (b) b.textContent = `${val}${suffix}`;
}

function readFormPayload() {
  return {
    state: document.getElementById('in-state').value,
    district: document.getElementById('in-district').value,
    season: document.getElementById('in-season').value,
    area_ha: Number(document.getElementById('in-area').value) || 2.5,
    n: Number(document.getElementById('in-n').value),
    p: Number(document.getElementById('in-p').value),
    k: Number(document.getElementById('in-k').value),
    ph: Number(document.getElementById('in-ph').value),
    temp: Number(document.getElementById('in-temp').value),
    humidity: Number(document.getElementById('in-hum').value),
    rainfall: Number(document.getElementById('in-rain').value),
    water_weight: Number(document.getElementById('in-water-w').value),
    risk_weight: Number(document.getElementById('in-risk-w').value),
    risk_aversion: Number(document.getElementById('in-port-w').value),
  };
}

function renderResults(data, inputPayload) {
  STATE.lastResult = data;
  STATE.lastInput = inputPayload;
  window.__AGRIGUIDE_CONTEXT__ = {
    ...inputPayload,
    summary_verdict: data.executive_summary.verdict,
  };

  // Summary Banner
  document.getElementById('summary-headline').textContent = data.executive_summary.headline;
  document.getElementById('summary-verdict').textContent = data.executive_summary.verdict;
  document.getElementById('summary-highlights').innerHTML = data.executive_summary.highlights
    .map((h) => `<div class="highlight-chip">${escHtml(h)}</div>`)
    .join('');

  // Top 4 KPIs
  const top = data.crop_rankings[0];
  const tel = data.telemetry;
  document.getElementById('kpi-top-crop').textContent = top.crop;
  document.getElementById('kpi-top-net').textContent = `${fmtInr(top.net_rl_utility_inr_ha)}/ha net return`;
  document.getElementById('kpi-harvest').textContent = `${(top.pred_yield_t_ha * tel.area_ha).toFixed(2)} tonnes`;
  document.getElementById('kpi-range').textContent = `Safe 90%: ${top.ci90_low_t_ha.toFixed(2)}–${top.ci90_high_t_ha.toFixed(2)} t/ha`;
  document.getElementById('kpi-water').textContent = `${tel.water_stress_label} (${tel.gw_depth_m} m)`;
  const monSub = document.getElementById('kpi-monsoon');
  monSub.textContent = `Monsoon: ${tel.imd_departure_pct >= 0 ? '+' : ''}${tel.imd_departure_pct}% vs normal`;
  monSub.className = tel.monsoon_alert ? 'kpi-sub warn' : 'kpi-sub';
  document.getElementById('kpi-rot-profit').textContent = `${fmtInr(data.rotation_plan.total_3season_expected_net_inr_ha)}/ha`;
  document.getElementById('kpi-rot-sub').textContent = `${data.rotation_plan.district_cropping_intensity}x seasonal intensity`;

  // Tab 1: Crop Profit Ranking + Soil-Weather Match
  const rowsHtml = data.crop_rankings.map((r, i) => `
    <tr>
      <td>${i === 0 ? '<span class="top-row-tag">Top</span>' : ''}<strong>${escHtml(r.crop)}</strong></td>
      <td>${r.pred_yield_t_ha.toFixed(2)} t/ha<br><small style="color:#58665c">${r.ci90_low_t_ha.toFixed(2)}–${r.ci90_high_t_ha.toFixed(2)}</small></td>
      <td>${fmtInr(r.msp_inr_qtl)}/qtl</td>
      <td>${fmtInr(r.gross_rev_inr_ha)}</td>
      <td>${fmtInr(r.water_penalty_inr_ha + r.drought_penalty_inr_ha)}</td>
      <td><strong style="color:#1d5a3b">${fmtInr(r.net_rl_utility_inr_ha)}/ha</strong><br><small style="color:#58665c">${fmtInr(r.total_farm_utility_inr)} plot</small></td>
    </tr>
  `).join('');
  document.getElementById('ranking-tbody').innerHTML = rowsHtml;

  const soilMatchesHtml = data.soil_weather_matches.map((m) => `
    <div class="bar-row">
      <div class="bar-meta"><span>${escHtml(m.crop.charAt(0).toUpperCase() + m.crop.slice(1))}</span><strong>${(m.probability * 100).toFixed(1)}% match</strong></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, m.probability * 100)}%; background:#5f9670;"></div></div>
    </div>
  `).join('');
  document.getElementById('soil-matches-box').innerHTML = soilMatchesHtml;

  // Tab 2: Drivers (Shapley translated cleanly)
  document.getElementById('drivers-intro').textContent =
    `How each soil and weather reading affected the match for ${data.drivers.explained_crop} (${(data.drivers.predicted_prob * 100).toFixed(1)}% overall):`;
  const maxAbs = Math.max(0.05, ...data.drivers.attributions.map((a) => Math.abs(a.shapley_contribution)));
  document.getElementById('drivers-bars').innerHTML = data.drivers.attributions.map((a) => {
    const val = a.shapley_contribution;
    const pct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
    const pos = val >= 0;
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span>${escHtml(a.label)} <strong>(${a.input_value})</strong></span>
          <span style="color:${pos ? '#1d5a3b' : '#991b1b'}; font-weight:600;">${pos ? '+' : ''}${(val * 100).toFixed(1)} pts</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%; background:${pos ? '#5f9670' : '#c97a7a'};"></div></div>
      </div>
    `;
  }).join('');

  // Tab 3: Soil Doctor
  const doc = data.soil_doctor;
  document.getElementById('doctor-alerts').innerHTML = doc.micronutrient_alerts.length
    ? doc.micronutrient_alerts.map((al) => `
        <div class="sub-card warn-card">
          <h4>${escHtml(al.nutrient)} — ${al.district_deficiency_pct}% low regionally</h4>
          <p class="sub-text-body">${escHtml(al.remedy)}</p>
        </div>
      `).join('')
    : `<div class="sub-card ok-card"><h4 style="color:#1d5a3b">Micronutrients look balanced</h4><p class="sub-text-body">No major regional micronutrient or salinity deficits flagged.</p></div>`;

  document.getElementById('doctor-prescriptions').innerHTML = doc.prescriptions.length
    ? doc.prescriptions.map((pr) => `
        <tr>
          <td><strong>${escHtml(pr.target_crop)}</strong></td>
          <td>N ${pr.delta_N >= 0 ? '+' : ''}${pr.delta_N} · P ${pr.delta_P >= 0 ? '+' : ''}${pr.delta_P} · K ${pr.delta_K >= 0 ? '+' : ''}${pr.delta_K} · pH ${pr.delta_pH >= 0 ? '+' : ''}${pr.delta_pH}</td>
          <td>${fmtInr(pr.fix_cost_inr_ha)}/ha</td>
          <td><span class="badge badge-green">${(pr.unlocked_prob * 100).toFixed(0)}% match</span></td>
        </tr>
      `).join('')
    : `<tr><td colspan="4">Current soil already fits top crops without major NPK changes.</td></tr>`;

  // Tab 4: Weather Stress Test
  document.getElementById('stress-cards').innerHTML = data.weather_stress.map((s) => `
    <div class="sub-card">
      <h4>${escHtml(s.scenario)}</h4>
      <p style="font-size:1.2rem;font-weight:700;font-variant-numeric:tabular-nums;color:${s.yield_retention_pct >= 85 ? '#1d5a3b' : '#8a5200'}">${s.yield_retention_pct}% retained</p>
      <p class="sub-text-body">Expected: ${s.stress_adjusted_yield_t_ha.toFixed(2)} t/ha<br>Range: ${s.ci90_low_t_ha.toFixed(2)}–${s.ci90_high_t_ha.toFixed(2)} t/ha</p>
    </div>
  `).join('');

  // Tab 5: 3-Season Rotation & Smart Land Split
  document.getElementById('rotation-cards').innerHTML = data.rotation_plan.schedule.map((st) => `
    <div class="sub-card">
      <span class="badge badge-green">Step ${st.step}: ${escHtml(st.season)}</span>
      <h4 style="margin-top:8px">${escHtml(st.example_indian_crops)}</h4>
      <p class="sub-text">${escHtml(st.soil_n_effect)} · ${escHtml(st.water_state)}</p>
      <p style="font-size:0.94rem;font-weight:700;color:#1d5a3b;margin-top:6px;font-variant-numeric:tabular-nums;">${fmtInr(st.expected_net_inr_ha)}/ha net</p>
    </div>
  `).join('');

  const segColors = ['#cfe3d2', '#ebe0c0', '#cde0ec', '#dfd5ea', '#eccfcf'];
  const allocs = data.land_portfolio.allocations;
  document.getElementById('portfolio-bar').innerHTML = allocs.map((a, i) => `
    <div class="portfolio-seg" style="width:${a.weight_pct}%; background:${segColors[i % segColors.length]}" title="${escHtml(a.crop)} ${a.weight_pct}%">
      ${a.weight_pct >= 12 ? `${escHtml(a.crop)} ${a.weight_pct}%` : `${a.weight_pct}%`}
    </div>
  `).join('');

  document.getElementById('portfolio-summary').innerHTML =
    `Splitting <strong>${tel.area_ha} ha</strong> this way targets an expected return of <strong>${fmtInr(data.land_portfolio.portfolio_total_farm_inr)}</strong> ` +
    `(${fmtInr(data.land_portfolio.portfolio_expected_net_inr_ha)}/ha) while spreading weather and price risk.`;

  document.getElementById('portfolio-cards').innerHTML = allocs.map((a) => `
    <div class="sub-card">
      <h4>${escHtml(a.crop)} — ${a.weight_pct}%</h4>
      <p class="sub-text-body">Allocate <strong>${a.allocated_ha} ha</strong><br>Est. net: ${fmtInr(a.expected_net_inr_ha)}/ha</p>
    </div>
  `).join('');
}

async function runAnalysis() {
  const btn = document.getElementById('btn-analyze');
  btn.disabled = true;
  btn.textContent = t('dash.analyzing');
  try {
    const payload = readFormPayload();
    const res = await fetchJson('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    renderResults(res, payload);
  } catch {
    document.getElementById('summary-verdict').textContent = 'Could not load crop suggestions right now. Please try again.';
  } finally {
    btn.disabled = false;
    btn.textContent = t('dash.analyze');
  }
}

async function sendHarvestFeedback() {
  const cropInput = document.getElementById('fb-crop').value.trim();
  const statusEl = document.getElementById('fb-status');
  if (!cropInput) {
    statusEl.textContent = 'Please enter the crop you actually harvested.';
    return;
  }
  const base = readFormPayload();
  try {
    const res = await fetchJson('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...base, confirmed_crop: cropInput, persist: true }),
    });
    statusEl.style.color = '#1d5a3b';
    statusEl.textContent = `Saved. ${res.message}`;
  } catch {
    statusEl.style.color = '#991b1b';
    statusEl.textContent = 'Could not save that crop name. Please check the spelling and try again.';
  }
}

export async function initDashboard() {
  bindSliderDisplay('in-n', 'val-n');
  bindSliderDisplay('in-p', 'val-p');
  bindSliderDisplay('in-k', 'val-k');
  bindSliderDisplay('in-ph', 'val-ph');
  bindSliderDisplay('in-temp', 'val-temp', '°C');
  bindSliderDisplay('in-hum', 'val-hum', '%');
  bindSliderDisplay('in-rain', 'val-rain', ' mm');
  bindSliderDisplay('in-water-w', 'val-water-w');
  bindSliderDisplay('in-risk-w', 'val-risk-w');
  bindSliderDisplay('in-port-w', 'val-port-w');

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.getAttribute('data-tab');
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(target)?.classList.add('active');
    });
  });

  await populateStatesAndDistricts('Karnataka', 'Mandya');
  const urlPreset = new URLSearchParams(window.location.search).get('preset');
  if (urlPreset && PRESETS[urlPreset]) {
    const p = PRESETS[urlPreset];
    document.getElementById('chk-autofill').checked = false;
    document.getElementById('in-state').value = p.state;
    await loadDistrictsForState(p.state, p.district);
    document.getElementById('in-season').value = p.season;
    document.getElementById('in-area').value = p.area_ha;
    setField('in-n', p.n, 'val-n');
    setField('in-p', p.p, 'val-p');
    setField('in-k', p.k, 'val-k');
    setField('in-ph', p.ph, 'val-ph');
    setField('in-temp', p.temp, 'val-temp', '°C');
    setField('in-hum', p.humidity, 'val-hum', '%');
    setField('in-rain', p.rainfall, 'val-rain', ' mm');
  }
  document.getElementById('in-state').addEventListener('change', async (e) => {
    await loadDistrictsForState(e.target.value);
    await autofillLocalClimate();
  });
  document.getElementById('in-district').addEventListener('change', autofillLocalClimate);
  document.getElementById('in-season').addEventListener('change', autofillLocalClimate);

  document.querySelectorAll('.preset-pill').forEach((pill) => {
    pill.addEventListener('click', async () => {
      const key = pill.getAttribute('data-preset');
      const p = PRESETS[key];
      if (!p) return;
      document.getElementById('chk-autofill').checked = false;
      document.getElementById('in-state').value = p.state;
      await loadDistrictsForState(p.state, p.district);
      document.getElementById('in-season').value = p.season;
      document.getElementById('in-area').value = p.area_ha;
      setField('in-n', p.n, 'val-n');
      setField('in-p', p.p, 'val-p');
      setField('in-k', p.k, 'val-k');
      setField('in-ph', p.ph, 'val-ph');
      setField('in-temp', p.temp, 'val-temp', '°C');
      setField('in-hum', p.humidity, 'val-hum', '%');
      setField('in-rain', p.rainfall, 'val-rain', ' mm');
      await runAnalysis();
    });
  });

  document.getElementById('btn-analyze').addEventListener('click', runAnalysis);
  document.getElementById('btn-feedback').addEventListener('click', sendHarvestFeedback);

  // Run initial farm analysis so client immediately sees live data
  await runAnalysis();
}
