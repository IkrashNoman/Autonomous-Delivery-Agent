let stateData = null;
let isAutoPlaying = false;
let isStepping = false;
let countdownTimer = null;
let remainingSec = 10.0;
let lastOverrides = null;

// --- Instant 3D Isometric Camera State ---
let camMode = "overview"; // overview | top | agent | rival
let zoom = 1.0;
let panX = 0;
let panY = 0;
let isDragging = false;
let dragStartX = 0;
let dragStartY = 0;

const TERRAIN = {
  "-1": { top: "#2c313c", left: "#1c2028", right: "#232732", h: 24 }, // Wall
  "0":  { top: "#5c6370", left: "#3e4451", right: "#4b5260", h: 6 },  // Road
  "1":  { top: "#3b7a57", left: "#27523a", right: "#316649", h: 8 },  // Grass
  "2":  { top: "#8b6343", left: "#63452e", right: "#755337", h: 5 },  // Mud
  "3":  { top: "#3b82a6", left: "#255873", right: "#2f6d8d", h: 3 },  // Ford
};

function resizeCanvas() {
  const canvas = document.getElementById("cityCanvas");
  const parent = canvas.parentElement;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(100, parent.clientWidth * dpr);
  canvas.height = Math.max(100, parent.clientHeight * dpr);
  if (stateData) renderCity();
}

function isoProject(r, c, z, tileW, tileH, cx, cy) {
  const x = (c - r) * (tileW / 2) + cx + panX;
  const y = (c + r) * (tileH / 2) - z + cy + panY;
  return { x, y };
}

function drawIsoBox(ctx, r, c, h, tileW, tileH, cx, cy, topCol, leftCol, rightCol) {
  const pTop = isoProject(r, c, h, tileW, tileH, cx, cy);
  const pRight = isoProject(r, c + 1, h, tileW, tileH, cx, cy);
  const pBottom = isoProject(r + 1, c + 1, h, tileW, tileH, cx, cy);
  const pLeft = isoProject(r + 1, c, h, tileW, tileH, cx, cy);

  const bRight = isoProject(r, c + 1, 0, tileW, tileH, cx, cy);
  const bBottom = isoProject(r + 1, c + 1, 0, tileW, tileH, cx, cy);
  const bLeft = isoProject(r + 1, c, 0, tileW, tileH, cx, cy);

  // Left face
  ctx.fillStyle = leftCol;
  ctx.beginPath();
  ctx.moveTo(pLeft.x, pLeft.y);
  ctx.lineTo(pBottom.x, pBottom.y);
  ctx.lineTo(bBottom.x, bBottom.y);
  ctx.lineTo(bLeft.x, bLeft.y);
  ctx.closePath();
  ctx.fill();

  // Right face
  ctx.fillStyle = rightCol;
  ctx.beginPath();
  ctx.moveTo(pRight.x, pRight.y);
  ctx.lineTo(pBottom.x, pBottom.y);
  ctx.lineTo(bBottom.x, bBottom.y);
  ctx.lineTo(bRight.x, bRight.y);
  ctx.closePath();
  ctx.fill();

  // Top face
  ctx.fillStyle = topCol;
  ctx.beginPath();
  ctx.moveTo(pTop.x, pTop.y);
  ctx.lineTo(pRight.x, pRight.y);
  ctx.lineTo(pBottom.x, pBottom.y);
  ctx.lineTo(pLeft.x, pLeft.y);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "rgba(0,0,0,0.18)";
  ctx.lineWidth = 0.7;
  ctx.stroke();
}

function renderCity() {
  if (!stateData) return;
  const canvas = document.getElementById("cityCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const rows = stateData.rows;
  const cols = stateData.cols;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#111318";
  ctx.fillRect(0, 0, W, H);

  if (camMode === "top") {
    const pad = 24;
    const cell = Math.min((W - pad * 2) / cols, (H - pad * 2) / rows) * zoom;
    const ox = (W - cols * cell) / 2 + panX;
    const oy = (H - rows * cell) / 2 + panY;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = String(stateData.grid[r][c]);
        const st = TERRAIN[val] || TERRAIN["0"];
        ctx.fillStyle = st.top;
        ctx.fillRect(ox + c * cell, oy + r * cell, cell, cell);
        ctx.strokeStyle = "rgba(0,0,0,0.22)";
        ctx.lineWidth = 0.6;
        ctx.strokeRect(ox + c * cell, oy + r * cell, cell, cell);
      }
    }

    // Avoid zones
    ctx.fillStyle = "rgba(234, 88, 12, 0.45)";
    for (const [ar, ac] of stateData.avoid_cells || []) {
      ctx.fillRect(ox + ac * cell, oy + ar * cell, cell, cell);
    }

    // Closures
    for (const cl of stateData.closures || []) {
      const [cr, cc] = cl.cell;
      ctx.fillStyle = cl.status === "ACTIVE" ? "#dc2626" : "#ea580c";
      ctx.fillRect(ox + cc * cell + 2, oy + cr * cell + 2, cell - 4, cell - 4);
    }

    // Planned path
    if (stateData.plan && stateData.plan.path && stateData.plan.path.length > 1) {
      ctx.beginPath();
      stateData.plan.path.forEach(([r, c], i) => {
        const x = ox + (c + 0.5) * cell;
        const y = oy + (r + 0.5) * cell;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = Math.max(2, cell * 0.16);
      ctx.stroke();
    }

    // Stops
    stateData.stops.forEach(([sr, sc], idx) => {
      const isDel = stateData.delivered.some(([dr, dc]) => dr === sr && dc === sc);
      const isSto = stateData.stolen.some(([tr, tc]) => tr === sr && tc === sc);
      ctx.fillStyle = isDel ? "#10b981" : isSto ? "#ef4444" : "#facc15";
      ctx.beginPath();
      ctx.arc(ox + (sc + 0.5) * cell, oy + (sr + 0.5) * cell, cell * 0.36, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#111318";
      ctx.font = `bold ${Math.max(10, cell * 0.45)}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(idx + 1), ox + (sc + 0.5) * cell, oy + (sr + 0.5) * cell);
    });

    // Rival
    const [rr, rc] = stateData.rival_pos;
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(ox + (rc + 0.5) * cell, oy + (rr + 0.5) * cell, cell * 0.4, 0, Math.PI * 2);
    ctx.fill();

    // Agent
    const [ar, ac] = stateData.agent_pos;
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(ox + (ac + 0.5) * cell, oy + (ar + 0.5) * cell, cell * 0.42, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.stroke();
    return;
  }

  // --- Isometric 3D View (Overview / Focus Agent / Focus Rival) ---
  const baseTileW = (Math.min(W, H * 1.65) / Math.max(rows, cols)) * 1.15;
  const tileW = baseTileW * zoom;
  const tileH = tileW * 0.5;
  let cx = W / 2;
  let cy = H / 2 - ((rows + cols) * tileH) / 4;

  if (camMode === "agent") {
    const [ar, ac] = stateData.agent_pos;
    const p = isoProject(ar, ac, 0, tileW, tileH, 0, 0);
    cx = W / 2 - p.x;
    cy = H / 2 - p.y;
  } else if (camMode === "rival") {
    const [rr, rc] = stateData.rival_pos;
    const p = isoProject(rr, rc, 0, tileW, tileH, 0, 0);
    cx = W / 2 - p.x;
    cy = H / 2 - p.y;
  }

  const avoidSet = new Set((stateData.avoid_cells || []).map(([r, c]) => `${r},${c}`));
  const closureMap = {};
  for (const cl of stateData.closures || []) {
    closureMap[`${cl.cell[0]},${cl.cell[1]}`] = cl;
  }

  // Painter's algorithm (back to front)
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const val = String(stateData.grid[r][c]);
      const st = TERRAIN[val] || TERRAIN["0"];
      const h = st.h * zoom * 0.72;
      drawIsoBox(ctx, r, c, h, tileW, tileH, cx, cy, st.top, st.left, st.right);

      const key = `${r},${c}`;
      if (avoidSet.has(key)) {
        drawIsoBox(ctx, r, c, h + 3 * zoom, tileW * 0.9, tileH * 0.9, cx, cy, "rgba(234,88,12,0.7)", "#9a3412", "#c2410c");
      }
      if (closureMap[key]) {
        const isAct = closureMap[key].status === "ACTIVE";
        drawIsoBox(
          ctx, r, c, h + 14 * zoom, tileW, tileH, cx, cy,
          isAct ? "#ef4444" : "#f97316",
          isAct ? "#991b1b" : "#9a3412",
          isAct ? "#b91c1c" : "#c2410c"
        );
      }
    }
  }

  // Planned path (amber glowing line)
  if (stateData.plan && stateData.plan.path && stateData.plan.path.length > 1) {
    ctx.beginPath();
    stateData.plan.path.forEach(([r, c], i) => {
      const p = isoProject(r + 0.5, c + 0.5, 11 * zoom, tileW, tileH, cx, cy);
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = Math.max(2.5, 3.2 * zoom);
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  // Delivery stops (3D beacons)
  stateData.stops.forEach(([sr, sc], idx) => {
    const isDel = stateData.delivered.some(([dr, dc]) => dr === sr && dc === sc);
    const isSto = stateData.stolen.some(([tr, tc]) => tr === sr && tc === sc);
    const col = isDel ? "#10b981" : isSto ? "#ef4444" : "#facc15";
    const p = isoProject(sr + 0.5, sc + 0.5, 22 * zoom, tileW, tileH, cx, cy);
    const b = isoProject(sr + 0.5, sc + 0.5, 6 * zoom, tileW, tileH, cx, cy);

    ctx.strokeStyle = col;
    ctx.lineWidth = Math.max(2, 3 * zoom);
    ctx.beginPath();
    ctx.moveTo(b.x, b.y);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();

    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(p.x, p.y, Math.max(6, 9 * zoom), 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#111318";
    ctx.font = `bold ${Math.max(9, 10 * zoom)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(idx + 1), p.x, p.y);
  });

  // Rival (3D crimson diamond)
  const [rr, rc] = stateData.rival_pos;
  const rp = isoProject(rr + 0.5, rc + 0.5, 16 * zoom, tileW, tileH, cx, cy);
  const rad = Math.max(8, 11 * zoom);
  ctx.fillStyle = "#ef4444";
  ctx.beginPath();
  ctx.moveTo(rp.x, rp.y - rad);
  ctx.lineTo(rp.x + rad, rp.y);
  ctx.lineTo(rp.x, rp.y + rad);
  ctx.lineTo(rp.x - rad, rp.y);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "#fee2e2";
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Agent (3D amber beacon sphere)
  const [ar, ac] = stateData.agent_pos;
  const ap = isoProject(ar + 0.5, ac + 0.5, 16 * zoom, tileW, tileH, cx, cy);
  ctx.fillStyle = "#f59e0b";
  ctx.beginPath();
  ctx.arc(ap.x, ap.y, Math.max(8, 11 * zoom), 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2.2;
  ctx.stroke();
}

// --- Pan & Zoom Controls ---
function bindCanvasInteractions() {
  const wrap = document.getElementById("cityCanvas");
  wrap.addEventListener("mousedown", (e) => {
    isDragging = true;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!isDragging) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    panX += (e.clientX - dragStartX) * dpr;
    panY += (e.clientY - dragStartY) * dpr;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    renderCity();
  });
  window.addEventListener("mouseup", () => { isDragging = false; });
  wrap.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoom = Math.max(0.55, Math.min(3.0, zoom * (e.deltaY < 0 ? 1.12 : 0.89)));
    renderCity();
  }, { passive: false });
}

// --- UI / API Logic ---
function getTimerLimit() {
  return Math.max(3, parseFloat(document.getElementById("pTimerLimit").value) || 10);
}
function updateClockDisplay() {
  const timerCard = document.getElementById("timerCard");
  document.getElementById("timerText").textContent = `${remainingSec.toFixed(1)}s`;
  timerCard.classList.toggle("urgent", remainingSec <= 2.0);
}
function startStepCountdown() {
  if (countdownTimer) clearInterval(countdownTimer);
  remainingSec = getTimerLimit();
  updateClockDisplay();
  countdownTimer = setInterval(async () => {
    remainingSec = Math.max(0, remainingSec - 0.1);
    updateClockDisplay();
    if (remainingSec <= 0) {
      remainingSec = getTimerLimit();
      if (isAutoPlaying) await stepSimulation();
    }
  }, 100);
}
function parseStops(text) {
  return text.split(";").map((s) => s.trim()).filter(Boolean).map((p) => {
    const parts = p.split(",").map((x) => parseInt(x.trim(), 10));
    if (parts.length !== 2 || parts.some(Number.isNaN)) {
      throw new Error(`Bad stop "${p}". Use: row,col; row,col; row,col`);
    }
    return parts;
  });
}
function gatherOverrides() {
  let stops = lastOverrides ? lastOverrides.STOPS : [];
  try { stops = parseStops(document.getElementById("pStops").value); } catch (err) { alert(err.message); }
  return {
    SEED: parseInt(document.getElementById("pSeed").value, 10),
    TURN_TIME_LIMIT_SEC: parseFloat(document.getElementById("pTimerLimit").value),
    SLIP_PROBABILITY: parseFloat(document.getElementById("pSlip").value),
    WEIGHTED_ASTAR_EPSILON: parseFloat(document.getElementById("pEps").value),
    RUSH_HOUR_MULTIPLIER: parseFloat(document.getElementById("pRushMult").value),
    RUSH_HOUR_CYCLE: parseInt(document.getElementById("pRushPeriod").value, 10),
    RUSH_HOUR_END: parseInt(document.getElementById("pRushDur").value, 10),
    ADVERSARY_SEARCH_DEPTH: parseInt(document.getElementById("pDepth").value, 10),
    LOCAL_GAME_WINDOW_RADIUS: parseInt(document.getElementById("pWindow").value, 10),
    STOPS: stops,
    TWIST_RIVAL: document.getElementById("pTwistRival").checked,
    TWIST_RUSH: document.getElementById("pTwistRush").checked,
    TWIST_CLOSURE: document.getElementById("pTwistClosure").checked,
  };
}
function updateUI(data) {
  stateData = data;
  document.getElementById("stampText").textContent = data.stamp;
  document.getElementById("eventBanner").textContent = data.last_event_log;
  document.getElementById("algoSelect").value = data.algorithm;

  if (data.overrides) {
    lastOverrides = data.overrides;
    document.getElementById("pSeed").value = data.overrides.SEED;
    document.getElementById("pTimerLimit").value = data.overrides.TURN_TIME_LIMIT_SEC;
    document.getElementById("pSlip").value = data.overrides.SLIP_PROBABILITY;
    document.getElementById("vSlip").textContent = data.overrides.SLIP_PROBABILITY;
    document.getElementById("pEps").value = data.overrides.WEIGHTED_ASTAR_EPSILON;
    document.getElementById("vEps").textContent = data.overrides.WEIGHTED_ASTAR_EPSILON;
    document.getElementById("pRushMult").value = data.overrides.RUSH_HOUR_MULTIPLIER;
    document.getElementById("vRushMult").textContent = data.overrides.RUSH_HOUR_MULTIPLIER;
    document.getElementById("pRushPeriod").value = data.overrides.RUSH_HOUR_CYCLE;
    document.getElementById("pRushDur").value = data.overrides.RUSH_HOUR_END;
    document.getElementById("pDepth").value = data.overrides.ADVERSARY_SEARCH_DEPTH;
    document.getElementById("pWindow").value = data.overrides.LOCAL_GAME_WINDOW_RADIUS;
    if (document.activeElement.id !== "pStops") {
      document.getElementById("pStops").value = data.overrides.STOPS.map((s) => `${s[0]},${s[1]}`).join("; ");
    }
    document.getElementById("pTwistRival").checked = data.overrides.TWIST_RIVAL;
    document.getElementById("pTwistRush").checked = data.overrides.TWIST_RUSH;
    document.getElementById("pTwistClosure").checked = data.overrides.TWIST_CLOSURE;
  }

  document.getElementById("mStep").textContent = data.t;
  document.getElementById("mRush").textContent = data.rush_hour ? `RUSH (${data.overrides.RUSH_HOUR_MULTIPLIER}x)` : "Normal (1x)";
  document.getElementById("mRush").className = data.rush_hour ? "m-val bad" : "m-val good";
  document.getElementById("mCost").textContent = data.total_cost;
  document.getElementById("mSlips").textContent = data.slip_count;
  document.getElementById("mDelivered").textContent = `${data.delivered.length} / ${data.stops.length}`;
  document.getElementById("mStolen").textContent = `${data.stolen.length} / ${data.stops.length}`;
  document.getElementById("mPlanCost").textContent = data.plan.cost;
  document.getElementById("mNodes").textContent = data.plan.nodes_expanded;
  renderCity();
}

async function apiPost(endpoint, payload = {}) {
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  let data = null;
  try { data = await res.json(); } catch (_) {}
  if (!res.ok || !data || data.error) {
    alert((data && data.error) || `Request failed (HTTP ${res.status})`);
    return null;
  }
  updateUI(data);
  return data;
}
async function stepSimulation() {
  if (isStepping) return;
  isStepping = true;
  try {
    remainingSec = getTimerLimit();
    updateClockDisplay();
    await apiPost("/api/step", { overrides: gatherOverrides() });
  } finally { isStepping = false; }
}
async function loadProjectSummary() {
  const el = document.getElementById("projectPanel");
  try {
    const res = await fetch("/api/project_results");
    const data = await res.json();
    const parts = [];
    if (data.task1 && data.task1.tournament) {
      const t = data.task1.tournament;
      parts.push(`<div class="proj-card"><strong>Task 1 — Rival Agent</strong><br/>30-game W/D/L: <b>${t.wins}/${t.draws}/${t.losses}</b> (${t.win_rate_pct}% win)<br/>Mean cost: <b>${t.mean_cost} ± ${t.mean_cost_ci95_half}</b> | Slip replans: <b>${t.mean_slip_replans}</b></div>`);
    }
    if (data.task2 && data.task2.results) {
      const rows = data.task2.results.map((r) => `${r.instance} · ${r.method}: <b>${r.solved ? "Solved" : "Failed"}</b> (${r.runtime_ms} ms)`).join("<br/>");
      parts.push(`<div class="proj-card"><strong>Task 2 — Fleet Scheduling (CSP)</strong><br/>${rows}</div>`);
    }
    if (data.task3 && data.task3.route_comparison) {
      const rc = data.task3.route_comparison;
      parts.push(`<div class="proj-card"><strong>Task 3 — Delivery Risk (BN)</strong><br/>High-risk P(delay): <b>${rc.p_delay_high_risk}</b> (${rc.risk_multiplier}x)<br/>Route changed: <b>${rc.route_changed}</b> (${rc.baseline_cost} → ${rc.risk_aware_cost})</div>`);
    }
    if (data.task4 && data.task4.ablation_summary) {
      const s = data.task4.ablation_summary;
      const rows = ["C0", "C1", "C2"].filter((k) => s[k]).map((k) => `<b>${k}</b>: On-Time ${s[k].on_time_mean}% · Cost ${s[k].cost_mean} · Int. ${s[k].interceptions_mean}`).join("<br/>");
      parts.push(`<div class="proj-card"><strong>Task 4 — Integrated Comparison (10 Days)</strong><br/>${rows}</div>`);
    }
    el.innerHTML = parts.length ? parts.join("") : "No task1–task4 JSON files found. Run <code>python run_all.py</code>.";
  } catch (err) { el.textContent = "Failed to load project results."; }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".cam-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    camMode = btn.dataset.cam;
    panX = 0; panY = 0;
    zoom = (camMode === "agent" || camMode === "rival") ? 1.8 : 1.0;
    document.querySelectorAll(".cam-btn").forEach((b) => b.classList.toggle("active", b === btn));
    renderCity();
  });
});

document.getElementById("btnStep").addEventListener("click", stepSimulation);
document.getElementById("btnPlay").addEventListener("click", (e) => {
  isAutoPlaying = !isAutoPlaying;
  e.target.textContent = isAutoPlaying ? "Pause" : "Auto-Play";
  if (isAutoPlaying) { remainingSec = getTimerLimit(); updateClockDisplay(); }
});
document.getElementById("btnReset").addEventListener("click", async () => {
  isAutoPlaying = false;
  document.getElementById("btnPlay").textContent = "Auto-Play";
  await apiPost("/api/reset", { overrides: gatherOverrides() });
});
document.getElementById("algoSelect").addEventListener("change", async (e) => {
  await apiPost("/api/plan", { algorithm: e.target.value, overrides: gatherOverrides() });
});
document.getElementById("btnApplyParams").addEventListener("click", async () => {
  await apiPost("/api/plan", { algorithm: document.getElementById("algoSelect").value, overrides: gatherOverrides() });
});
document.getElementById("btnResetWithParams").addEventListener("click", async () => {
  await apiPost("/api/reset", { overrides: gatherOverrides() });
});
document.getElementById("btnRestoreDefaults").addEventListener("click", async () => {
  isAutoPlaying = false;
  document.getElementById("btnPlay").textContent = "Auto-Play";
  await apiPost("/api/restore_defaults", {});
});
[["pSlip", "vSlip"], ["pEps", "vEps"], ["pRushMult", "vRushMult"]].forEach(([i, l]) => {
  document.getElementById(i).addEventListener("input", (e) => { document.getElementById(l).textContent = e.target.value; });
});
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("dispatchInput").value = chip.dataset.prompt;
    document.getElementById("btnDispatch").click();
  });
});
document.getElementById("btnDispatch").addEventListener("click", async () => {
  const input = document.getElementById("dispatchInput");
  const instruction = input.value.trim();
  if (!instruction) return;
  document.getElementById("taoOutput").textContent = "Running ReAct Sense -> Reason -> Act loop...";
  const data = await apiPost("/api/dispatch", { instruction });
  if (data && data.dispatch_result) {
    document.getElementById("taoOutput").textContent = JSON.stringify(data.dispatch_result, null, 2);
  }
});

window.addEventListener("resize", resizeCanvas);
(async function init() {
  bindCanvasInteractions();
  resizeCanvas();
  const res = await fetch("/api/state");
  const initialData = await res.json();
  updateUI(initialData);
  await loadProjectSummary();
  startStepCountdown();
})();