let stateData = null;
let isAutoPlaying = false; // Do NOT run until user clicks Auto-Play
let isStepping = false;
let countdownTimer = null;
let remainingSec = 0.5;
let lastOverrides = null;
const activityEntries = [];

let camMode = "overview";
let zoom = 1.0;
let panX = 0;
let panY = 0;
// Starts matching the original (non-reversed) isometric view
let rotXDeg = 35; // Pitch (X-axis)
let rotYDeg = 0;  // Yaw (Y-axis)
let rotZDeg = 0;  // Roll (Z-axis)

let isDragging = false;
let dragMode = "rotate"; // "rotate" | "pan"
let dragStartX = 0;
let dragStartY = 0;
let renderQueued = false;

const MIN_TIMER_SEC = 0.1;
const DEFAULT_TIMER_SEC = 0.5;

const TERRAIN = {
  "-1": { top: "#2c313c", left: "#1c2028", right: "#232732", h: 1.45 },
  "0":  { top: "#5c6370", left: "#3e4451", right: "#4b5260", h: 0.32 },
  "1":  { top: "#3b7a57", left: "#27523a", right: "#316649", h: 0.42 },
  "2":  { top: "#8b6343", left: "#63452e", right: "#755337", h: 0.28 },
  "3":  { top: "#3b82a6", left: "#255873", right: "#2f6d8d", h: 0.20 },
};

function requestRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    renderCity();
  });
}

function addLog(msg) {
  const ts = new Date().toLocaleTimeString();
  activityEntries.unshift(`[${ts}] ${msg}`);
  if (activityEntries.length > 40) activityEntries.pop();
  const el = document.getElementById("activityLog");
  if (el) {
    el.style.display = "block";
    el.innerHTML = activityEntries.map((line) => `<div>${line}</div>`).join("");
  }
}

function setStatus(label, detail) {
  const sEl = document.getElementById("simStatusLabel");
  const dEl = document.getElementById("simDetailLine");
  if (sEl) sEl.textContent = label;
  if (dEl && detail !== undefined) dEl.textContent = detail;
}

function syncAngleSliders() {
  const sx = document.getElementById("rotX");
  const sy = document.getElementById("rotY");
  const sz = document.getElementById("rotZ");
  if (sx) sx.value = Math.round(rotXDeg);
  if (sy) sy.value = Math.round(rotYDeg);
  if (sz) sz.value = Math.round(rotZDeg);
}

function resizeCanvas() {
  const canvas = document.getElementById("cityCanvas");
  const parent = canvas.parentElement;
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5); // Cap DPR to keep rendering smooth
  canvas.width = Math.max(100, parent.clientWidth * dpr);
  canvas.height = Math.max(100, parent.clientHeight * dpr);
  if (stateData) requestRender();
}

// Fast 3D isometric-oriented projection: rotY=0 matches the original (c - r, c + r) view
function makeProjector(W, H, rows, cols) {
  const rx = (rotXDeg * Math.PI) / 180;
  const ry = ((rotYDeg + 45) * Math.PI) / 180; // +45 deg aligns to original isometric corner
  const rz = (rotZDeg * Math.PI) / 180;

  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  let targetX = 0, targetZ = 0;
  if (camMode === "agent" && stateData) {
    targetX = stateData.agent_pos[1] - cols / 2 + 0.5;
    targetZ = stateData.agent_pos[0] - rows / 2 + 0.5;
  } else if (camMode === "rival" && stateData) {
    targetX = stateData.rival_pos[1] - cols / 2 + 0.5;
    targetZ = stateData.rival_pos[0] - rows / 2 + 0.5;
  }

  const baseScale = Math.min(W, H) * 0.032 * zoom;

  return function project(r, c, y = 0) {
    const x = (c - cols / 2) - targetX;
    const z = (r - rows / 2) - targetZ;

    // Yaw (Y)
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;

    // Pitch (X)
    const y2 = y * cx - z1 * sx;
    const z2 = y * sx + z1 * cx;

    // Roll (Z)
    const x3 = x1 * cz - y2 * sz;
    const y3 = x1 * sz + y2 * cz;

    return {
      x: W / 2 + x3 * baseScale + panX,
      y: H / 2 - y3 * baseScale + panY,
      depth: z2,
    };
  };
}

function drawQuad(ctx, p0, p1, p2, p3, fill) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.lineTo(p3.x, p3.y);
  ctx.closePath();
  ctx.fill();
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

  ctx.fillStyle = "#111318";
  ctx.fillRect(0, 0, W, H);

  const project = makeProjector(W, H, rows, cols);
  const avoidSet = new Set((stateData.avoid_cells || []).map(([r, c]) => `${r},${c}`));
  const closureMap = {};
  for (const cl of stateData.closures || []) {
    closureMap[`${cl.cell[0]},${cl.cell[1]}`] = cl;
  }

  // Sort cells back-to-front by center depth
  const cells = new Array(rows * cols);
  let idx = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      cells[idx++] = { r, c, depth: project(r + 0.5, c + 0.5, 0).depth };
    }
  }
  cells.sort((a, b) => a.depth - b.depth);

  ctx.strokeStyle = "rgba(0,0,0,0.18)";
  ctx.lineWidth = 0.6;

  for (let i = 0; i < cells.length; i++) {
    const { r, c } = cells[i];
    const val = String(stateData.grid[r][c]);
    const st = TERRAIN[val] || TERRAIN["0"];
    const key = `${r},${c}`;
    const isCl = !!closureMap[key];
    const isAvoid = avoidSet.has(key);

    let h = st.h;
    let topCol = st.top;
    let sideL = st.left;
    let sideR = st.right;

    if (isAvoid) {
      h += 0.25;
      topCol = "rgba(234,88,12,0.85)";
      sideL = "#9a3412";
      sideR = "#c2410c";
    }
    if (isCl) {
      const act = closureMap[key].status === "ACTIVE";
      h += 0.85;
      topCol = act ? "#ef4444" : "#f97316";
      sideL = act ? "#991b1b" : "#9a3412";
      sideR = act ? "#b91c1c" : "#c2410c";
    }

    const t0 = project(r, c, h);
    const t1 = project(r, c + 1, h);
    const t2 = project(r + 1, c + 1, h);
    const t3 = project(r + 1, c, h);

    // Draw only the two front-facing sides (cuts draw calls in half = much smoother)
    const b1 = project(r, c + 1, 0);
    const b2 = project(r + 1, c + 1, 0);
    const b3 = project(r + 1, c, 0);

    drawQuad(ctx, t3, t2, b2, b3, sideL);
    drawQuad(ctx, t1, t2, b2, b1, sideR);
    drawQuad(ctx, t0, t1, t2, t3, topCol);
  }

  // Planned path
  if (stateData.plan && stateData.plan.path && stateData.plan.path.length > 1) {
    ctx.beginPath();
    stateData.plan.path.forEach(([r, c], i) => {
      const p = project(r + 0.5, c + 0.5, 0.72);
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = Math.max(2.2, 2.8 * zoom);
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  // Live Alpha-Beta Lookahead Principal Variation (dashed cyan for Agent, dashed pink for Rival)
  if (stateData.lookahead && stateData.lookahead.agent_pv && stateData.lookahead.agent_pv.length > 1) {
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    stateData.lookahead.agent_pv.forEach(([r, c], i) => {
      const p = project(r + 0.5, c + 0.5, 0.95);
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = Math.max(2.0, 2.4 * zoom);
    ctx.stroke();

    if (stateData.lookahead.rival_pv && stateData.lookahead.rival_pv.length > 1) {
      ctx.beginPath();
      stateData.lookahead.rival_pv.forEach(([r, c], i) => {
        const p = project(r + 0.5, c + 0.5, 0.95);
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = Math.max(1.8, 2.0 * zoom);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Delivery stops
  stateData.stops.forEach(([sr, sc], i) => {
    const isDel = stateData.delivered.some(([dr, dc]) => dr === sr && dc === sc);
    const isSto = stateData.stolen.some(([tr, tc]) => tr === sr && tc === sc);
    const col = isDel ? "#10b981" : isSto ? "#ef4444" : "#facc15";
    const base = project(sr + 0.5, sc + 0.5, 0.4);
    const top = project(sr + 0.5, sc + 0.5, 1.85);

    ctx.strokeStyle = col;
    ctx.lineWidth = Math.max(2, 2.5 * zoom);
    ctx.beginPath();
    ctx.moveTo(base.x, base.y);
    ctx.lineTo(top.x, top.y);
    ctx.stroke();

    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(top.x, top.y, Math.max(7, 9 * zoom), 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#111318";
    ctx.font = `bold ${Math.max(9, 10 * zoom)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(i + 1), top.x, top.y);
  });

  // Rival (red diamond)
  const [rr, rc] = stateData.rival_pos;
  const rp = project(rr + 0.5, rc + 0.5, 1.0);
  const rad = Math.max(8, 10 * zoom);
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

  // Agent (amber sphere)
  const [ar, ac] = stateData.agent_pos;
  const ap = project(ar + 0.5, ac + 0.5, 1.0);
  ctx.fillStyle = "#f59e0b";
  ctx.beginPath();
  ctx.arc(ap.x, ap.y, Math.max(8, 10.5 * zoom), 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2.2;
  ctx.stroke();
}

function bindCanvasInteractions() {
  const wrap = document.getElementById("cityCanvas");
  wrap.addEventListener("contextmenu", (e) => e.preventDefault());
  wrap.addEventListener("mousedown", (e) => {
    isDragging = true;
    dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "rotate";
    dragStartX = e.clientX;
    dragStartY = e.clientY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!isDragging) return;
    const dx = e.clientX - dragStartX;
    const dy = e.clientY - dragStartY;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    if (dragMode === "pan") {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      panX += dx * dpr;
      panY += dy * dpr;
    } else {
      rotYDeg = ((rotYDeg - dx * 0.45 + 180) % 360) - 180;
      rotXDeg = Math.max(-85, Math.min(85, rotXDeg - dy * 0.4));
      syncAngleSliders();
    }
    requestRender();
  });
  window.addEventListener("mouseup", () => { isDragging = false; });
  wrap.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoom = Math.max(0.45, Math.min(3.5, zoom * (e.deltaY < 0 ? 1.12 : 0.89)));
    requestRender();
  }, { passive: false });

  ["rotX", "rotY", "rotZ"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("input", () => {
      rotXDeg = parseFloat(document.getElementById("rotX").value);
      rotYDeg = parseFloat(document.getElementById("rotY").value);
      rotZDeg = parseFloat(document.getElementById("rotZ").value);
      requestRender();
    });
  });

  const btnResetCam = document.getElementById("btnResetCam");
  if (btnResetCam) {
    btnResetCam.addEventListener("click", () => {
      rotXDeg = 35;
      rotYDeg = 0;
      rotZDeg = 0;
      panX = 0;
      panY = 0;
      zoom = 1.0;
      syncAngleSliders();
      requestRender();
    });
  }
}

function getTimerLimit() {
  const el = document.getElementById("pTimerLimit");
  const v = el ? parseFloat(el.value) : DEFAULT_TIMER_SEC;
  return Math.max(MIN_TIMER_SEC, Number.isFinite(v) ? v : DEFAULT_TIMER_SEC);
}

function updateClockDisplay() {
  const timerCard = document.getElementById("timerCard");
  const timerText = document.getElementById("timerText");
  if (timerText) timerText.textContent = `${remainingSec.toFixed(1)}s`;
  if (timerCard) timerCard.classList.toggle("urgent", isAutoPlaying && remainingSec <= 0.2);
}

function startStepCountdown() {
  if (countdownTimer) clearInterval(countdownTimer);
  remainingSec = getTimerLimit();
  updateClockDisplay();
  countdownTimer = setInterval(async () => {
    if (!isAutoPlaying || isStepping) return;
    remainingSec = Math.max(0, remainingSec - 0.1);
    updateClockDisplay();
    if (remainingSec <= 0) {
      remainingSec = getTimerLimit();
      await stepSimulation();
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
  const laBox = document.getElementById("oelLookaheadBox");
  if (laBox && data.lookahead) {
    const la = data.lookahead;
    const moves = (la.plies || []).map((pl) => `${pl.actor.startsWith("A") ? "A" : "R"}${pl.ply}:(${pl.move[0]},${pl.move[1]})`).join(" → ");
    laBox.innerHTML = `<strong>Alpha-Beta Lookahead (Depth ${la.depth})</strong>Score: <b>${la.score}</b> · Nodes: <b>${la.nodes}</b> · Cutoffs: <b>${la.cutoffs}</b> (${la.runtime_ms} ms)<br/><span style="color:#a1a1aa;">${moves}</span>`;
  }
  requestRender();

  const done = data.delivered.length + data.stolen.length >= data.stops.length;
  if (done) {
    isAutoPlaying = false;
    document.getElementById("btnPlay").textContent = "Auto-Play";
    setStatus("COMPLETE", "All parcels resolved. Click Reset to run again.");
  }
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
    const errMsg = (data && data.error) || `Request failed (HTTP ${res.status})`;
    addLog(`ERROR: ${errMsg}`);
    setStatus("ERROR", errMsg);
    return null;
  }
  updateUI(data);
  return data;
}

async function stepSimulation() {
  if (isStepping) return;
  isStepping = true;
  const t0 = performance.now();
  try {
    setStatus("STEPPING", `Calling planner [${stateData ? stateData.algorithm : "..."}]...`);
    remainingSec = getTimerLimit();
    updateClockDisplay();
    const data = await apiPost("/api/step", { overrides: gatherOverrides() });
    if (data) {
      const ms = Math.round(performance.now() - t0);
      addLog(`${data.last_event_log} (${ms} ms)`);
      if (isAutoPlaying) setStatus("RUNNING", `Next step in ${getTimerLimit().toFixed(1)}s`);
      else setStatus("PAUSED", data.last_event_log);
    }
  } finally {
    isStepping = false;
  }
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
  } catch (err) {
    el.textContent = "Failed to load project results.";
  }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".cam-btn[data-cam]").forEach((btn) => {
  btn.addEventListener("click", () => {
    camMode = btn.dataset.cam;
    panX = 0;
    panY = 0;
    if (camMode === "top") {
      rotXDeg = 85;
      rotYDeg = -45;
      rotZDeg = 0;
      zoom = 1.0;
    } else if (camMode === "overview") {
      rotXDeg = 35;
      rotYDeg = 0;
      rotZDeg = 0;
      zoom = 1.0;
    } else {
      rotXDeg = 38;
      rotYDeg = 0;
      rotZDeg = 0;
      zoom = 1.85;
    }
    syncAngleSliders();
    document.querySelectorAll(".cam-btn[data-cam]").forEach((b) => b.classList.toggle("active", b === btn));
    requestRender();
  });
});

document.getElementById("btnStep").addEventListener("click", stepSimulation);
document.getElementById("btnPlay").addEventListener("click", (e) => {
  isAutoPlaying = !isAutoPlaying;
  e.target.textContent = isAutoPlaying ? "Pause" : "Auto-Play";
  setStatus(isAutoPlaying ? "RUNNING" : "PAUSED", isAutoPlaying ? `Auto-Play active (every ${getTimerLimit().toFixed(1)}s)` : "Paused by user");
  addLog(isAutoPlaying ? "Auto-Play started." : "Auto-Play paused.");
  if (isAutoPlaying) {
    remainingSec = getTimerLimit();
    updateClockDisplay();
  }
});
document.getElementById("btnReset").addEventListener("click", async () => {
  isAutoPlaying = false;
  document.getElementById("btnPlay").textContent = "Auto-Play";
  setStatus("RESETTING", "Rebuilding environment...");
  const data = await apiPost("/api/reset", { overrides: gatherOverrides() });
  if (data) {
    addLog("Environment reset to t=0.");
    setStatus("PAUSED", "Reset complete. Click Auto-Play or Step +1.");
  }
});
document.getElementById("algoSelect").addEventListener("change", async (e) => {
  setStatus("PLANNING", `Switching planner to ${e.target.value}...`);
  const data = await apiPost("/api/plan", { algorithm: e.target.value, overrides: gatherOverrides() });
  if (data) {
    addLog(data.last_event_log);
    setStatus(isAutoPlaying ? "RUNNING" : "PAUSED", data.last_event_log);
  }
});
document.getElementById("btnApplyParams").addEventListener("click", async () => {
  setStatus("PLANNING", "Applying parameters & replanning...");
  const data = await apiPost("/api/plan", { algorithm: document.getElementById("algoSelect").value, overrides: gatherOverrides() });
  if (data) addLog(data.last_event_log);
});
document.getElementById("btnResetWithParams").addEventListener("click", async () => {
  const data = await apiPost("/api/reset", { overrides: gatherOverrides() });
  if (data) addLog("Reset with custom parameters.");
});
document.getElementById("btnRestoreDefaults").addEventListener("click", async () => {
  isAutoPlaying = false;
  document.getElementById("btnPlay").textContent = "Auto-Play";
  const data = await apiPost("/api/restore_defaults", {});
  if (data) addLog("Restored default parameters.");
});
[["pSlip", "vSlip"], ["pEps", "vEps"], ["pRushMult", "vRushMult"]].forEach(([i, l]) => {
  document.getElementById(i).addEventListener("input", (e) => {
    document.getElementById(l).textContent = e.target.value;
  });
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
    addLog(`Dispatcher [${data.dispatch_result.status}]: ${instruction}`);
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
  setStatus("PAUSED", "Ready. Click Auto-Play or Step +1 to start.");
})();