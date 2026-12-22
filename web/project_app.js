/* Dedicated Semester Project Control Tower Frontend (Modes: Fleet, Weather BN, 5-Step Lookahead, Project Viva, 4-Tool Dispatch) */

let projData = null;
let projAutoPlaying = false;
let projBusy = false;
let projTimer = null;
let projCamMode = "overview";
let projRotX = 35;
let projRotY = 0;
let projZoom = 1.0;
let projPanX = 0;
let projPanY = 0;
let pDragging = false;
let pDragMode = "rotate";
let pStartX = 0;
let pStartY = 0;
let projRenderQueued = false;

const P_TERRAIN = {
  "-1": { top: "#2c313c", left: "#1c2028", right: "#232732", h: 1.4 },
  "0":  { top: "#5c6370", left: "#3e4451", right: "#4b5260", h: 0.30 },
  "1":  { top: "#3b7a57", left: "#27523a", right: "#316649", h: 0.40 },
  "2":  { top: "#8b6343", left: "#63452e", right: "#755337", h: 0.26 },
  "3":  { top: "#3b82a6", left: "#255873", right: "#2f6d8d", h: 0.18 },
};

function pRequestRender() {
  if (projRenderQueued) return;
  projRenderQueued = true;
  requestAnimationFrame(() => {
    projRenderQueued = false;
    renderProjectCity();
  });
}

function pResizeCanvas() {
  const canvas = document.getElementById("projCanvas");
  if (!canvas || !canvas.parentElement) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const w = canvas.parentElement.clientWidth;
  const h = canvas.parentElement.clientHeight;
  if (w > 50 && h > 50) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    if (projData) pRequestRender();
  }
}

function makeProjProjector(W, H, rows, cols) {
  const rx = (projRotX * Math.PI) / 180;
  const ry = ((projRotY + 45) * Math.PI) / 180;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const baseScale = Math.min(W, H) * 0.032 * projZoom;

  return function project(r, c, y = 0) {
    const x = c - cols / 2;
    const z = r - rows / 2;
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cx - z1 * sx;
    const z2 = y * sx + z1 * cx;
    return {
      x: W / 2 + x1 * baseScale + projPanX,
      y: H / 2 - y2 * baseScale + projPanY,
      depth: z2,
    };
  };
}

function pDrawQuad(ctx, p0, p1, p2, p3, fill) {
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

function renderProjectCity() {
  if (!projData) return;
  const canvas = document.getElementById("projCanvas");
  if (!canvas || canvas.width < 10) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const rows = projData.rows;
  const cols = projData.cols;

  ctx.fillStyle = "#111318";
  ctx.fillRect(0, 0, W, H);

  const project = makeProjProjector(W, H, rows, cols);
  const riskSet = new Set((projData.weather.risk_cells || []).map(([r, c]) => `${r},${c}`));
  const pDelay = projData.weather.p_delay || 0;
  const isC2 = projData.params.config_mode === "C2";

  const cells = new Array(rows * cols);
  let idx = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      cells[idx++] = { r, c, depth: project(r + 0.5, c + 0.5, 0).depth };
    }
  }
  cells.sort((a, b) => a.depth - b.depth);

  ctx.strokeStyle = "rgba(0,0,0,0.2)";
  ctx.lineWidth = 0.6;

  for (let i = 0; i < cells.length; i++) {
    const { r, c } = cells[i];
    const val = String(projData.grid[r][c]);
    const st = P_TERRAIN[val] || P_TERRAIN["0"];
    const inRisk = riskSet.has(`${r},${c}`);

    let h = st.h;
    let topCol = st.top;
    let sideL = st.left;
    let sideR = st.right;

    if (inRisk && pDelay > 0.15) {
      const alpha = Math.min(0.88, 0.35 + pDelay * 0.65);
      h += isC2 ? 0.35 : 0.15;
      topCol = `rgba(239, 68, 68, ${alpha.toFixed(2)})`;
      sideL = "#7f1d1d";
      sideR = "#991b1b";
    }

    const t0 = project(r, c, h);
    const t1 = project(r, c + 1, h);
    const t2 = project(r + 1, c + 1, h);
    const t3 = project(r + 1, c, h);
    const b1 = project(r, c + 1, 0);
    const b2 = project(r + 1, c + 1, 0);
    const b3 = project(r + 1, c, 0);

    pDrawQuad(ctx, t3, t2, b2, b3, sideL);
    pDrawQuad(ctx, t1, t2, b2, b1, sideR);
    pDrawQuad(ctx, t0, t1, t2, t3, topCol);
  }

  // Subtle rain tint overlay when weather=1
  if (projData.weather.weather === 1) {
    ctx.fillStyle = "rgba(56, 189, 248, 0.06)";
    ctx.fillRect(0, 0, W, H);
  }

  // Depot marker
  const [dr, dc] = projData.start;
  const dp = project(dr + 0.5, dc + 0.5, 0.6);
  ctx.fillStyle = "#e2e8f0";
  ctx.beginPath();
  ctx.rect(dp.x - 6 * projZoom, dp.y - 6 * projZoom, 12 * projZoom, 12 * projZoom);
  ctx.fill();
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Draw all 4 vehicles' planned A* routes
  (projData.vehicles || []).forEach((v) => {
    if (v.route && v.route.length > 1) {
      ctx.beginPath();
      v.route.forEach(([r, c], i) => {
        const pt = project(r + 0.5, c + 0.5, 0.68 + v.id * 0.05);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.strokeStyle = v.color;
      ctx.globalAlpha = 0.85;
      ctx.lineWidth = Math.max(2.0, 2.5 * projZoom);
      ctx.lineJoin = "round";
      ctx.stroke();
      ctx.globalAlpha = 1.0;
    }

    // Target parcel pin
    if (v.target) {
      const tp = project(v.target[0] + 0.5, v.target[1] + 0.5, 0.9);
      ctx.fillStyle = v.color;
      ctx.beginPath();
      ctx.arc(tp.x, tp.y, Math.max(4.5, 5.5 * projZoom), 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  });

  // Draw 5-step Alpha-Beta Lookahead PV if enabled
  const chkPV = document.getElementById("chkShowPV");
  if ((!chkPV || chkPV.checked) && projData.lookahead) {
    const la = projData.lookahead;
    ctx.save();
    ctx.setLineDash([7, 4]);
    if (la.agent_pv && la.agent_pv.length > 1) {
      ctx.beginPath();
      la.agent_pv.forEach(([r, c], i) => {
        const pt = project(r + 0.5, c + 0.5, 1.15);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = Math.max(2.2, 2.6 * projZoom);
      ctx.stroke();
      // Number the agent PV steps
      la.agent_pv.slice(1).forEach(([r, c], i) => {
        const pt = project(r + 0.5, c + 0.5, 1.35);
        ctx.fillStyle = "#083344";
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, Math.max(6, 7 * projZoom), 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#22d3ee";
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = "#67e8f9";
        ctx.font = `bold ${Math.max(8, 9 * projZoom)}px sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i * 2 + 1), pt.x, pt.y);
      });
    }
    if (la.rival_pv && la.rival_pv.length > 1) {
      ctx.beginPath();
      la.rival_pv.forEach(([r, c], i) => {
        const pt = project(r + 0.5, c + 0.5, 1.12);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = Math.max(2.0, 2.2 * projZoom);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Draw Rival (red diamond)
  const [rr, rc] = projData.rival_pos;
  const rp = project(rr + 0.5, rc + 0.5, 1.15);
  const rad = Math.max(8, 9.5 * projZoom);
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

  // Draw all 4 Vehicles on top with labels V0..V3
  (projData.vehicles || []).forEach((v) => {
    const [vr, vc] = v.pos;
    const vp = project(vr + 0.5, vc + 0.5, 1.4 + v.id * 0.12);
    const vrRad = Math.max(9.5, 11 * projZoom);
    ctx.fillStyle = v.status === "BREAKDOWN" ? "#7f1d1d" : v.color;
    ctx.beginPath();
    ctx.arc(vp.x, vp.y, vrRad, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = v.status === "BREAKDOWN" ? "#fca5a5" : "#0f172a";
    ctx.lineWidth = 2.0;
    ctx.stroke();
    ctx.fillStyle = v.status === "BREAKDOWN" ? "#fff" : "#0f172a";
    ctx.font = `bold ${Math.max(8.5, 9.5 * projZoom)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(v.status === "BREAKDOWN" ? "✕" : v.name, vp.x, vp.y);
  });
}

function updateProjectUI(data, syncInputs = false) {
  projData = data;
  document.getElementById("projSlotBadge").textContent = `Slot ${data.slot}/${data.num_slots - 1}`;
  document.getElementById("projConfigTop").value = data.params.config_mode;

  // Metrics
  document.getElementById("pmOnTime").textContent = `${data.metrics.on_time_pct.toFixed(1)}%`;
  document.getElementById("pmCost").textContent = data.metrics.total_cost;
  document.getElementById("pmDelivered").textContent = `${data.metrics.delivered} / ${data.metrics.total_parcels}`;
  document.getElementById("pmIntercept").textContent = data.metrics.interceptions;

  // Weather overlay badge
  const w = data.weather;
  const ov = document.getElementById("weatherOverlay");
  ov.classList.toggle("high-risk", w.p_delay >= 0.5);
  ov.innerHTML = `<strong>${w.weather ? "🌧" : "☀"} ${w.label}</strong><br/>P(delay) = <b>${w.p_delay.toFixed(4)}</b> &nbsp;|&nbsp; Mult = <b>${w.risk_multiplier.toFixed(2)}×</b> (${data.params.config_mode})`;

  // Banner
  const latest = (data.event_log && data.event_log[0]) || "Project Control Tower ready";
  document.getElementById("projEventBanner").textContent = latest;

  // Vehicles list
  const vList = document.getElementById("vehList");
  vList.innerHTML = data.vehicles.map((v) => {
    const bCls = v.status === "BREAKDOWN" ? "broken" : (v.status.startsWith("IDLE") ? "idle" : "");
    const caps = v.capabilities.map((c) => c.replace("cold_chain", "cold").replace("standard", "std").replace("hazmat", "haz")).join(", ");
    return `<div class="veh-card" style="border-left-color:${v.color};">
      <div class="veh-head">
        <span><b style="color:${v.color};">${v.name}</b> &nbsp;(${caps})</span>
        <span class="veh-badge ${bCls}">${v.status}</span>
      </div>
      <div style="color:#a1a1aa;display:flex;justify-content:space-between;">
        <span>Load: <b style="color:#f4f4f5;">${v.slot_load}/${v.capacity}</b> · Total: ${v.total_assigned}</span>
        <span>Route cost: <b style="color:#f4f4f5;">${v.route_cost}</b></span>
      </div>
    </div>`;
  }).join("");

  // CSP matrix
  const sv = data.solver;
  document.getElementById("cspSolverTag").textContent = `${sv.status} (${sv.runtime_ms}ms, c=${sv.conflicts})`;
  const nSlots = data.num_slots;
  let th = "<tr><th>V</th>";
  for (let s = 0; s < nSlots; s++) {
    th += `<th class="${s === data.slot ? "cur-slot" : ""}">${s}</th>`;
  }
  th += "</tr>";
  const tb = data.schedule_matrix.map((row) => {
    let tds = `<td><b style="color:${row.color};">${row.name}</b></td>`;
    row.slots.forEach((cell) => {
      const ratio = Math.min(1, cell.count / Math.max(1, row.capacity));
      const bg = cell.count === 0 ? "transparent" : `rgba(6, 182, 212, ${(0.18 + ratio * 0.65).toFixed(2)})`;
      tds += `<td class="csp-cell ${cell.slot === data.slot ? "cur-slot" : ""}" style="background:${bg};" title="Std:${cell.std} Cold:${cell.cold} Haz:${cell.haz}">${cell.count || "·"}</td>`;
    });
    return `<tr>${tds}</tr>`;
  }).join("");
  document.getElementById("cspMatrix").innerHTML = `<table class="csp-table"><thead>${th}</thead><tbody>${tb}</tbody></table>`;

  // Event log
  document.getElementById("projEventLog").innerHTML = (data.event_log || []).map((l) => `<div>${l}</div>`).join("");

  // Weather BN tab
  document.getElementById("bnDelayVal").textContent = w.p_delay.toFixed(4);
  document.getElementById("bnCongVal").textContent = w.p_congestion.toFixed(4);
  document.getElementById("bnMultVal").textContent = `${w.risk_multiplier.toFixed(2)}×`;
  document.getElementById("bnDelayBar").style.width = `${Math.min(100, Math.round(w.p_delay * 100))}%`;
  document.getElementById("chkAutoWeather").checked = w.auto_weather;
  document.getElementById("pvLambda").value = data.params.risk_lambda;
  document.getElementById("vRiskLambda").textContent = data.params.risk_lambda.toFixed(2);

  const wMap = [
    ["tgWeather", w.weather, "Weather: Rainy", "Weather: Clear"],
    ["tgRush", w.rush_hour, "Rush Hour: ON", "Rush Hour: Off"],
    ["tgEvent", w.public_event, "Public Event: ON", "Public Event: Off"],
    ["tgSensor", w.sensor_outage, "Sensor Outage: ON", "Sensor Outage: Off"],
  ];
  wMap.forEach(([id, val, onLbl, offLbl]) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.toggle("on", !!val);
    el.textContent = val ? onLbl : offLbl;
  });

  // Lookahead tab
  if (data.lookahead) {
    const la = data.lookahead;
    document.getElementById("laDepth").textContent = la.depth;
    document.getElementById("laScore").textContent = la.score;
    document.getElementById("laNodes").textContent = la.nodes;
    document.getElementById("laCutoffs").textContent = la.cutoffs;
    document.getElementById("laTime").textContent = `${la.runtime_ms} ms`;
    document.getElementById("laTableBody").innerHTML = (la.plies || []).map((pl) => {
      const cls = pl.actor.startsWith("Agent") ? "pv-agent" : "pv-rival";
      return `<tr><td>${pl.ply}</td><td class="${cls}">${pl.actor}</td><td>(${pl.move[0]}, ${pl.move[1]})</td><td>${pl.score}</td><td>${pl.nodes}</td></tr>`;
    }).join("");
  }

  // Only overwrite Project Viva form inputs on explicit load / reset / reschedule,
  // never during background step or weather updates, and never overwrite an active input.
  if (syncInputs) {
    const activeId = document.activeElement ? document.activeElement.id : "";
    const setIfIdle = (id, val, isCheck = false) => {
      const el = document.getElementById(id);
      if (!el || activeId === id) return;
      if (isCheck) el.checked = !!val;
      else el.value = val;
    };
    setIfIdle("pvConfig", data.params.config_mode);
    setIfIdle("pvSolver", data.params.solver);
    setIfIdle("pvVehicles", data.params.num_vehicles);
    setIfIdle("pvCap", data.params.vehicle_capacity);
    setIfIdle("pvParcels", data.params.num_parcels);
    setIfIdle("pvBays", data.params.depot_bays);
    setIfIdle("pvBudget", data.params.slot_time_budget);
    setIfIdle("pvDepth", data.params.lookahead_depth);
    setIfIdle("pvSeed", data.params.seed);
    setIfIdle("pvAutoDisrupt", data.params.disruptions_enabled, true);
  }

  // Disruption button states
  const firedSet = new Set((data.fired_disruptions || []).map((d) => d.type));
  document.querySelectorAll(".disrupt-btn").forEach((btn) => {
    btn.classList.toggle("fired", firedSet.has(btn.dataset.disrupt));
  });

  pRequestRender();
}

async function projPost(url, payload = {}, syncInputs = false) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || data.error) {
    document.getElementById("projEventBanner").textContent = `ERROR: ${data.error || res.status}`;
    return null;
  }
  updateProjectUI(data, syncInputs);
  return data;
}

// Helper to advance both OEL and Project sessions together in one call
async function stepOelAndProjectTogether() {
  const jobs = [projPost("/api/project/step", {}, false)];
  if (typeof stepSimulation === "function") jobs.push(stepSimulation());
  await Promise.all(jobs);
}

function gatherProjParams() {
  return {
    config_mode: document.getElementById("pvConfig").value,
    solver: document.getElementById("pvSolver").value,
    num_vehicles: parseInt(document.getElementById("pvVehicles").value, 10),
    vehicle_capacity: parseInt(document.getElementById("pvCap").value, 10),
    num_parcels: parseInt(document.getElementById("pvParcels").value, 10),
    depot_bays: parseInt(document.getElementById("pvBays").value, 10),
    slot_time_budget: parseFloat(document.getElementById("pvBudget").value),
    lookahead_depth: parseInt(document.getElementById("pvDepth").value, 10),
    seed: parseInt(document.getElementById("pvSeed").value, 10),
    disruptions_enabled: document.getElementById("pvAutoDisrupt").checked,
    risk_lambda: parseFloat(document.getElementById("pvLambda").value),
    auto_weather: document.getElementById("chkAutoWeather").checked,
    weather: projData ? projData.weather.weather : 0,
    rush_hour: projData ? projData.weather.rush_hour : 0,
    public_event: projData ? projData.weather.public_event : 0,
    sensor_outage: projData ? projData.weather.sensor_outage : 0,
  };
}

function bindProjectControls() {
  // Mode switcher
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.mode;
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      const isProj = mode === "project";
      document.getElementById("oelWorkspace").classList.toggle("hidden", isProj);
      document.getElementById("oelTopControls").classList.toggle("hidden", isProj);
      document.getElementById("projectWorkspace").classList.toggle("hidden", !isProj);
      document.getElementById("projTopControls").classList.toggle("hidden", !isProj);
      if (isProj) {
        pResizeCanvas();
        if (!projData) {
          const r = await fetch("/api/project/state");
          updateProjectUI(await r.json(), true);
        } else {
          pRequestRender();
        }
      } else if (typeof resizeCanvas === "function") {
        resizeCanvas();
      }
    });
  });

  // Project sidebar tabs (does not interrupt Auto-Play)
  document.querySelectorAll("#projTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#projTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll("#projectWorkspace .tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`ptab-${btn.dataset.ptab}`).classList.add("active");
    });
  });

  // Canvas drag/zoom
  const cv = document.getElementById("projCanvas");
  cv.addEventListener("contextmenu", (e) => e.preventDefault());
  cv.addEventListener("mousedown", (e) => {
    pDragging = true;
    pDragMode = (e.button === 2 || e.shiftKey) ? "pan" : "rotate";
    pStartX = e.clientX;
    pStartY = e.clientY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!pDragging) return;
    const dx = e.clientX - pStartX;
    const dy = e.clientY - pStartY;
    pStartX = e.clientX;
    pStartY = e.clientY;
    if (pDragMode === "pan") {
      projPanX += dx;
      projPanY += dy;
    } else {
      projRotY = ((projRotY - dx * 0.45 + 180) % 360) - 180;
      projRotX = Math.max(-85, Math.min(85, projRotX - dy * 0.4));
      document.getElementById("pRotX").value = Math.round(projRotX);
      document.getElementById("pRotY").value = Math.round(projRotY);
    }
    pRequestRender();
  });
  window.addEventListener("mouseup", () => { pDragging = false; });
  cv.addEventListener("wheel", (e) => {
    e.preventDefault();
    projZoom = Math.max(0.5, Math.min(3.2, projZoom * (e.deltaY < 0 ? 1.12 : 0.89)));
    pRequestRender();
  }, { passive: false });

  ["pRotX", "pRotY"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      projRotX = parseFloat(document.getElementById("pRotX").value);
      projRotY = parseFloat(document.getElementById("pRotY").value);
      pRequestRender();
    });
  });
  document.getElementById("btnProjResetCam").addEventListener("click", () => {
    projRotX = 35; projRotY = 0; projZoom = 1.0; projPanX = 0; projPanY = 0;
    document.getElementById("pRotX").value = 35;
    document.getElementById("pRotY").value = 0;
    pRequestRender();
  });
  document.querySelectorAll("[data-pcam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      projCamMode = btn.dataset.pcam;
      projPanX = 0; projPanY = 0; projZoom = 1.0;
      if (projCamMode === "top") { projRotX = 85; projRotY = -45; }
      else { projRotX = 35; projRotY = 0; }
      document.getElementById("pRotX").value = projRotX;
      document.getElementById("pRotY").value = projRotY;
      document.querySelectorAll("[data-pcam]").forEach((b) => b.classList.toggle("active", b === btn));
      pRequestRender();
    });
  });
  document.getElementById("chkShowPV").addEventListener("change", pRequestRender);

  // Top controls
  document.getElementById("btnProjStep").addEventListener("click", async () => {
    if (projBusy) return;
    projBusy = true;
    try { await projPost("/api/project/step", {}, false); }
    finally { projBusy = false; }
  });
  document.getElementById("btnProjPlay").addEventListener("click", (e) => {
    projAutoPlaying = !projAutoPlaying;
    e.target.textContent = projAutoPlaying ? "Pause" : "Auto-Play";
    if (projAutoPlaying && !projTimer) {
      projTimer = setInterval(async () => {
        if (!projAutoPlaying || projBusy || !projData) return;
        if (projData.slot >= projData.num_slots - 1) {
          projAutoPlaying = false;
          document.getElementById("btnProjPlay").textContent = "Auto-Play";
          return;
        }
        projBusy = true;
        try { await projPost("/api/project/step", {}, false); }
        finally { projBusy = false; }
      }, 1200);
    }
  });
  document.getElementById("btnProjReset").addEventListener("click", async () => {
    projAutoPlaying = false;
    document.getElementById("btnProjPlay").textContent = "Auto-Play";
    await projPost("/api/project/reset", { params: gatherProjParams() }, true);
  });
  document.getElementById("projConfigTop").addEventListener("change", async (e) => {
    const p = gatherProjParams();
    p.config_mode = e.target.value;
    await projPost("/api/project/reschedule", { params: p }, true);
  });

  // Weather live toggles (syncInputs = false so Proj. Viva edits are never wiped)
  document.querySelectorAll("[data-wkey]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!projData) return;
      const key = btn.dataset.wkey;
      const next = projData.weather[key] ? 0 : 1;
      const body = { auto_weather: false };
      body[key] = next;
      await projPost("/api/project/weather", body, false);
    });
  });
  document.getElementById("chkAutoWeather").addEventListener("change", async (e) => {
    await projPost("/api/project/weather", { auto_weather: e.target.checked }, false);
  });
  document.getElementById("pvLambda").addEventListener("input", (e) => {
    document.getElementById("vRiskLambda").textContent = parseFloat(e.target.value).toFixed(2);
  });
  document.getElementById("pvLambda").addEventListener("change", async (e) => {
    await projPost("/api/project/weather", { risk_lambda: parseFloat(e.target.value) }, false);
  });

  // Project Viva apply/defaults (syncInputs = true)
  document.getElementById("btnProjApply").addEventListener("click", async () => {
    await projPost("/api/project/reschedule", { params: gatherProjParams() }, true);
  });
  document.getElementById("btnProjDefaults").addEventListener("click", async () => {
    projAutoPlaying = false;
    document.getElementById("btnProjPlay").textContent = "Auto-Play";
    await projPost("/api/project/restore_defaults", {}, true);
  });

  // Disruptions
  document.querySelectorAll(".disrupt-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await projPost("/api/project/trigger_disruption", { type: btn.dataset.disrupt }, false);
    });
  });

  // Project 4-Tool Dispatcher
  document.querySelectorAll(".pchip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("projDispatchInput").value = chip.dataset.pprompt;
      document.getElementById("btnProjDispatch").click();
    });
  });
  document.getElementById("btnProjDispatch").addEventListener("click", async () => {
    const inp = document.getElementById("projDispatchInput");
    const instruction = inp.value.trim();
    if (!instruction) return;
    document.getElementById("projTaoOutput").textContent = "Calling live 4-tool project dispatcher (Groq openai/gpt-oss-20b)...";
    const data = await projPost("/api/project/dispatch", { instruction }, false);
    if (data && data.dispatch_result) {
      document.getElementById("projTaoOutput").textContent = JSON.stringify(data.dispatch_result, null, 2);
    }
  });

  window.addEventListener("resize", pResizeCanvas);
}

bindProjectControls();