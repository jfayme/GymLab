/* GymLab Play Lobby & Gamified Virtual Lab Bench (strict CSP: external script only). */
(function () {
  "use strict";

  // ---- 1. Play Lobby: mission preset cards sync with dial selects --------------------------------
  const lobby = document.getElementById("play-lobby");
  if (lobby) {
    const DIALS = ["sparsity", "roughness", "noise", "alignment", "hidden", "substrate"];
    const cards = [...lobby.querySelectorAll(".mission-card")];
    const applyPreset = (btn) => {
      const vals = JSON.parse(btn.dataset.dials || "{}");
      DIALS.forEach((k) => {
        const sel = document.getElementById(k);
        if (sel) sel.value = String(vals[k] ?? 0);
      });
      cards.forEach((c) => c.classList.toggle("selected", c === btn));
    };
    cards.forEach((c) => c.addEventListener("click", () => applyPreset(c)));
    DIALS.forEach((k) => {
      const sel = document.getElementById(k);
      if (sel) sel.addEventListener("change", () => cards.forEach((c) => c.classList.remove("selected")));
    });
  }

  // ---- 2. Episode Bench: vial plate helpers, discovery SVG chart, factor insights, table sort ---
  const bench = document.getElementById("play-bench");
  if (!bench) return;

  const factors = JSON.parse(bench.dataset.factors || "[]");
  const levels = JSON.parse(bench.dataset.levels || "{}");
  const rounds = JSON.parse(bench.dataset.rounds || "[]");
  const fixedCard = JSON.parse(bench.dataset.fixed || "{}");
  const batchSize = +bench.dataset.batchSize || 5;
  const budgetLeft = +bench.dataset.budgetLeft || 0;
  const isFinished = bench.dataset.finished === "1";
  let REAGENTS = null, SUBS = null;
  let currentSort = "oldest";

  // ---- Cartoon Glass Reaction Tube SVG (reacts live to concentration & temperature) --------------
  function cartoonTubeSvg(idKey, conc, temp, active) {
    const cList = (levels.concentration || []).map(Number).sort((a, b) => a - b);
    const tList = (levels.temperature || []).map(Number).sort((a, b) => a - b);
    const ci = cList.length > 1 ? Math.max(0, cList.indexOf(+conc)) / (cList.length - 1) : 0.5;
    const ti = tList.length > 1 ? Math.max(0, tList.indexOf(+temp)) / (tList.length - 1) : 0.5;
    const fillH = Math.round(12 + ci * 18); // 12..30 px liquid depth
    const fillY = 47 - fillH;
    const col = !active ? "#3b5059" : (ti > 0.7 ? "#d4a373" : (ti > 0.3 ? "#84bda4" : "#7cbcc6"));
    const bubbles = !active ? "" : (
      ti > 0.7
        ? `<circle cx="20" cy="${fillY + 5}" r="1.8" fill="#f3ebd8" opacity="0.85"/><circle cx="27" cy="${fillY + 9}" r="1.5" fill="#f3ebd8" opacity="0.75"/><circle cx="23" cy="${fillY + 13}" r="1.3" fill="#f3ebd8" opacity="0.7"/><path d="M16 7 Q18 4 16 1 M24 7 Q26 4 24 1 M32 7 Q34 4 32 1" fill="none" stroke="#d4a373" stroke-width="1.3" stroke-linecap="round" opacity="0.8"/>`
        : (ti > 0.3
          ? `<circle cx="21" cy="${fillY + 6}" r="1.6" fill="#e8eef0" opacity="0.7"/><circle cx="27" cy="${fillY + 11}" r="1.2" fill="#e8eef0" opacity="0.6"/>`
          : `<circle cx="23" cy="${fillY + 8}" r="1.2" fill="#e8eef0" opacity="0.45"/>`)
    );
    const cid = `vc-${idKey}`;
    return `<svg viewBox="0 0 48 54" role="img" aria-label="Reaction vial at ${conc} M and ${temp} C">
      <rect x="16" y="8" width="16" height="4" rx="1.5" fill="#2d434e" stroke="rgba(168,194,202,0.45)" stroke-width="1"/>
      <path d="M18 12v4l-4 6v21a8 8 0 0 0 8 8h4a8 8 0 0 0 8-8V22l-4-6v-4z" fill="#10191e" stroke="rgba(168,194,202,0.55)" stroke-width="1.3"/>
      <clipPath id="${cid}">
        <path d="M15.3 22.5v20.2a6.7 6.7 0 0 0 6.7 6.7h4a6.7 6.7 0 0 0 6.7-6.7V22.5z"/>
      </clipPath>
      <rect x="14" y="${fillY}" width="20" height="${fillH + 4}" fill="${col}" fill-opacity="0.72" clip-path="url(#${cid})"/>
      <ellipse cx="24" cy="${fillY}" rx="8.4" ry="1.8" fill="${col}" opacity="0.9"/>
      ${bubbles}
      <line x1="17.5" y1="24" x2="17.5" y2="41" stroke="rgba(255,255,255,0.22)" stroke-width="1.4" stroke-linecap="round"/>
    </svg>`;
  }

  function resultTubeSvg(idKey, status, val, isBest) {
    const cid = `vr-${idKey}`;
    if (status !== "ok" || val === null) {
      const col = status === "failed" ? "#d4827a" : "#70868e";
      const mark = status === "failed"
        ? `<path d="M19 31l10 10M29 31l-10 10" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`
        : `<line x1="17" y1="43" x2="31" y2="43" stroke="${col}" stroke-width="1.6" stroke-dasharray="2 2"/>`;
      return `<svg viewBox="0 0 48 54" role="img" aria-label="Reaction outcome ${status}">
        <rect x="16" y="8" width="16" height="4" rx="1.5" fill="#253841" stroke="rgba(168,194,202,0.4)" stroke-width="1"/>
        <path d="M18 12v4l-4 6v21a8 8 0 0 0 8 8h4a8 8 0 0 0 8-8V22l-4-6v-4z" fill="#10191e" stroke="${col}" stroke-width="1.3" opacity="0.85"/>
        ${mark}
      </svg>`;
    }
    const clamped = Math.max(2, Math.min(100, val));
    const fillH = Math.round(4 + (clamped / 100) * 26); // 4..30 px proportional to yield
    const fillY = 48 - fillH;
    const col = isBest ? "#d4a373" : (val >= 50 ? "#84bda4" : "#7cbcc6");
    const sparkle = isBest
      ? `<circle cx="24" cy="4" r="2" fill="#d4a373"/><circle cx="15" cy="6" r="1.2" fill="#f3ebd8"/><circle cx="33" cy="6" r="1.2" fill="#f3ebd8"/>`
      : "";
    return `<svg viewBox="0 0 48 54" role="img" aria-label="Measured yield ${val.toFixed(1)} percent">
      ${sparkle}
      <rect x="16" y="8" width="16" height="4" rx="1.5" fill="${isBest ? "#4b3d2b" : "#2d434e"}" stroke="rgba(168,194,202,0.45)" stroke-width="1"/>
      <path d="M18 12v4l-4 6v21a8 8 0 0 0 8 8h4a8 8 0 0 0 8-8V22l-4-6v-4z" fill="#10191e" stroke="${isBest ? "#d4a373" : "rgba(168,194,202,0.55)"}" stroke-width="1.3"/>
      <clipPath id="${cid}">
        <path d="M15.3 22.5v20.2a6.7 6.7 0 0 0 6.7 6.7h4a6.7 6.7 0 0 0 6.7-6.7V22.5z"/>
      </clipPath>
      <rect x="14" y="${fillY}" width="20" height="${fillH + 4}" fill="${col}" fill-opacity="0.78" clip-path="url(#${cid})"/>
      <ellipse cx="24" cy="${fillY}" rx="8.4" ry="1.8" fill="${col}" opacity="0.95"/>
      <line x1="17.5" y1="24" x2="17.5" y2="41" stroke="rgba(255,255,255,0.22)" stroke-width="1.4" stroke-linecap="round"/>
    </svg>`;
  }

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function blindSlotHtml(label) {
    return `<div class="vial-blind"><b>?</b> ${escHtml(label)} (hidden)</div>`;
  }

  function reagentSvgHtml(role, name) {
    const entry = REAGENTS && REAGENTS.reagents && REAGENTS.reagents[role] && REAGENTS.reagents[role][name];
    if (entry && entry.svg) return entry.svg;
    if (REAGENTS) return blindSlotHtml(name);
    return `<span class="vial-blind">Loading…</span>`;
  }

  function updateVialVisual(i) {
    const cb = document.getElementById(`use_${i}`);
    const on = cb ? cb.checked : true;
    const val = (f) => {
      const s = document.querySelector(`select[name="${f}_${i}"]`);
      return s ? s.value : "";
    };
    const lig = val("ligand"), base = val("base"), solv = val("solvent");
    const conc = val("concentration"), temp = val("temperature");

    const tubeEl = document.getElementById(`vial-tube-${i}`);
    if (tubeEl) tubeEl.innerHTML = cartoonTubeSvg(`bench-${i}`, conc, temp, on);
    const condEl = document.getElementById(`vial-cond-${i}`);
    if (condEl) {
      const tCls = +temp >= 115 ? "hot" : (+temp >= 100 ? "mid" : "cool");
      condEl.innerHTML = `<span>${escHtml(conc)} M</span><span class="${tCls}">${escHtml(temp)} °C</span>`;
    }
    const setChem = (role, name, nameId, svgId) => {
      const nEl = document.getElementById(nameId), sEl = document.getElementById(svgId);
      if (nEl) nEl.textContent = name;
      if (!sEl) return;
      sEl.innerHTML = reagentSvgHtml(role, name);
    };
    setChem("ligand", lig, `vc-lig-name-${i}`, `vc-lig-svg-${i}`);
    setChem("base", base, `vc-base-name-${i}`, `vc-base-svg-${i}`);
    setChem("solvent", solv, `vc-solv-name-${i}`, `vc-solv-svg-${i}`);
  }

  function renderReactionScheme() {
    if (!SUBS) return;
    const mapName = (REAGENTS && REAGENTS.substrates) || {
      "1-bromo-2-fluorobenzene": "Fc1ccccc1Br",
      "1-methyl-1H-imidazole-4-carbonitrile": "Cn1cnc(C#N)c1",
    };
    const showSub = (rawVal, svgId, nameId) => {
      const svgEl = document.getElementById(svgId), nameEl = document.getElementById(nameId);
      if (!svgEl || !rawVal) return;
      const smi = mapName[rawVal] || rawVal;
      if (SUBS.svgs && SUBS.svgs[smi]) svgEl.innerHTML = SUBS.svgs[smi];
      else svgEl.innerHTML = `<span class="small mono">${rawVal}</span>`;
      if (nameEl) nameEl.textContent = rawVal;
    };
    showSub(fixedCard.limiting_reagent || "1-bromo-2-fluorobenzene", "rxn-sub-1", "rxn-name-1");
    showSub(fixedCard.coupling_partner || "1-methyl-1H-imidazole-4-carbonitrile", "rxn-sub-2", "rxn-name-2");
  }

  function renderReagentShelf() {
    const shelf = document.getElementById("reagent-shelf");
    if (!shelf || !REAGENTS) return;
    const isBlind = (levels.ligand || []).some((x) => x.startsWith("ligand-"));
    if (isBlind) {
      shelf.innerHTML = `<p class="small">Blind Discovery mode is active — chemical identities and structures are hidden so you optimise from measured yields alone.</p>`;
      return;
    }
    const groups = [
      ["Ligands (12 phosphines)", "ligand", levels.ligand || []],
      ["Bases (4 carboxylates)", "base", levels.base || []],
      ["Solvents (4 media)", "solvent", levels.solvent || []],
    ];
    shelf.innerHTML = groups.map(([title, role, names]) => {
      const cards = names.map((n) => {
        const item = REAGENTS.reagents[role] && REAGENTS.reagents[role][n];
        const svg = item ? item.svg : `<span class="small">${n}</span>`;
        return `<div class="mol-card"><div class="mol-card-top"><b>${n}</b></div><div class="mol-card-svg" style="min-height:66px">${svg}</div></div>`;
      }).join("");
      return `<div><div class="studio-sec-h"><span>${title}</span></div><div class="shelf-grid">${cards}</div></div>`;
    }).join("");
  }

  // Load committed static reagent & substrate 2D SVGs
  Promise.all([
    bench.dataset.reagentUrl ? fetch(bench.dataset.reagentUrl).then((r) => (r.ok ? r.json() : null)).catch(() => null) : null,
    bench.dataset.subUrl ? fetch(bench.dataset.subUrl).then((r) => (r.ok ? r.json() : null)).catch(() => null) : null,
  ]).then(([rData, sData]) => {
    REAGENTS = rData;
    SUBS = sData;
    renderReactionScheme();
    renderReagentShelf();
    for (let i = 0; i < batchSize; i++) updateVialVisual(i);
    renderRecordRack(currentSort);
  });

  // Listen to every dropdown change to update that cartoon vial live
  bench.querySelectorAll("select[data-vial]").forEach((sel) => {
    sel.addEventListener("change", () => updateVialVisual(+sel.dataset.vial));
  });

  // Flatten observations for analytics
  const obsList = [];
  rounds.forEach((r) => {
    (r.designs || []).forEach((d, idx) => {
      const o = (r.observations || [])[idx] || {};
      obsList.push({
        run: obsList.length + 1,
        round: r.round,
        design: d,
        status: o.status || "failed",
        value: o.status === "ok" ? +o.value : null,
      });
    });
  });
  const okObs = obsList.filter((x) => x.status === "ok" && Number.isFinite(x.value));
  const bestRun = okObs.reduce((best, x) => (!best || x.value > best.value ? x : best), null);

  // Sync vial active styling + run button count
  const runBtn = document.getElementById("run-batch-btn");
  function syncVials() {
    let count = 0;
    for (let i = 0; i < batchSize; i++) {
      const cb = document.getElementById(`use_${i}`);
      const card = document.getElementById(`vial-${i}`);
      if (!cb || !card) continue;
      const on = cb.checked;
      card.classList.toggle("on", on);
      card.classList.toggle("off", !on);
      updateVialVisual(i);
      if (on) count++;
    }
    if (runBtn) {
      runBtn.textContent = count === 1 ? "Run 1 vial ▶" : `Run ${count} vials ▶`;
      runBtn.disabled = count === 0 || (budgetLeft > 0 && count > budgetLeft);
    }
  }
  for (let i = 0; i < batchSize; i++) {
    const cb = document.getElementById(`use_${i}`);
    if (cb) cb.addEventListener("change", syncVials);
  }
  syncVials();

  function setVial(i, recipe, on) {
    const cb = document.getElementById(`use_${i}`);
    if (cb) cb.checked = on;
    factors.forEach((f) => {
      const sel = document.querySelector(`select[name="${f}_${i}"]`);
      if (sel && recipe[f] !== undefined) sel.value = String(recipe[f]);
    });
  }

  // Helper 1: Diverse 5-vial screen (spread across all factors)
  const btnDiv = document.getElementById("btn-diverse");
  if (btnDiv) {
    btnDiv.addEventListener("click", () => {
      const n = Math.min(batchSize, budgetLeft || batchSize);
      const tried = new Set(obsList.map((x) => factors.map((f) => String(x.design[f])).join("|")));
      const offset = obsList.length;
      for (let i = 0; i < batchSize; i++) {
        if (i >= n) { const cb = document.getElementById(`use_${i}`); if (cb) cb.checked = false; continue; }
        let pick = {};
        for (let attempt = 0; attempt < 12; attempt++) {
          const cand = {};
          factors.forEach((f, fi) => {
            const lv = levels[f] || [];
            if (!lv.length) return;
            const stride = fi === 0 ? 1 : (fi + 2);
            const idx = (offset + i * stride + attempt * 3 + Math.floor(Math.random() * lv.length)) % lv.length;
            cand[f] = lv[idx];
          });
          pick = cand;
          if (!tried.has(factors.map((f) => String(cand[f])).join("|"))) break;
        }
        setVial(i, pick, true);
      }
      syncVials();
    });
  }

  // Helper 2: Vary around my best hit (one-factor-at-a-time exploration)
  const btnBest = document.getElementById("btn-vary-best");
  if (btnBest) {
    if (!bestRun) btnBest.disabled = true;
    btnBest.addEventListener("click", () => {
      if (!bestRun) return;
      const n = Math.min(batchSize, budgetLeft || batchSize);
      for (let i = 0; i < batchSize; i++) {
        if (i >= n) { const cb = document.getElementById(`use_${i}`); if (cb) cb.checked = false; continue; }
        const rec = { ...bestRun.design };
        const f = factors[i % factors.length];
        const lv = levels[f] || [];
        if (lv.length > 1) {
          const curIdx = lv.indexOf(String(rec[f]));
          const others = lv.filter((_, j) => j !== curIdx);
          rec[f] = others[Math.floor(Math.random() * others.length)];
        }
        setVial(i, rec, true);
      }
      syncVials();
    });
  }

  // Helper 3: Copy Vial 1 across all active vials
  const btnCopy = document.getElementById("btn-copy-v1");
  if (btnCopy) {
    btnCopy.addEventListener("click", () => {
      const base = {};
      factors.forEach((f) => {
        const sel = document.querySelector(`select[name="${f}_0"]`);
        if (sel) base[f] = sel.value;
      });
      const n = Math.min(batchSize, budgetLeft || batchSize);
      for (let i = 0; i < batchSize; i++) setVial(i, base, i < n);
      syncVials();
    });
  }

  // ---- Discovery Progress SVG Chart -------------------------------------------------------------
  const chartEl = document.getElementById("play-progress-svg");
  if (chartEl && obsList.length) {
    const W = 520, H = 165, padL = 38, padR = 14, padT = 14, padB = 26;
    const maxRun = Math.max(10, obsList.length);
    const xOf = (r) => padL + ((r - 1) / Math.max(maxRun - 1, 1)) * (W - padL - padR);
    const yOf = (y) => padT + (1 - Math.max(0, Math.min(100, y)) / 100) * (H - padT - padB);
    const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Yield progress across experiments">`];
    [0, 50, 100].forEach((v) => {
      parts.push(`<line x1="${padL}" x2="${W - padR}" y1="${yOf(v).toFixed(1)}" y2="${yOf(v).toFixed(1)}" class="grid"/>`);
      parts.push(`<text x="${padL - 6}" y="${(yOf(v) + 4).toFixed(1)}" class="tick" text-anchor="end">${v}%</text>`);
    });
    // Running-best step line
    let bestSoFar = 0;
    const pts = [];
    obsList.forEach((o) => {
      if (o.value !== null && o.value > bestSoFar) bestSoFar = o.value;
      pts.push(`${xOf(o.run).toFixed(1)},${yOf(bestSoFar).toFixed(1)}`);
    });
    if (pts.length > 1) {
      parts.push(`<polyline points="${pts.join(" ")}" fill="none" stroke="#84bda4" stroke-width="2.2"/>`);
    }
    obsList.forEach((o) => {
      const cx = xOf(o.run).toFixed(1);
      if (o.status === "ok" && o.value !== null) {
        const isBest = bestRun && o.run === bestRun.run;
        const fill = isBest ? "#d4a373" : (o.value >= 50 ? "#84bda4" : "#7cbcc6");
        const r = isBest ? 5.2 : 3.6;
        parts.push(`<circle cx="${cx}" cy="${yOf(o.value).toFixed(1)}" r="${r}" fill="${fill}"><title>Run #${o.run} (Round ${o.round}): ${o.value.toFixed(1)}%</title></circle>`);
      } else {
        const col = o.status === "failed" ? "#d4827a" : "#70868e";
        parts.push(`<circle cx="${cx}" cy="${yOf(0).toFixed(1)}" r="3.2" fill="${col}"><title>Run #${o.run} (Round ${o.round}): ${o.status}</title></circle>`);
      }
    });
    parts.push(`<text x="${W / 2}" y="${H - 5}" class="tick" text-anchor="middle">Experiment # (1 to ${obsList.length}) · sage line = best yield so far</text>`);
    parts.push("</svg>");
    chartEl.innerHTML = parts.join("");
  }

  // ---- Best Signals by Factor (from player's own runs only) -------------------------------------
  const insEl = document.getElementById("play-insights");
  if (insEl && okObs.length) {
    const items = factors.map((f) => {
      const byLevel = new Map();
      okObs.forEach((o) => {
        const k = String(o.design[f]);
        const cur = byLevel.get(k);
        if (!cur || o.value > cur) byLevel.set(k, o.value);
      });
      let topK = "—", topV = -1;
      byLevel.forEach((v, k) => { if (v > topV) { topV = v; topK = k; } });
      return `<li><span><b>${f}</b>: ${topK}</span><span class="val">${topV.toFixed(1)}%</span></li>`;
    });
    insEl.innerHTML = items.join("");
  }

  // ---- Regret trajectory SVG on finished episodes -----------------------------------------------
  const regEl = document.getElementById("regret-svg");
  if (regEl && bench.dataset.regret) {
    const reg = JSON.parse(bench.dataset.regret || "[]");
    if (reg.length) {
      const W = 440, H = 120, padL = 34, padR = 12, padT = 12, padB = 22;
      const ymax = Math.max(1.0, ...reg);
      const xOf = (i) => padL + (i / Math.max(reg.length - 1, 1)) * (W - padL - padR);
      const yOf = (v) => padT + (1 - v / ymax) * (H - padT - padB);
      const pts = reg.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      regEl.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Normalised regret curve approaching zero">` +
        `<line x1="${padL}" x2="${W - padR}" y1="${yOf(0).toFixed(1)}" y2="${yOf(0).toFixed(1)}" class="pass"/>` +
        `<line x1="${padL}" x2="${W - padR}" y1="${yOf(1).toFixed(1)}" y2="${yOf(1).toFixed(1)}" class="grid"/>` +
        `<text x="${padL - 5}" y="${(yOf(0) + 4).toFixed(1)}" class="tick pass-label" text-anchor="end">0</text>` +
        `<text x="${padL - 5}" y="${(yOf(1) + 4).toFixed(1)}" class="tick" text-anchor="end">1</text>` +
        `<polyline points="${pts}" fill="none" stroke="#7cbcc6" stroke-width="2.5"/>` +
        `<text x="${W / 2}" y="${H - 4}" class="tick" text-anchor="middle">Normalised regret over runs (0 = reached hidden optimum)</text></svg>`;
    }
  }

  // ---- Experiment Record: Cartoon Reaction Vial Rack + Sortable Table ---------------------------
  const rackEl = document.getElementById("record-rack");
  const tableWrap = document.getElementById("record-table-wrap");
  const tbody = document.getElementById("record-body");
  const viewBtns = [...document.querySelectorAll("[data-view]")];
  const sortBtns = [...document.querySelectorAll("[data-sort]")];

  function sortKey(o) {
    if (o.status === "ok" && o.value !== null) return o.value;
    return o.status === "< LOD" ? -1 : -2;
  }

  function renderRecordRack(mode) {
    if (!rackEl || !obsList.length) return;
    const list = obsList.slice();
    if (mode === "yield") list.sort((a, b) => sortKey(b) - sortKey(a));
    else if (mode === "newest") list.reverse();

    rackEl.innerHTML = list.map((o) => {
      const d = o.design || {};
      const isBest = !!(bestRun && o.status === "ok" && o.value !== null && o.value === bestRun.value);
      const isHi = !isBest && o.status === "ok" && o.value !== null && o.value >= 50;
      const cls = isBest ? "best" : (isHi ? "hi" : "");
      const lig = String(d.ligand ?? ""), base = String(d.base ?? ""), solv = String(d.solvent ?? "");
      const conc = String(d.concentration ?? ""), temp = String(d.temperature ?? "");
      let yHtml = "";
      if (o.status === "ok" && o.value !== null) {
        const yCls = isBest ? "best" : (o.value >= 50 ? "hi" : "low");
        yHtml = `<div class="rec-yield-big ${yCls}">${o.value.toFixed(1)}%${isBest ? " ★" : ""}</div>`;
      } else if (o.status === "< LOD") {
        yHtml = `<div class="rec-yield-big bad" style="color:var(--orange)">&lt; LOD</div>`;
      } else {
        yHtml = `<div class="rec-yield-big bad">${escHtml(o.status)}</div>`;
      }
      const loadBtn = !isFinished
        ? `<button type="button" class="rec-load-btn" data-load-run="${o.run}">↩ Load into Vial 1</button>`
        : "";
      return `<article class="rec-vial ${cls}">
        <div class="rec-cap"><span>Run #${o.run}</span><span>Round ${o.round}</span></div>
        <div class="rec-neck" aria-hidden="true"></div>
        <div class="rec-body">
          <div class="rec-top">
            <div class="rec-top-svg">${resultTubeSvg(`r${o.run}`, o.status, o.value, isBest)}</div>
            <div class="rec-top-info">
              ${yHtml}
              <div class="rec-meta">${escHtml(conc)} M · ${escHtml(temp)} °C</div>
            </div>
          </div>
          <div class="vial-chems">
            <div class="vial-chem-slot">
              <div class="c-lbl"><span>Ligand</span><b>${escHtml(lig)}</b></div>
              <div class="vial-chem-svg">${reagentSvgHtml("ligand", lig)}</div>
            </div>
            <div class="vial-chem-pair">
              <div class="vial-chem-slot">
                <div class="c-lbl"><span>Base</span><b>${escHtml(base)}</b></div>
                <div class="vial-chem-svg">${reagentSvgHtml("base", base)}</div>
              </div>
              <div class="vial-chem-slot">
                <div class="c-lbl"><span>Solvent</span><b>${escHtml(solv)}</b></div>
                <div class="vial-chem-svg">${reagentSvgHtml("solvent", solv)}</div>
              </div>
            </div>
          </div>
          ${loadBtn}
        </div>
      </article>`;
    }).join("");

    rackEl.querySelectorAll("[data-load-run]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const runNo = +btn.dataset.loadRun;
        const found = obsList.find((x) => x.run === runNo);
        if (!found) return;
        setVial(0, found.design, true);
        syncVials();
        const v0 = document.getElementById("vial-0");
        if (v0) v0.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    });
  }

  if (rackEl && tableWrap && obsList.length) {
    renderRecordRack(currentSort);
    // Default to cartoon vial rack when JS is active; table remains 1 click away
    tableWrap.classList.add("view-hidden");
    viewBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.view;
        viewBtns.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
        rackEl.classList.toggle("view-hidden", mode !== "rack");
        tableWrap.classList.toggle("view-hidden", mode !== "table");
      });
    });
  }

  if (tbody && sortBtns.length) {
    const origRows = [...tbody.querySelectorAll("tr")];
    sortBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        sortBtns.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
        const mode = btn.dataset.sort;
        currentSort = mode;
        const rows = origRows.slice();
        if (mode === "yield") rows.sort((a, b) => (+b.dataset.yield || -9) - (+a.dataset.yield || -9));
        else if (mode === "newest") rows.reverse();
        tbody.replaceChildren(...rows);
        renderRecordRack(mode);
      });
    });
  }
})();
