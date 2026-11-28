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

  // ---- 2. Episode Bench: plate prep (1-12), 2D map, cartoon vials, rivals, record ----------------
  const bench = document.getElementById("play-bench");
  if (!bench) return;

  const episodeId = bench.dataset.episodeId || "";
  const factors = JSON.parse(bench.dataset.factors || "[]");
  const levels = JSON.parse(bench.dataset.levels || "{}");
  const rounds = JSON.parse(bench.dataset.rounds || "[]");
  const fixedCard = JSON.parse(bench.dataset.fixed || "{}");
  const rivalsData = JSON.parse(bench.dataset.rivals || "{}");
  const maxPlate = +bench.dataset.maxPlate || 12;
  const budgetLeft = +bench.dataset.budgetLeft || 0;
  const maxAllowed = Math.max(1, Math.min(maxPlate, budgetLeft || maxPlate));
  const isFinished = bench.dataset.finished === "1";

  let REAGENTS = null;
  let SUBS = null;
  let SPACE_MAP = null;
  let currentSort = "oldest";

  // Restore player's preferred plate size across rounds in the same episode
  const storageKey = `gymlab_plate_${episodeId}`;
  let plateSize = Math.min(maxAllowed, +bench.dataset.defaultPlate || 5);
  try {
    const saved = +sessionStorage.getItem(storageKey);
    if (saved >= 1 && saved <= maxAllowed) plateSize = saved;
  } catch (_) {}
  let targetVial = 0;

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function recipeKey(d) {
    return factors.map((f) => {
      const v = d[f];
      const num = Number(v);
      if (Number.isFinite(num) && (f === "concentration" || f === "temperature")) return String(num);
      return String(v ?? "");
    }).join("|");
  }

  // Flatten player's observations
  const obsList = [];
  const historyByKey = new Map();
  rounds.forEach((r) => {
    (r.designs || []).forEach((d, idx) => {
      const o = (r.observations || [])[idx] || {};
      const entry = {
        run: obsList.length + 1,
        round: r.round,
        design: d,
        key: recipeKey(d),
        status: o.status || "failed",
        value: o.status === "ok" ? +o.value : null,
      };
      obsList.push(entry);
      const prev = historyByKey.get(entry.key);
      // Keep highest measured reading if same recipe was tested twice
      if (!prev || (entry.status === "ok" && (prev.status !== "ok" || (entry.value ?? -1) > (prev.value ?? -1)))) {
        historyByKey.set(entry.key, entry);
      }
    });
  });
  const okObs = obsList.filter((x) => x.status === "ok" && Number.isFinite(x.value));
  const bestRun = okObs.reduce((best, x) => (!best || x.value > best.value ? x : best), null);

  // ---- Cartoon Glass Tube SVGs -------------------------------------------------------------------
  function cartoonTubeSvg(idKey, conc, temp, active) {
    const cList = (levels.concentration || []).map(Number).sort((a, b) => a - b);
    const tList = (levels.temperature || []).map(Number).sort((a, b) => a - b);
    const ci = cList.length > 1 ? Math.max(0, cList.indexOf(+conc)) / (cList.length - 1) : 0.5;
    const ti = tList.length > 1 ? Math.max(0, tList.indexOf(+temp)) / (tList.length - 1) : 0.5;
    const fillH = Math.round(12 + ci * 18);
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
      <clipPath id="${cid}"><path d="M15.3 22.5v20.2a6.7 6.7 0 0 0 6.7 6.7h4a6.7 6.7 0 0 0 6.7-6.7V22.5z"/></clipPath>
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
    const fillH = Math.round(4 + (clamped / 100) * 26);
    const fillY = 48 - fillH;
    const col = isBest ? "#d4a373" : (val >= 50 ? "#84bda4" : "#7cbcc6");
    const sparkle = isBest
      ? `<circle cx="24" cy="4" r="2" fill="#d4a373"/><circle cx="15" cy="6" r="1.2" fill="#f3ebd8"/><circle cx="33" cy="6" r="1.2" fill="#f3ebd8"/>`
      : "";
    return `<svg viewBox="0 0 48 54" role="img" aria-label="Measured yield ${val.toFixed(1)} percent">
      ${sparkle}
      <rect x="16" y="8" width="16" height="4" rx="1.5" fill="${isBest ? "#4b3d2b" : "#2d434e"}" stroke="rgba(168,194,202,0.45)" stroke-width="1"/>
      <path d="M18 12v4l-4 6v21a8 8 0 0 0 8 8h4a8 8 0 0 0 8-8V22l-4-6v-4z" fill="#10191e" stroke="${isBest ? "#d4a373" : "rgba(168,194,202,0.55)"}" stroke-width="1.3"/>
      <clipPath id="${cid}"><path d="M15.3 22.5v20.2a6.7 6.7 0 0 0 6.7 6.7h4a6.7 6.7 0 0 0 6.7-6.7V22.5z"/></clipPath>
      <rect x="14" y="${fillY}" width="20" height="${fillH + 4}" fill="${col}" fill-opacity="0.78" clip-path="url(#${cid})"/>
      <ellipse cx="24" cy="${fillY}" rx="8.4" ry="1.8" fill="${col}" opacity="0.95"/>
      <line x1="17.5" y1="24" x2="17.5" y2="41" stroke="rgba(255,255,255,0.22)" stroke-width="1.4" stroke-linecap="round"/>
    </svg>`;
  }

  function reagentSvgHtml(role, name) {
    const entry = REAGENTS && REAGENTS.reagents && REAGENTS.reagents[role] && REAGENTS.reagents[role][name];
    if (entry && entry.svg) return entry.svg;
    if (REAGENTS) return `<div class="vial-blind"><b>?</b> ${escHtml(name)} (hidden)</div>`;
    return `<span class="vial-blind">Loading…</span>`;
  }

  function readVialRecipe(i) {
    const rec = {};
    factors.forEach((f) => {
      const sel = document.querySelector(`select[name="${f}_${i}"]`);
      if (sel) rec[f] = sel.value;
    });
    return rec;
  }

  function updateVialVisual(i) {
    const cb = document.getElementById(`use_${i}`);
    const on = cb ? cb.checked : true;
    const rec = readVialRecipe(i);
    const tubeEl = document.getElementById(`vial-tube-${i}`);
    if (tubeEl) tubeEl.innerHTML = cartoonTubeSvg(`bench-${i}`, rec.concentration, rec.temperature, on);
    const condEl = document.getElementById(`vial-cond-${i}`);
    if (condEl) {
      const tCls = +rec.temperature >= 115 ? "hot" : (+rec.temperature >= 100 ? "mid" : "cool");
      condEl.innerHTML = `<span>${escHtml(rec.concentration)} M</span><span class="${tCls}">${escHtml(rec.temperature)} °C</span>`;
    }
    const setChem = (role, name, nameId, svgId) => {
      const nEl = document.getElementById(nameId), sEl = document.getElementById(svgId);
      if (nEl) nEl.textContent = name || "";
      if (sEl) sEl.innerHTML = reagentSvgHtml(role, name);
    };
    setChem("ligand", rec.ligand, `vc-lig-name-${i}`, `vc-lig-svg-${i}`);
    setChem("base", rec.base, `vc-base-name-${i}`, `vc-base-svg-${i}`);
    setChem("solvent", rec.solvent, `vc-solv-name-${i}`, `vc-solv-svg-${i}`);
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
      else svgEl.innerHTML = `<span class="small mono">${escHtml(rawVal)}</span>`;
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
        const svg = item ? item.svg : `<span class="small">${escHtml(n)}</span>`;
        return `<div class="mol-card"><div class="mol-card-top"><b>${escHtml(n)}</b></div><div class="mol-card-svg" style="min-height:66px">${svg}</div></div>`;
      }).join("");
      return `<div><div class="studio-sec-h"><span>${title}</span></div><div class="shelf-grid">${cards}</div></div>`;
    }).join("");
  }

  // ---- Step 1 (Prepare your plate 1..12) & Step 2 (Design vials + 2D Map) ------------------------
  const stepPrepareEl = document.getElementById("step-prepare");
  const stepDesignEl = document.getElementById("step-design");
  const tabPrepare = document.getElementById("tab-step-prepare");
  const tabDesign = document.getElementById("tab-step-design");
  const prepSummary = document.getElementById("prep-summary");
  const prepTip = document.getElementById("prep-tip");
  const btnConfirmPlate = document.getElementById("btn-confirm-plate");
  const btnEditPlate = document.getElementById("btn-edit-plate");
  const plateSizeBadge = document.getElementById("plate-size-badge");
  const targetPillsEl = document.getElementById("target-pills");
  const runBtn = document.getElementById("run-batch-btn");
  const runBtnTop = document.getElementById("run-batch-btn-top");

  function setBenchStep(step) {
    if (!stepPrepareEl || !stepDesignEl) return;
    const isPrep = step === 1;
    stepPrepareEl.classList.toggle("view-hidden", !isPrep);
    stepDesignEl.classList.toggle("view-hidden", isPrep);
    if (tabPrepare && tabDesign) {
      tabPrepare.classList.toggle("active", isPrep);
      tabPrepare.classList.toggle("done", !isPrep);
      tabPrepare.setAttribute("aria-selected", String(isPrep));
      tabDesign.classList.toggle("active", !isPrep);
      tabDesign.setAttribute("aria-selected", String(!isPrep));
    }
    if (!isPrep) {
      applyPlateSizeToBench();
      requestAnimationFrame(() => { resizeMapCanvas(); drawSpaceMap(); });
    }
  }

  function updatePrepUI(size) {
    plateSize = Math.max(1, Math.min(maxAllowed, size));
    try { sessionStorage.setItem(storageKey, String(plateSize)); } catch (_) {}
    document.querySelectorAll(".prep-slot").forEach((el) => {
      const k = +el.dataset.size;
      el.classList.toggle("lit", k <= plateSize && k <= maxAllowed);
    });
    document.querySelectorAll(".prep-chip").forEach((el) => {
      el.classList.toggle("active", +el.dataset.pickSize === plateSize);
    });
    const plural = plateSize === 1 ? "1 vial" : `${plateSize} vials`;
    if (prepSummary) prepSummary.textContent = `${plateSize}-vial plate selected`;
    if (prepTip) {
      const after = Math.max(0, budgetLeft - plateSize);
      const hint = plateSize <= 3
        ? "Agile probe — adapt quickly after each round."
        : (plateSize <= 6
          ? "Balanced screening plate — great mix of speed and exploration."
          : "Wide sweep — cover a big stretch of the 2D reaction map in one shot!");
      prepTip.textContent = `${hint} (${after} vials left after this round)`;
    }
    if (btnConfirmPlate) btnConfirmPlate.textContent = `Design my ${plateSize}-vial plate & open 2D map →`;
    if (plateSizeBadge) plateSizeBadge.textContent = `${plural} on plate`;
  }

  function renderTargetPills() {
    if (!targetPillsEl) return;
    if (targetVial >= plateSize) targetVial = 0;
    const html = [];
    for (let i = 0; i < plateSize; i++) {
      const active = i === targetVial ? "active" : "";
      html.push(`<button type="button" class="target-pill ${active}" data-target-vial="${i}">Vial ${i + 1}</button>`);
    }
    targetPillsEl.innerHTML = html.join("");
    targetPillsEl.querySelectorAll("[data-target-vial]").forEach((btn) => {
      btn.addEventListener("click", () => setTargetVial(+btn.dataset.targetVial));
    });
  }

  function setTargetVial(idx) {
    targetVial = Math.max(0, Math.min(plateSize - 1, idx));
    document.querySelectorAll(".vial-card").forEach((c) => {
      c.classList.toggle("targeted", +c.dataset.vialIdx === targetVial);
    });
    document.querySelectorAll(".target-pill").forEach((p) => {
      p.classList.toggle("active", +p.dataset.targetVial === targetVial);
    });
    drawSpaceMap();
  }

  function setVial(i, recipe, on) {
    const cb = document.getElementById(`use_${i}`);
    if (cb) cb.checked = on;
    factors.forEach((f) => {
      const sel = document.querySelector(`select[name="${f}_${i}"]`);
      if (sel && recipe[f] !== undefined) {
        const strV = String(recipe[f]);
        if ([...sel.options].some((o) => o.value === strV)) {
          sel.value = strV;
        } else {
          const numV = Number(recipe[f]);
          const match = [...sel.options].find((o) => Math.abs(Number(o.value) - numV) < 1e-6);
          if (match) sel.value = match.value;
        }
      }
    });
  }

  function diverseFill(count) {
    const tried = new Set(obsList.map((x) => x.key));
    const offset = obsList.length;
    for (let i = 0; i < count; i++) {
      let pick = {};
      for (let attempt = 0; attempt < 16; attempt++) {
        const cand = {};
        factors.forEach((f, fi) => {
          const lv = levels[f] || [];
          if (!lv.length) return;
          const stride = fi === 0 ? 1 : (fi + 2);
          const idx = (offset + i * stride + attempt * 3 + Math.floor(Math.random() * lv.length)) % lv.length;
          cand[f] = lv[idx];
        });
        pick = cand;
        if (!tried.has(recipeKey(cand))) {
          tried.add(recipeKey(cand));
          break;
        }
      }
      setVial(i, pick, true);
    }
  }

  let hasSeededInitialVials = false;
  function applyPlateSizeToBench() {
    for (let i = 0; i < maxPlate; i++) {
      const card = document.getElementById(`vial-${i}`);
      const cb = document.getElementById(`use_${i}`);
      const inPlate = i < plateSize;
      if (card) card.classList.toggle("view-hidden", !inPlate);
      if (cb) cb.checked = inPlate;
    }
    if (!hasSeededInitialVials) {
      diverseFill(plateSize);
      hasSeededInitialVials = true;
    }
    renderTargetPills();
    syncVials();
    setTargetVial(Math.min(targetVial, plateSize - 1));
  }

  function syncVials() {
    let count = 0;
    for (let i = 0; i < maxPlate; i++) {
      const cb = document.getElementById(`use_${i}`);
      const card = document.getElementById(`vial-${i}`);
      if (!cb || !card) continue;
      if (i >= plateSize) {
        cb.checked = false;
        card.classList.add("view-hidden");
        continue;
      }
      const on = cb.checked;
      card.classList.toggle("on", on);
      card.classList.toggle("off", !on);
      updateVialVisual(i);
      if (on) count++;
    }
    const label = count === 1 ? "Run 1 vial ▶" : `Run ${count}-vial plate ▶`;
    const disabled = count === 0 || (budgetLeft > 0 && count > budgetLeft);
    if (runBtn) { runBtn.textContent = label; runBtn.disabled = disabled; }
    if (runBtnTop) { runBtnTop.textContent = label; runBtnTop.disabled = disabled; }
    drawSpaceMap();
  }

  // Wire Step 1 plate preparation interactions
  if (!isFinished && stepPrepareEl && stepDesignEl) {
    document.querySelectorAll(".prep-slot").forEach((btn) => {
      btn.addEventListener("click", () => updatePrepUI(+btn.dataset.size));
    });
    document.querySelectorAll(".prep-chip").forEach((btn) => {
      btn.addEventListener("click", () => updatePrepUI(+btn.dataset.pickSize));
    });
    if (btnConfirmPlate) btnConfirmPlate.addEventListener("click", () => setBenchStep(2));
    if (btnEditPlate) btnEditPlate.addEventListener("click", () => setBenchStep(1));
    if (tabPrepare) tabPrepare.addEventListener("click", () => setBenchStep(1));
    if (tabDesign) tabDesign.addEventListener("click", () => setBenchStep(2));

    // Wire per-vial checkboxes, target buttons, and dropdowns
    for (let i = 0; i < maxPlate; i++) {
      const cb = document.getElementById(`use_${i}`);
      if (cb) cb.addEventListener("change", syncVials);
      const card = document.getElementById(`vial-${i}`);
      if (card) {
        card.addEventListener("click", (ev) => {
          if (ev.target.closest("input[type='checkbox']")) return;
          if (i < plateSize) setTargetVial(i);
        });
      }
    }
    bench.querySelectorAll("[data-target-vial]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setTargetVial(+btn.dataset.targetVial);
      });
    });
    bench.querySelectorAll("select[data-vial]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const vi = +sel.dataset.vial;
        updateVialVisual(vi);
        setTargetVial(vi);
      });
    });

    // Quick lab helpers
    const btnDiv = document.getElementById("btn-diverse");
    if (btnDiv) {
      btnDiv.addEventListener("click", () => {
        diverseFill(plateSize);
        syncVials();
      });
    }
    const btnBest = document.getElementById("btn-vary-best");
    if (btnBest) {
      if (!bestRun) btnBest.disabled = true;
      btnBest.addEventListener("click", () => {
        if (!bestRun) return;
        for (let i = 0; i < plateSize; i++) {
          const rec = { ...bestRun.design };
          const f = factors[i % factors.length];
          const lv = levels[f] || [];
          if (lv.length > 1) {
            const curStr = String(rec[f]);
            const others = lv.filter((x) => x !== curStr && Math.abs(Number(x) - Number(curStr)) > 1e-6);
            if (others.length) rec[f] = others[Math.floor(Math.random() * others.length)];
          }
          setVial(i, rec, true);
        }
        syncVials();
      });
    }
    const btnCopy = document.getElementById("btn-copy-v1");
    if (btnCopy) {
      btnCopy.addEventListener("click", () => {
        const baseRec = readVialRecipe(0);
        for (let i = 0; i < plateSize; i++) setVial(i, baseRec, true);
        syncVials();
      });
    }

    // Start each round cleanly on Step 1: Prepare your plate
    updatePrepUI(plateSize);
    setBenchStep(1);
  }

  // ---- Interactive 2D Reaction Space Map (Canvas: PCA & 48x36 Full Grid) -------------------------
  const mapCanvas = document.getElementById("space-map-canvas");
  const hoverReadout = document.getElementById("map-hover-readout");
  const mapVarNote = document.getElementById("map-var-note");
  const mapZoomBox = document.getElementById("map-zoom-controls");
  let mapMode = "pca"; // "pca" or "grid"
  let mapPoints = [];  // enriched array: { idx, px, py, gx, gy, key, recipe, label }
  let mapZoom = 1.0;
  let mapPanX = 0.0;
  let mapPanY = 0.0;
  let hoverIdx = -1;
  let isDragging = false;
  let dragMoved = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let panStartX = 0;
  let panStartY = 0;

  function buildMapPoints(raw) {
    const fns = raw.factors || factors;
    const lvs = raw.levels || levels;
    const nLig = (lvs[fns[0]] || []).length || 12;
    const nBase = (lvs[fns[1]] || []).length || 4;
    const nSolv = (lvs[fns[2]] || []).length || 4;
    const nConc = (lvs[fns[3]] || []).length || 3;
    const nTemp = (lvs[fns[4]] || []).length || 3;
    const cols = nLig * nBase;
    const rowsN = nSolv * nConc * nTemp;

    mapPoints = (raw.points || []).map((pt, idx) => {
      const [px, py, i0, i1, i2, i3, i4] = pt;
      const rec = {
        [fns[0]]: lvs[fns[0]][i0],
        [fns[1]]: lvs[fns[1]][i1],
        [fns[2]]: lvs[fns[2]][i2],
        [fns[3]]: lvs[fns[3]][i3],
        [fns[4]]: lvs[fns[4]][i4],
      };
      const col = i0 * nBase + i1;
      const row = i2 * (nConc * nTemp) + i4 * nConc + i3;
      const gx = (col + 0.5) / cols;
      const gy = (row + 0.5) / rowsN;
      return {
        idx,
        px,
        py,
        gx,
        gy,
        ligIdx: i0,
        solvIdx: i2,
        recipe: rec,
        key: recipeKey(rec),
        label: `${rec[fns[0]]} · ${rec[fns[1]]} · ${rec[fns[2]]} · ${rec[fns[3]]} M · ${rec[fns[4]]} °C`,
      };
    });
    if (mapVarNote && raw.variance_pct) {
      mapVarNote.textContent = `(1,728 recipes · PCA captures ${(raw.variance_pct[0] + raw.variance_pct[1]).toFixed(0)}% descriptor variance)`;
    }
  }

  function resizeMapCanvas() {
    if (!mapCanvas) return;
    const rect = mapCanvas.parentElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    mapCanvas.width = Math.round(rect.width * dpr);
    mapCanvas.height = Math.round(rect.height * dpr);
  }

  function ptToCanvas(pt, W, H) {
    if (mapMode === "grid") {
      const padL = 62, padR = 12, padT = 28, padB = 14;
      return [padL + pt.gx * (W - padL - padR), padT + pt.gy * (H - padT - padB)];
    }
    const pad = 26;
    const uW = W - 2 * pad;
    const uH = H - 2 * pad;
    const cx = pad + ((pt.px - 0.5) * mapZoom + 0.5 + mapPanX) * uW;
    const cy = pad + ((1 - pt.py - 0.5) * mapZoom + 0.5 + mapPanY) * uH;
    return [cx, cy];
  }

  function activeBatchMap() {
    const m = new Map();
    if (isFinished) return m;
    for (let i = 0; i < plateSize; i++) {
      const cb = document.getElementById(`use_${i}`);
      if (!cb || !cb.checked) continue;
      const k = recipeKey(readVialRecipe(i));
      if (!m.has(k)) m.set(k, []);
      m.get(k).push(i);
    }
    return m;
  }

  function drawSpaceMap() {
    if (!mapCanvas || !mapPoints.length) return;
    const ctx = mapCanvas.getContext("2d");
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = mapCanvas.width / dpr;
    const H = mapCanvas.height / dpr;
    if (W < 10 || H < 10) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0a1115";
    ctx.fillRect(0, 0, W, H);

    if (mapMode === "grid") {
      // Subtle ligand column bands + solvent row bands + labels
      const padL = 62, padR = 12, padT = 28, padB = 14;
      const gw = W - padL - padR;
      const gh = H - padT - padB;
      const ligs = levels.ligand || [];
      const solvs = levels.solvent || [];
      const nL = ligs.length || 12;
      const nS = solvs.length || 4;
      ctx.font = "600 9.5px system-ui, sans-serif";
      ctx.textAlign = "center";
      for (let li = 0; li < nL; li++) {
        const x0 = padL + (li / nL) * gw;
        const bw = gw / nL;
        if (li % 2 === 0) {
          ctx.fillStyle = "rgba(124, 188, 198, 0.04)";
          ctx.fillRect(x0, padT, bw, gh);
        }
        ctx.fillStyle = "#9eb2b9";
        const shortL = String(ligs[li] || "").replace(" HBF4", "").slice(0, 9);
        ctx.fillText(shortL, x0 + bw / 2, 17);
      }
      ctx.textAlign = "right";
      for (let si = 0; si < nS; si++) {
        const y0 = padT + (si / nS) * gh;
        const bh = gh / nS;
        if (si > 0) {
          ctx.strokeStyle = "rgba(168, 194, 202, 0.16)";
          ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(W - padR, y0); ctx.stroke();
        }
        ctx.fillStyle = "#9eb2b9";
        ctx.fillText(String(solvs[si] || "").slice(0, 8), padL - 6, y0 + bh / 2 + 3);
      }
    } else {
      // Subtle PCA quadrant grid
      ctx.strokeStyle = "rgba(168, 194, 202, 0.08)";
      ctx.lineWidth = 1;
      for (let g = 0.25; g <= 0.75; g += 0.25) {
        ctx.beginPath(); ctx.moveTo(W * g, 12); ctx.lineTo(W * g, H - 12); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(12, H * g); ctx.lineTo(W - 12, H * g); ctx.stroke();
      }
      ctx.fillStyle = "rgba(158, 178, 185, 0.45)";
      ctx.font = "600 10px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Chemical space PC1 →", 14, H - 8);
      ctx.textAlign = "right";
      ctx.fillText("↑ PC2 (Ligand · Base · Solvent · Conc · Temp)", W - 14, H - 8);
    }

    const batchMap = activeBatchMap();
    const showYou = !isFinished || (document.getElementById("rev-show-you")?.checked ?? true);
    const showBo = isFinished && (document.getElementById("rev-show-bo")?.checked ?? true);
    const showRnd = isFinished && (document.getElementById("rev-show-rnd")?.checked ?? false);
    const baseR = mapMode === "grid" ? Math.max(2.3, Math.min(4.2, W / 260)) : Math.max(2.4, Math.min(4.4, 2.5 * Math.sqrt(mapZoom)));

    // 1. Untested background dots
    ctx.fillStyle = "rgba(148, 176, 186, 0.30)";
    for (let i = 0; i < mapPoints.length; i++) {
      const pt = mapPoints[i];
      if ((showYou && historyByKey.has(pt.key)) || batchMap.has(pt.key)) continue;
      const [cx, cy] = ptToCanvas(pt, W, H);
      if (cx < -8 || cx > W + 8 || cy < -8 || cy > H + 8) continue;
      ctx.beginPath();
      ctx.arc(cx, cy, baseR, 0, Math.PI * 2);
      ctx.fill();
    }

    // 2. Post-game rival overlays (only when finished)
    if (showRnd && rivalsData.random && rivalsData.random.runs) {
      rivalsData.random.runs.forEach((rr) => {
        const pt = mapPoints[rr.idx];
        if (!pt) return;
        const [cx, cy] = ptToCanvas(pt, W, H);
        ctx.fillStyle = "rgba(184, 165, 220, 0.85)";
        ctx.beginPath();
        ctx.moveTo(cx, cy - 5.5); ctx.lineTo(cx + 5, cy + 4); ctx.lineTo(cx - 5, cy + 4);
        ctx.closePath(); ctx.fill();
      });
    }
    if (showBo && rivalsData.bo && rivalsData.bo.runs) {
      rivalsData.bo.runs.forEach((br) => {
        const pt = mapPoints[br.idx];
        if (!pt) return;
        const [cx, cy] = ptToCanvas(pt, W, H);
        ctx.fillStyle = "rgba(124, 188, 198, 0.9)";
        ctx.strokeStyle = "#0a1115";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx, cy - 5.8); ctx.lineTo(cx + 5.8, cy); ctx.lineTo(cx, cy + 5.8); ctx.lineTo(cx - 5.8, cy);
        ctx.closePath(); ctx.fill(); ctx.stroke();
      });
    }

    // 3. Player's previous tested points (GREEN = positive, RED = failed / < LOD)
    if (showYou) {
      for (let i = 0; i < mapPoints.length; i++) {
        const pt = mapPoints[i];
        const hist = historyByKey.get(pt.key);
        if (!hist) continue;
        const [cx, cy] = ptToCanvas(pt, W, H);
        if (cx < -12 || cx > W + 12 || cy < -12 || cy > H + 12) continue;
        if (hist.status === "ok" && hist.value !== null) {
          const isBest = bestRun && hist.value === bestRun.value;
          const r = baseR + 2.4 + (hist.value / 100) * 3.0;
          if (isBest) {
            ctx.beginPath();
            ctx.arc(cx, cy, r + 4, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(244, 185, 66, 0.85)";
            ctx.lineWidth = 2;
            ctx.stroke();
          }
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.fillStyle = hist.value >= 60 ? "#54e09b" : "#37b57a";
          ctx.fill();
          ctx.strokeStyle = "#0a1115";
          ctx.lineWidth = 1.3;
          ctx.stroke();
        } else {
          // Failed or < LOD -> RED
          const r = baseR + 2.5;
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.fillStyle = "#e56b65";
          ctx.fill();
          ctx.strokeStyle = "#0a1115";
          ctx.lineWidth = 1.3;
          ctx.stroke();
          if (hist.status === "failed") {
            ctx.strokeStyle = "#fff";
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(cx - 2.4, cy - 2.4); ctx.lineTo(cx + 2.4, cy + 2.4);
            ctx.moveTo(cx + 2.4, cy - 2.4); ctx.lineTo(cx - 2.4, cy + 2.4);
            ctx.stroke();
          }
        }
      }
    }

    // 4. Current batch vials -> bright AMBER-GOLD diamonds with vial numbers (1..N)
    if (!isFinished) {
      batchMap.forEach((vialIndices, key) => {
        const pt = mapPoints.find((p) => p.key === key);
        if (!pt) return;
        const [cx, cy] = ptToCanvas(pt, W, H);
        const isTargeted = vialIndices.includes(targetVial);
        const sz = isTargeted ? 9.5 : 7.5;
        if (isTargeted) {
          ctx.beginPath();
          ctx.arc(cx, cy, sz + 5, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(244, 185, 66, 0.65)";
          ctx.lineWidth = 2.2;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.moveTo(cx, cy - sz); ctx.lineTo(cx + sz, cy); ctx.lineTo(cx, cy + sz); ctx.lineTo(cx - sz, cy);
        ctx.closePath();
        ctx.fillStyle = "#f4b942";
        ctx.fill();
        ctx.strokeStyle = "#140e03";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        ctx.fillStyle = "#140e03";
        ctx.font = "800 9px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const lbl = vialIndices.length === 1 ? String(vialIndices[0] + 1) : `${vialIndices[0] + 1}+`;
        ctx.fillText(lbl, cx, cy + 0.5);
      });
    }

    // 5. Hovered point highlight ring
    if (hoverIdx >= 0 && hoverIdx < mapPoints.length) {
      const pt = mapPoints[hoverIdx];
      const [cx, cy] = ptToCanvas(pt, W, H);
      ctx.beginPath();
      ctx.arc(cx, cy, baseR + 6, 0, Math.PI * 2);
      ctx.strokeStyle = "#e8eef0";
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }

    ctx.restore();
  }

  function nearestPoint(clientX, clientY) {
    if (!mapCanvas || !mapPoints.length) return -1;
    const rect = mapCanvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    const W = rect.width;
    const H = rect.height;
    let bestI = -1;
    let bestD2 = 22 * 22;
    for (let i = 0; i < mapPoints.length; i++) {
      const [cx, cy] = ptToCanvas(mapPoints[i], W, H);
      const dx = cx - mx, dy = cy - my;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) { bestD2 = d2; bestI = i; }
    }
    return bestI;
  }

  function updateHoverReadout(idx) {
    if (!hoverReadout) return;
    if (idx < 0 || !mapPoints[idx]) {
      hoverReadout.textContent = isFinished
        ? "Hover any dot on the map to inspect its full recipe and outcome."
        : `Hover any dot to inspect · click to fill Vial ${targetVial + 1}.`;
      return;
    }
    const pt = mapPoints[idx];
    const hist = historyByKey.get(pt.key);
    let st = "Untested";
    if (hist) {
      st = hist.status === "ok" ? `Tested (Run #${hist.run}: ${hist.value.toFixed(1)}%)` : `Tested (Run #${hist.run}: ${hist.status})`;
    }
    const hint = isFinished ? "" : ` · click → Vial ${targetVial + 1}`;
    hoverReadout.textContent = `${pt.label} — ${st}${hint}`;
  }

  if (mapCanvas) {
    mapCanvas.addEventListener("mousemove", (ev) => {
      if (isDragging && mapMode === "pca") {
        const rect = mapCanvas.getBoundingClientRect();
        const dx = ev.clientX - dragStartX;
        const dy = ev.clientY - dragStartY;
        if (Math.hypot(dx, dy) > 4) dragMoved = true;
        mapPanX = panStartX + dx / Math.max(rect.width - 52, 1);
        mapPanY = panStartY + dy / Math.max(rect.height - 52, 1);
        drawSpaceMap();
        return;
      }
      const ni = nearestPoint(ev.clientX, ev.clientY);
      if (ni !== hoverIdx) {
        hoverIdx = ni;
        updateHoverReadout(hoverIdx);
        drawSpaceMap();
      }
    });
    mapCanvas.addEventListener("mouseleave", () => {
      isDragging = false;
      hoverIdx = -1;
      updateHoverReadout(-1);
      drawSpaceMap();
    });
    mapCanvas.addEventListener("mousedown", (ev) => {
      if (mapMode !== "pca") return;
      isDragging = true;
      dragMoved = false;
      dragStartX = ev.clientX;
      dragStartY = ev.clientY;
      panStartX = mapPanX;
      panStartY = mapPanY;
    });
    window.addEventListener("mouseup", () => { isDragging = false; });
    mapCanvas.addEventListener("click", (ev) => {
      if (dragMoved || isFinished) return;
      const ni = nearestPoint(ev.clientX, ev.clientY);
      if (ni < 0 || !mapPoints[ni]) return;
      const pt = mapPoints[ni];
      setVial(targetVial, pt.recipe, true);
      updateVialVisual(targetVial);
      // Auto-advance to the next vial in the plate so multi-vial map picking is effortless!
      const nextIdx = (targetVial + 1) % plateSize;
      setTargetVial(nextIdx);
      syncVials();
      updateHoverReadout(ni);
    });
    mapCanvas.addEventListener("wheel", (ev) => {
      if (mapMode !== "pca") return;
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.18 : 1 / 1.18;
      mapZoom = Math.max(1.0, Math.min(8.0, mapZoom * factor));
      if (mapZoom === 1.0) { mapPanX = 0; mapPanY = 0; }
      drawSpaceMap();
    }, { passive: false });

    const btnZIn = document.getElementById("map-zoom-in");
    const btnZOut = document.getElementById("map-zoom-out");
    const btnZRes = document.getElementById("map-zoom-reset");
    if (btnZIn) btnZIn.addEventListener("click", () => { mapZoom = Math.min(8, mapZoom * 1.35); drawSpaceMap(); });
    if (btnZOut) btnZOut.addEventListener("click", () => { mapZoom = Math.max(1, mapZoom / 1.35); if (mapZoom === 1) { mapPanX = 0; mapPanY = 0; } drawSpaceMap(); });
    if (btnZRes) btnZRes.addEventListener("click", () => { mapZoom = 1; mapPanX = 0; mapPanY = 0; drawSpaceMap(); });

    document.querySelectorAll("[data-map-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        mapMode = btn.dataset.mapMode || "pca";
        document.querySelectorAll("[data-map-mode]").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
        if (mapZoomBox) mapZoomBox.classList.toggle("view-hidden", mapMode !== "pca");
        drawSpaceMap();
      });
    });
    ["rev-show-you", "rev-show-bo", "rev-show-rnd"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("change", drawSpaceMap);
    });
    window.addEventListener("resize", () => { resizeMapCanvas(); drawSpaceMap(); });
  }

  // ---- Head-to-Head Discovery & Top-5% Coverage Curves SVG (You vs. BO vs. Random) ---------------
  const chartEl = document.getElementById("play-progress-svg");
  let curveMode = "yield";
  function renderRaceChart() {
    if (!chartEl || !obsList.length) return;
    const W = 520, H = 175, padL = 40, padR = 14, padT = 14, padB = 26;
    const maxRun = Math.max(6, obsList.length);
    const xOf = (r) => padL + ((r - 1) / Math.max(maxRun - 1, 1)) * (W - padL - padR);

    if (curveMode === "top5") {
      const yYou = (rivalsData.you && rivalsData.you.top5_curve) || [];
      const yBo = (rivalsData.bo && rivalsData.bo.top5_curve) || [];
      const yRnd = (rivalsData.random && rivalsData.random.top5_curve) || [];
      const ymax = Math.max(10, Math.ceil(Math.max(0, ...yYou, ...yBo, ...yRnd) / 5) * 5);
      const yOf = (y) => padT + (1 - Math.max(0, Math.min(ymax, y)) / ymax) * (H - padT - padB);
      const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Head-to-head top-5% coverage: You vs Bayesian Optimisation vs Random Search">`];
      [0, ymax / 2, ymax].forEach((v) => {
        parts.push(`<line x1="${padL}" x2="${W - padR}" y1="${yOf(v).toFixed(1)}" y2="${yOf(v).toFixed(1)}" class="grid"/>`);
        parts.push(`<text x="${padL - 6}" y="${(yOf(v) + 4).toFixed(1)}" class="tick" text-anchor="end">${v.toFixed(0)}%</text>`);
      });
      const drawLine = (arr, col, dash, w) => {
        if (!arr.length) return;
        const pts = arr.map((v, i) => `${xOf(i + 1).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
        if (arr.length > 1) {
          parts.push(`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${w}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`);
        }
        const last = arr[arr.length - 1];
        parts.push(`<circle cx="${xOf(arr.length).toFixed(1)}" cy="${yOf(last).toFixed(1)}" r="4" fill="${col}"/>`);
      };
      drawLine(yRnd, "#b8a5dc", "3 3", 1.9);
      drawLine(yBo, "#7cbcc6", "6 3", 2.2);
      drawLine(yYou, "#84bda4", "", 2.7);
      parts.push(`<text x="${W / 2}" y="${H - 5}" class="tick" text-anchor="middle">Experiment # (1 to ${obsList.length}) · % of hidden top-5% reactions found</text>`);
      parts.push("</svg>");
      chartEl.innerHTML = parts.join("");
      return;
    }

    const yOf = (y) => padT + (1 - Math.max(0, Math.min(100, y)) / 100) * (H - padT - padB);
    const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Head-to-head yield progress: You vs Bayesian Optimisation vs Random Search">`];
    [0, 50, 100].forEach((v) => {
      parts.push(`<line x1="${padL}" x2="${W - padR}" y1="${yOf(v).toFixed(1)}" y2="${yOf(v).toFixed(1)}" class="grid"/>`);
      parts.push(`<text x="${padL - 6}" y="${(yOf(v) + 4).toFixed(1)}" class="tick" text-anchor="end">${v}%</text>`);
    });
    const rndCurve = (rivalsData.random && rivalsData.random.curve) || [];
    if (rndCurve.length > 1) {
      const pts = rndCurve.map((v, i) => `${xOf(i + 1).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      parts.push(`<polyline points="${pts}" fill="none" stroke="#b8a5dc" stroke-width="1.9" stroke-dasharray="3 3" opacity="0.9"/>`);
    }
    const boCurve = (rivalsData.bo && rivalsData.bo.curve) || [];
    if (boCurve.length > 1) {
      const pts = boCurve.map((v, i) => `${xOf(i + 1).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      parts.push(`<polyline points="${pts}" fill="none" stroke="#7cbcc6" stroke-width="2.1" stroke-dasharray="6 3"/>`);
    }
    let bestSoFar = 0;
    const youPts = [];
    obsList.forEach((o) => {
      if (o.value !== null && o.value > bestSoFar) bestSoFar = o.value;
      youPts.push(`${xOf(o.run).toFixed(1)},${yOf(bestSoFar).toFixed(1)}`);
    });
    if (youPts.length > 1) {
      parts.push(`<polyline points="${youPts.join(" ")}" fill="none" stroke="#84bda4" stroke-width="2.6"/>`);
    }
    obsList.forEach((o) => {
      const cx = xOf(o.run).toFixed(1);
      if (o.status === "ok" && o.value !== null) {
        const isBest = bestRun && o.run === bestRun.run;
        const fill = isBest ? "#f4b942" : "#54e09b";
        const r = isBest ? 5.0 : 3.4;
        parts.push(`<circle cx="${cx}" cy="${yOf(o.value).toFixed(1)}" r="${r}" fill="${fill}"><title>Run #${o.run} (Round ${o.round}): ${o.value.toFixed(1)}%</title></circle>`);
      } else {
        parts.push(`<circle cx="${cx}" cy="${yOf(0).toFixed(1)}" r="3.2" fill="#e56b65"><title>Run #${o.run} (Round ${o.round}): ${o.status}</title></circle>`);
      }
    });
    parts.push(`<text x="${W / 2}" y="${H - 5}" class="tick" text-anchor="middle">Experiment # (1 to ${obsList.length}) · running best measured yield</text>`);
    parts.push("</svg>");
    chartEl.innerHTML = parts.join("");
  }
  renderRaceChart();
  document.querySelectorAll("[data-curve-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      curveMode = btn.dataset.curveMode || "yield";
      document.querySelectorAll("[data-curve-mode]").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
      renderRaceChart();
    });
  });

  // ---- Best Signals by Factor --------------------------------------------------------------------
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
      return `<li><span><b>${escHtml(f)}</b>: ${escHtml(topK)}</span><span class="val">${topV.toFixed(1)}%</span></li>`;
    });
    insEl.innerHTML = items.join("");
  }

  // ---- Multi-Series Regret Trajectory SVG (Finished Podium) --------------------------------------
  const regEl = document.getElementById("regret-svg");
  if (regEl && bench.dataset.regret) {
    const regYou = JSON.parse(bench.dataset.regret || "[]");
    const regBo = (rivalsData.bo && rivalsData.bo.score && rivalsData.bo.score.regret) || [];
    const regRnd = (rivalsData.random && rivalsData.random.score && rivalsData.random.score.regret) || [];
    const allR = [...regYou, ...regBo, ...regRnd];
    if (regYou.length) {
      const W = 520, H = 145, padL = 36, padR = 14, padT = 14, padB = 26;
      const ymax = Math.max(1.0, ...allR);
      const nLen = Math.max(regYou.length, regBo.length, regRnd.length, 2);
      const xOf = (i) => padL + (i / Math.max(nLen - 1, 1)) * (W - padL - padR);
      const yOf = (v) => padT + (1 - v / ymax) * (H - padT - padB);
      const poly = (arr, col, dash, w) => arr.length > 1
        ? `<polyline points="${arr.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="${w}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`
        : "";
      regEl.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Normalised regret curves: You vs Bayesian Opt vs Random">` +
        `<line x1="${padL}" x2="${W - padR}" y1="${yOf(0).toFixed(1)}" y2="${yOf(0).toFixed(1)}" class="pass"/>` +
        `<line x1="${padL}" x2="${W - padR}" y1="${yOf(1).toFixed(1)}" y2="${yOf(1).toFixed(1)}" class="grid"/>` +
        `<text x="${padL - 5}" y="${(yOf(0) + 4).toFixed(1)}" class="tick pass-label" text-anchor="end">0</text>` +
        `<text x="${padL - 5}" y="${(yOf(1) + 4).toFixed(1)}" class="tick" text-anchor="end">1</text>` +
        poly(regRnd, "#b8a5dc", "3 3", 1.9) +
        poly(regBo, "#7cbcc6", "6 3", 2.2) +
        poly(regYou, "#84bda4", "", 2.7) +
        `<text x="${W / 2}" y="${H - 5}" class="tick" text-anchor="middle">True normalised regret (0 = optimum) · sage = You · teal = BO · lavender = Random</text></svg>`;
    }
  }

  // ---- Experiment Record: Cartoon Reaction Vial Rack + Sortable Table ----------------------------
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
      const loadBtn = !isFinished && budgetLeft > 0
        ? `<button type="button" class="rec-load-btn" data-load-run="${o.run}">↩ Load into active vial</button>`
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
        setBenchStep(2);
        setVial(targetVial, found.design, true);
        syncVials();
        const card = document.getElementById(`vial-${targetVial}`);
        if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    });
  }

  if (rackEl && tableWrap && obsList.length) {
    renderRecordRack(currentSort);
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

  // ---- Fetch static 2D structures + public 2D Reaction Space Map ---------------------------------
  Promise.all([
    bench.dataset.reagentUrl ? fetch(bench.dataset.reagentUrl).then((r) => (r.ok ? r.json() : null)).catch(() => null) : null,
    bench.dataset.subUrl ? fetch(bench.dataset.subUrl).then((r) => (r.ok ? r.json() : null)).catch(() => null) : null,
    bench.dataset.mapUrl ? fetch(bench.dataset.mapUrl).then((r) => (r.ok ? r.json() : null)).catch(() => null) : null,
  ]).then(([rData, sData, mData]) => {
    REAGENTS = rData;
    SUBS = sData;
    SPACE_MAP = mData;
    renderReactionScheme();
    renderReagentShelf();
    if (!isFinished) {
      for (let i = 0; i < plateSize; i++) updateVialVisual(i);
    }
    renderRecordRack(currentSort);
    if (SPACE_MAP) {
      buildMapPoints(SPACE_MAP);
      resizeMapCanvas();
      drawSpaceMap();
    }
  });
})();
