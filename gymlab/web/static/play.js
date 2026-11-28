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
  const batchSize = +bench.dataset.batchSize || 5;
  const budgetLeft = +bench.dataset.budgetLeft || 0;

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

  // ---- Sortable Experiment Record table ---------------------------------------------------------
  const tbody = document.getElementById("record-body");
  const sortBtns = [...document.querySelectorAll("[data-sort]")];
  if (tbody && sortBtns.length) {
    const origRows = [...tbody.querySelectorAll("tr")];
    sortBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        sortBtns.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
        const mode = btn.dataset.sort;
        const rows = origRows.slice();
        if (mode === "yield") rows.sort((a, b) => (+b.dataset.yield || -9) - (+a.dataset.yield || -9));
        else if (mode === "newest") rows.reverse();
        tbody.replaceChildren(...rows);
      });
    });
  }
})();
