/* GymLab world explorer (D-065, D-069). One explorer world's true yield, fetched once per world and dial
   setting (viz/landscape.py) and sliced here, so axes, held factors and hover respond instantly.
   Continuous factors are drawn as smooth surfaces; component levels (ligands, bases, solvents) as
   separate strips or blocks, with nothing drawn between two chemicals. */
(function () {
  "use strict";
  const root = document.getElementById("explorer");
  if (!root || typeof THREE === "undefined") {
    const l = document.getElementById("loading");
    if (l) l.innerHTML = "<span>The 3D view could not load (three.js missing).</span>";
    return;
  }
  const API = root.dataset.api.replace(/\/0\/landscape$/, "");
  const SIZE = 8, H = 3.4;
  const $ = (id) => document.getElementById(id);
  const S = { seed: +root.dataset.initial || 1, dials: {}, edits: {}, base: null, touched: new Set(),
    d: null, coreData: null, ax: [0, 1], fixed: {}, order: {}, orderBy: {}, showPool: true, view: "truth",
    ligands: null, bases: null, solvents: null, substrates: null, tab: "core", molLeft: "chem", dialLeft: "core", molSec: "ligands" };
  const DIALS = [...document.querySelectorAll("input.dial")].map((el) => el.dataset.dial);
  const cache = new Map();
  let startEdits = null; // what-if settings from a shared link, applied once the world has loaded
  new URLSearchParams(location.search).forEach((v, k) => {
    if (k === "view") { if (v === "measured") S.view = "measured"; return; }
    if (k === "tab") { if (v === "dials" || v === "molecules" || v === "core") S.tab = v; return; }
    if (k === "ligands") { S.ligands = v.split(",").filter(Boolean); return; }
    if (k === "bases") { S.bases = v.split(v.includes("|") ? "|" : ",").filter(Boolean); return; }
    if (k === "solvents") { S.solvents = v.split("|").filter(Boolean); return; }
    if (k === "sub_aryl_bromide" || k === "sub_heteroarene") {
      if (v) { (S.substrates = S.substrates || {})[k.slice(4)] = v; }
      return;
    }
    if (k === "substrate") {
      const sv = +v;
      if (sv > 0 && sv <= 1) S.dials.substrate = +sv.toFixed(2);
      return;
    }
    if (k !== "world") (startEdits = startEdits || {})[k] = v;
  });
  document.querySelectorAll("[data-view]").forEach((x) => x.setAttribute("aria-selected", String(x.dataset.view === S.view)));

  // ---- colour map (relaxed coastal ocean-to-sand-to-shell), sRGB in, linear out ---------------
  const STOPS = [[0, 0.09, 0.18, 0.24], [0.2, 0.13, 0.31, 0.40], [0.45, 0.23, 0.50, 0.54],
    [0.68, 0.46, 0.69, 0.60], [0.85, 0.83, 0.69, 0.51], [1, 0.95, 0.92, 0.85]];
  const tmp = new THREE.Color();
  function cmap(t, k = 1) {
    t = Math.max(0, Math.min(1, t));
    for (let i = 0; i < STOPS.length - 1; i++) {
      const a = STOPS[i], b = STOPS[i + 1];
      if (t <= b[0]) {
        const f = (t - a[0]) / (b[0] - a[0]);
        tmp.setRGB((a[1] + f * (b[1] - a[1])) * k, (a[2] + f * (b[2] - a[2])) * k, (a[3] + f * (b[3] - a[3])) * k, THREE.SRGBColorSpace);
        return [tmp.r, tmp.g, tmp.b];
      }
    }
    return [1, 1, 1];
  }
  const GREY = (() => { tmp.setRGB(0.22, 0.25, 0.32, THREE.SRGBColorSpace); return [tmp.r, tmp.g, tmp.b]; })(); // failed run
  const cssColour = (t) => { const c = STOPS.reduce((acc, s) => (t >= s[0] ? s : acc), STOPS[0]); return `rgb(${c[1] * 255 | 0},${c[2] * 255 | 0},${c[3] * 255 | 0})`; };

  // ---- data -------------------------------------------------------------------------------------
  function decode(b64) {
    const bin = atob(b64), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Uint16Array(u8.buffer);
  }
  function prepare(d) {
    d.values = decode(d.yield_u16);
    d.measured = d.measured_u16 ? decode(d.measured_u16) : d.values;
    d.strides = d.shape.map((_, i) => d.shape.slice(i + 1).reduce((a, b) => a * b, 1));
    return d;
  }
  const F = () => S.d.factors;
  function yieldAt(levelIdx) { // levelIdx: one level index per factor; −1 marks a failed run
    let k = 0;
    for (let i = 0; i < levelIdx.length; i++) k += levelIdx[i] * S.d.strides[i];
    const raw = (S.view === "measured" ? S.d.measured : S.d.values)[k];
    return raw === S.d.failed_code ? -1 : raw * S.d.scale;
  }
  const fmt = (f, i) => {
    const v = F()[f].levels[i];
    return F()[f].kind === "component" ? v : `${+(+v).toPrecision(3)}${F()[f].unit ? " " + unit(F()[f].unit) : ""}`;
  };
  const isPool = (f, i) => F()[f].kind === "component" || F()[f].pool_levels.some((p) => Math.abs(p - F()[f].levels[i]) < 1e-6);

  function query(dials, edits, ligands, bases, solvents, substrates) {
    const q = new URLSearchParams();
    if (ligands && ligands.length) q.set("ligands", ligands.join(","));
    if (bases && bases.length) q.set("bases", bases.join("|"));
    if (solvents && solvents.length) q.set("solvents", solvents.join("|"));
    if (substrates) {
      Object.keys(substrates).sort().forEach((r) => {
        if (substrates[r]) q.set(`sub_${r}`, String(substrates[r]));
      });
    }
    Object.keys(dials).sort().forEach((k) => { if (dials[k]) q.set(k, dials[k]); });
    Object.keys(edits).sort().forEach((k) => q.set(k, edits[k]));
    const s = q.toString();
    return s ? `?${s}` : "";
  }
  function syncURL() {
    const q = query(S.dials, S.edits, S.ligands, S.bases, S.solvents, S.substrates);
    const t = S.tab !== "core" ? `&tab=${S.tab}` : "";
    history.replaceState(null, "", `?world=${S.seed}${q ? "&" + q.slice(1) : ""}${S.view === "measured" ? "&view=measured" : ""}${t}`);
  }
  function syncSeedLabels() {
    if ($("hdr-seed")) $("hdr-seed").textContent = String(S.seed);
    document.querySelectorAll(".ctx-seed").forEach((el) => { el.textContent = String(S.seed); });
    const hasMod = Object.keys(S.dials).length || Object.keys(S.edits).length
      || (S.ligands && S.ligands.length) || (S.bases && S.bases.length)
      || (S.solvents && S.solvents.length) || (S.substrates && Object.keys(S.substrates).length);
    if ($("world-badge-title")) {
      $("world-badge-title").textContent = hasMod ? `Your world · Seed #${S.seed} (modified)` : `Core world · Seed #${S.seed}`;
    }
    if ($("world-badge-sub")) {
      $("world-badge-sub").textContent = hasMod
        ? `Built from Seed #${S.seed} with active dials / molecule changes`
        : "Simulated palladium reaction (before difficulty dials)";
    }
  }
  function leftMode() {
    if (S.tab === "core") return "shields";
    if (S.tab === "dials") return S.dialLeft; // "core" | "shields"
    return S.molLeft; // "chem" | "core" | "shields"
  }
  async function ensureCoreData() {
    const seed = S.seed, key = `${seed}`;
    if (S.coreData && S.coreData._seed === seed) return;
    if (cache.has(key)) { S.coreData = cache.get(key); S.coreData._seed = seed; return; }
    try {
      const r = await fetch(`${API}/${seed}/landscape`);
      const body = await r.json();
      if (!r.ok) return;
      const d = prepare(body);
      d._seed = seed;
      cache.set(key, d);
      if (S.seed === seed) { S.coreData = d; rebuildRef(); }
    } catch (_) { /* ignore */ }
  }
  function setMolLeft(mode) {
    if (S.tab === "dials" && mode !== "chem") S.dialLeft = mode;
    else S.molLeft = mode;
    syncStagePanes();
  }
  function syncStagePanes() {
    const mode = leftMode();
    const isChem = mode === "chem";
    if ($("ref-pane")) $("ref-pane").hidden = isChem;
    if ($("mol-pane")) $("mol-pane").hidden = !isChem;
    if ($("right-switch")) $("right-switch").hidden = S.tab === "core";
    if ($("sw-chem")) $("sw-chem").hidden = S.tab !== "molecules";
    document.querySelectorAll("[data-mol-left]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.molLeft === mode)));
    if ($("stage")) $("stage").classList.add("dual");
    if (mode === "core") ensureCoreData();
    if (S.d) { rebuild(); summary(); }
    if (!isChem) rebuildRef();
    else renderStudio();
    requestAnimationFrame(resize);
  }
  function setTab(tab) {
    S.tab = tab;
    document.querySelectorAll("[data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
    document.querySelectorAll("[data-tab-panel]").forEach((p) => { p.hidden = p.dataset.tabPanel !== tab; });
    if ($("drawer-view")) $("drawer-view").open = tab === "core";
    syncURL();
    syncSeedLabels();
    syncStagePanes();
  }
  document.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  document.querySelectorAll("[data-jump]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.jump)));
  document.querySelectorAll("[data-mol-left]").forEach((b) => b.addEventListener("click", () => setMolLeft(b.dataset.molLeft)));
  function setMolSec(sec, scrollStudio) {
    S.molSec = sec;
    document.querySelectorAll("[data-mol-sec]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.molSec === sec)));
    document.querySelectorAll("[data-mol-panel]").forEach((p) => { p.hidden = p.dataset.molPanel !== sec; });
    if (scrollStudio && leftMode() === "chem") {
      const target = $(`studio-sec-${sec}`);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }
  document.querySelectorAll("[data-mol-sec]").forEach((b) => b.addEventListener("click", () => setMolSec(b.dataset.molSec, true)));
  if ($("go-dials")) $("go-dials").addEventListener("click", () => setTab("dials"));
  if ($("go-molecules")) $("go-molecules").addEventListener("click", () => setTab("molecules"));
  if ($("gen-sub")) {
    $("gen-sub").addEventListener("click", () => {
      if (SUB_ROLES.every(({ key }) => SUB.dist[key] === 0)) {
        SUB_ROLES.forEach(({ key }) => setSubDist(key, 0.5, 0));
      }
      SUB.legacy = false;
      S.dials = dialsFromUI();
      S.edits = editsFromUI();
      S.ligands = ligandsFromUI();
      S.bases = basesFromUI();
      S.solvents = solventsFromUI();
      S.substrates = substratesFromUI();
      load();
    });
  }
  if ($("rand-sub")) {
    $("rand-sub").addEventListener("click", () => {
      SUB.legacy = false;
      SUB_ROLES.forEach(({ key }) => {
        const d = +((1 + Math.floor(Math.random() * 20)) * 0.05).toFixed(2);
        const band = subBand(key, d);
        const idx = band.length ? Math.floor(Math.random() * band.length) : 0;
        setSubDist(key, d, idx);
      });
      renderStudioSubstrates();
      pending();
    });
  }
  if ($("reset-sub")) {
    $("reset-sub").addEventListener("click", () => {
      resetSubUI();
      S.dials = dialsFromUI();
      S.edits = editsFromUI();
      S.ligands = ligandsFromUI();
      S.bases = basesFromUI();
      S.solvents = solventsFromUI();
      S.substrates = null;
      load();
    });
  }
  function dialsFromUI() {
    const out = {};
    DIALS.forEach((k) => { const v = +(+$(k).value).toFixed(2); if (v) out[k] = v; });
    if (SUB.legacy && S.dials.substrate) out.substrate = S.dials.substrate;
    return out;
  }
  function setDialsUI(values) {
    DIALS.forEach((k) => { $(k).value = values[k] || 0; $(`v-${k}`).textContent = (+$(k).value).toFixed(2); });
  }
  async function load() {
    const q = query(S.dials, S.edits, S.ligands, S.bases, S.solvents, S.substrates), key = `${S.seed}${q}`;
    showLoading(true);
    try {
      if (!cache.has(key)) {
        const r = await fetch(`${API}/${S.seed}/landscape${q}`);
        const body = await r.json();
        if (!r.ok) throw new Error(body.error || r.statusText);
        cache.set(key, prepare(body));
      }
      const first = !S.d, sig = S.d && levelsSig(S.d);
      S.d = cache.get(key);
      if (!q) { S.coreData = S.d; S.coreData._seed = S.seed; }
      else ensureCoreData();
      if (first) initControls();
      else refreshFixedFromBest(sig !== levelsSig(S.d)); // a new ligand set: hold the new best
      if (!S.base && !Object.keys(S.edits).length) {
        S.base = S.d.model;
        initParams();
        if (startEdits) { // a shared what-if link: set the sliders from it and compute once
          applyToUI(startEdits);
          startEdits = null;
          S.dials = dialsFromUI();
          S.edits = editsFromUI();
          if (Object.keys(S.edits).length && $("drawer-kinetics")) $("drawer-kinetics").open = true;
          if (Object.keys(S.dials).length || Object.keys(S.edits).length) { load(); return; }
        }
      }
      syncSubFromActive();
      syncURL(); // shareable: the address holds the world, dials, edits and view
      syncSeedLabels();
      loadCore();
      rebuild();
      rebuildRef();
      summary();
      renderStudio();
      pending();
    } catch (e) {
      const msg = document.createElement("span"); // as text: messages can echo the request
      msg.textContent = `Could not build the world: ${String(e.message || e)}`;
      $("loading").replaceChildren(msg);
      return;
    }
    showLoading(false);
  }

  // ---- model parameters: set, then Compute (the server runs the real engine; D-066) ---------------
  const PARAMS = [
    { key: "k_cat", label: "Turnover rate", kind: "mult", help: "How fast the catalytic cycle makes product." },
    { key: "k_side", label: "Side-reaction rate", kind: "mult", help: "How fast starting material is lost to the by-product." },
    { key: "k_dec", label: "Catalyst decomposition rate", kind: "mult", help: "How fast the catalyst dies." },
    { key: "E_cat", label: "Turnover activation energy", kind: "energy", proc: "cat", help: "Higher: turnover speeds up more with temperature." },
    { key: "E_side", label: "Side-reaction activation energy", kind: "energy", proc: "side", help: "Higher: the side reaction gains more from heat." },
    { key: "E_dec", label: "Decomposition activation energy", kind: "energy", proc: "dec", help: "Higher: the catalyst dies faster when hot." },
    { key: "time_h", label: "Reaction time", kind: "time", help: "How long each reaction runs (24 h in the real experiments)." },
    { key: "beta_scale", label: "Molecular property strength", kind: "scale", help: "How strongly ligand, base and solvent properties affect speed (×0: all molecules act alike)." },
    { key: "re_scale", label: "Molecule-specific quirks", kind: "scale", help: "Individual quirks of each chemical not explained by its measured properties." },
  ];
  const SPEC = {
    mult: { min: -3, max: 3, step: 0.01, init: () => 0, show: (v) => `×${fmtNum(Math.exp(v))}`, send: (v) => +Math.min(20, Math.max(0.05, Math.exp(v))).toPrecision(3), same: (v) => Math.abs(v) < 1e-3 },
    energy: { min: 30, max: 180, step: 0.5, init: (p) => S.base.energy[p.proc], show: (v) => `${(+v).toFixed(1)} kJ/mol`, send: (v) => +(+v).toFixed(1), same: (v, p) => Math.abs(v - S.base.energy[p.proc]) < 0.3 },
    time: { min: Math.log(0.25), max: Math.log(96), step: 0.01, init: () => Math.log(S.base.time_h), show: (v) => `${fmtNum(Math.exp(v))} h`, send: (v) => +Math.exp(v).toPrecision(3), same: (v) => Math.abs(v - Math.log(S.base.time_h)) < 0.006 },
    scale: { min: 0, max: 2, step: 0.05, init: () => 1, show: (v) => `×${(+v).toFixed(2)}`, send: (v) => +(+v).toFixed(2), same: (v) => Math.abs(v - 1) < 1e-3 },
  };
  const fmtNum = (x) => (x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x.toPrecision(2));
  function initParams() {
    const box = $("params");
    box.innerHTML = "";
    PARAMS.forEach((p) => {
      const sp = SPEC[p.kind], div = document.createElement("div");
      div.className = "ctl";
      div.id = `ctl-${p.key}`;
      div.innerHTML = `<div class="ctl-head"><span>${p.label}</span><span class="ctl-val"></span></div>`;
      const inp = document.createElement("input");
      Object.assign(inp, { type: "range", min: sp.min, max: sp.max, step: sp.step, id: `p-${p.key}` });
      inp.value = sp.init(p);
      inp.setAttribute("aria-label", p.label);
      const help = document.createElement("p");
      help.textContent = p.help;
      const show = () => { div.querySelector(".ctl-val").textContent = sp.show(+inp.value); };
      inp.addEventListener("input", () => { S.touched.add(p.key); show(); pending(); });
      show();
      div.append(inp, help);
      box.appendChild(div);
    });
    const g = S.base.gate, gd = $("g-desc");
    gd.innerHTML = "";
    S.base.gate_descriptors.forEach((d) => gd.add(new Option(d.replace(".", " · "), d)));
    $("g-on").checked = !!g;
    gd.value = g ? g.descriptor : S.base.gate_descriptors[0];
    $("g-sign").value = g ? String(g.sign) : "1";
    $("g-theta").value = g ? g.theta : 0;
    $("g-width").value = g ? g.width : 0.3;
    showGate();
  }
  function showGate() {
    $("gate-ctl").hidden = !$("g-on").checked;
    $("v-g-theta").textContent = `${(+$("g-theta").value).toFixed(2)} z`;
    $("v-g-width").textContent = `${(+$("g-width").value).toFixed(2)} z`;
  }
  ["g-on", "g-desc", "g-sign", "g-theta", "g-width"].forEach((id) => $(id).addEventListener("input", () => { S.touched.add("gate"); showGate(); pending(); }));
  function editsFromUI() {
    const e = {};
    if (!S.base) return e;
    PARAMS.forEach((p) => {
      const v = +$(`p-${p.key}`).value, sp = SPEC[p.kind];
      const edited = S.touched.has(p.key) && !sp.same(v, p);
      $(`ctl-${p.key}`).classList.toggle("edited", edited);
      if (edited) e[p.key] = sp.send(v);
    });
    const g = S.base.gate, on = $("g-on").checked;
    const ui = { descriptor: $("g-desc").value, sign: +$("g-sign").value, theta: +(+$("g-theta").value).toFixed(2), width: +(+$("g-width").value).toFixed(2) };
    const changed = S.touched.has("gate") && (on !== !!g || (on && g && (ui.descriptor !== g.descriptor || ui.sign !== g.sign
      || Math.abs(ui.theta - g.theta) > 0.01 || Math.abs(ui.width - g.width) > 0.01)));
    if (changed) {
      e.gate = on ? "on" : "off";
      if (on) Object.assign(e, { gate_desc: ui.descriptor, gate_sign: ui.sign, gate_theta: ui.theta, gate_width: ui.width });
    }
    return e;
  }
  function applyToUI(e) {
    PARAMS.forEach((p) => {
      if (!(p.key in e)) return;
      const v = +e[p.key], inp = $(`p-${p.key}`);
      if (!Number.isFinite(v)) return;
      inp.value = p.kind === "mult" || p.kind === "time" ? Math.log(v) : v;
      inp.dispatchEvent(new Event("input"));
    });
    if (e.gate === "on" || e.gate === "off") {
      $("g-on").checked = e.gate === "on";
      if (e.gate_desc) $("g-desc").value = e.gate_desc;
      if (e.gate_sign) $("g-sign").value = +e.gate_sign >= 0 ? "1" : "-1";
      if (e.gate_theta !== undefined) $("g-theta").value = e.gate_theta;
      if (e.gate_width !== undefined) $("g-width").value = e.gate_width;
      $("g-on").dispatchEvent(new Event("input"));
    }
    DIALS.forEach((k) => { if (e[k] !== undefined) { $(k).value = e[k]; $(`v-${k}`).textContent = (+e[k]).toFixed(2); } });
  }
  function pending() {
    const dials = dialsFromUI(), edits = editsFromUI();
    const ligs = ligandsFromUI(), bases = basesFromUI(), solvs = solventsFromUI();
    const subs = SUB.legacy ? S.substrates : substratesFromUI();
    const ui = query(dials, edits, ligs, bases, solvs, subs);
    const now = query(S.dials, S.edits, S.ligands, S.bases, S.solvents, S.substrates);
    const waiting = ui !== now;
    $("pending").hidden = !waiting;
    $("compute").classList.toggle("ready", waiting);
    const dialCount = Object.keys(dials).filter((k) => k !== "substrate").length;
    const editCount = Object.keys(edits).filter((k) => !k.startsWith("gate_")).length;
    const dp = $("tab-dials-pill");
    if (dp) {
      const total = dialCount + editCount;
      dp.textContent = total ? `${total} active` : "all off";
      dp.classList.toggle("active", total > 0);
    }
    const pb = $("param-badge");
    if (pb) {
      pb.textContent = editCount ? `${editCount} edited` : "default";
      pb.classList.toggle("active", editCount > 0);
    }
    const hasLig = !!(ligs && ligs.length), hasSolv = !!(solvs && solvs.length);
    const hasBase = !!(bases && bases.length);
    const hasSub = !!(subs && Object.keys(subs).length) || !!dials.substrate;
    if ($("mdot-lig")) $("mdot-lig").hidden = !hasLig;
    if ($("mdot-solv")) $("mdot-solv").hidden = !hasSolv;
    if ($("mdot-base")) $("mdot-base").hidden = !hasBase;
    if ($("mdot-sub")) $("mdot-sub").hidden = !hasSub;
    const mp = $("tab-mol-pill");
    if (mp) {
      const activeKinds = [hasLig && "ligands", hasSolv && "solvents", hasBase && "bases", hasSub && "substrates"].filter(Boolean);
      mp.textContent = activeKinds.length === 0 ? "default" : activeKinds.length === 1 ? activeKinds[0] : `${activeKinds.length} swapped`;
      mp.classList.toggle("active", activeKinds.length > 0);
    }
  }
  $("compute").addEventListener("click", () => {
    S.dials = dialsFromUI();
    S.edits = editsFromUI();
    S.ligands = ligandsFromUI();
    S.bases = basesFromUI();
    S.solvents = solventsFromUI();
    if (!SUB.legacy) {
      delete S.dials.substrate;
      S.substrates = substratesFromUI();
    }
    load();
  });
  $("reset").addEventListener("click", () => {
    S.touched.clear();
    setDialsUI({});
    resetSubUI();
    if (S.base) initParams();
    S.dials = {};
    S.edits = {};
    S.ligands = null;
    S.bases = null;
    S.solvents = null;
    S.substrates = null;
    if (L.cat) { L.work = originals(); drawLigands(); listLigands(); }
    if (SolvP) SolvP.reset(true);
    if (BaseP) BaseP.reset(true);
    load();
  });
  const levelsSig = (d) => d.factors.map((f) => f.levels.join("|")).join("#");

  // ---- ligands: swap in kraken phosphines (two-gate safe zone by default, D-086) -----------------
  const L = { cat: null, work: null, sel: -1, idx: new Map(), hull: [], view: null, showOut: false, svgs: null };
  let SolvP = null, BaseP = null;
  const LIG_API = API.replace(/worlds$/, "ligands");
  const originals = () => L.cat.original.map((o) => o.entry);
  const sameList = (a, b) => a.length === b.length && a.every((e, i) => e === b[i]);
  function ligandsFromUI() { return L.cat && L.work && !sameList(L.work, originals()) ? L.work.slice() : null; }
  const nameOf = (e) => (L.cat.original.find((o) => o.entry === e) || { name: e }).name;
  function hullOf(pts) { // Andrew's monotone chain
    const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], hi = [];
    for (const q of p) { while (lo.length > 1 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
    for (const q of p.reverse()) { while (hi.length > 1 && cross(hi[hi.length - 2], hi[hi.length - 1], q) <= 0) hi.pop(); hi.push(q); }
    return lo.slice(0, -1).concat(hi.slice(0, -1));
  }
  function updateLigNote() {
    if (!L.cat) return;
    const nIn = L.cat.n_inside, nOrig = L.cat.original.length, nNew = Math.max(0, nIn - nOrig);
    $("lig-note").innerHTML = `Showing the <b>${nIn}</b> in-domain phosphines (<b>${nOrig} original Shields + ${nNew} two-gate safe</b>). Click any dot to inspect its 2D chemical structure and swap it in.`;
  }
  async function initLigandStructures() {
    if (!root.dataset.ligStructApi) return;
    try {
      const r = await fetch(root.dataset.ligStructApi);
      if (!r.ok) return;
      const body = await r.json();
      if (body && body.svgs) { L.svgs = body.svgs; if (L.sel >= 0) pickLigand(L.sel); renderStudio(); }
    } catch (_) { /* optional on servers without the uploaded bundle */ }
  }
  async function initLigands() {
    try {
      const r = await fetch(LIG_API);
      const body = await r.json();
      if (!r.ok) throw new Error(body.error || r.statusText);
      if (body.descriptors.length < 2) throw new Error("the ligand map needs two descriptors");
      L.cat = body;
      body.entry.forEach((e, i) => L.idx.set(e, i));
      const xy = body.map.xy, orig = originals().map((e) => L.idx.get(e)).map((i) => [xy[0][i], xy[1][i]]);
      L.anchor = orig; // the Shields ligands, always on the map
      L.hull = body.map.region === "hull" ? hullOf(orig) : [];
      L.work = S.ligands ? S.ligands.filter((e) => L.idx.has(e)) : originals();
      updateLigNote();
      $("lig-ui").hidden = false;
      drawLigands();
      listLigands();
      renderStudioLigands();
      if (L.work.length) pickLigand(L.idx.get(L.work[0]));
      initLigandStructures();
    } catch (e) {
      $("lig-note").textContent = `Kraken ligands are not available here: ${String(e.message || e)}.`;
    }
  }
  function visibleLigIdx(i) { return L.showOut || L.cat.inside[i] || L.work.includes(L.cat.entry[i]); }
  function ligView() {
    const c = $("lig-map"), pad = 34, xs = L.cat.map.xy[0], ys = L.cat.map.xy[1];
    let x0, x1, y0, y1;
    if (!L.showOut) {
      const vis = [];
      for (let i = 0; i < L.cat.entry.length; i++) if (visibleLigIdx(i)) vis.push(i);
      const vx = vis.map((i) => xs[i]), vy = vis.map((i) => ys[i]);
      const dx = (Math.max(...vx) - Math.min(...vx)) * 0.1 || 1;
      const dy = (Math.max(...vy) - Math.min(...vy)) * 0.1 || 1;
      x0 = Math.min(...vx) - dx; x1 = Math.max(...vx) + dx;
      y0 = Math.min(...vy) - dy; y1 = Math.max(...vy) + dy;
    } else {
      const q = (a, f) => { const s = a.slice().sort((u, v) => u - v); return s[Math.floor(f * (s.length - 1))]; };
      x0 = Math.min(q(xs, 0.02), ...L.anchor.map((h) => h[0])); x1 = Math.max(q(xs, 0.98), ...L.anchor.map((h) => h[0]));
      y0 = Math.min(q(ys, 0.02), ...L.anchor.map((h) => h[1])); y1 = Math.max(q(ys, 0.98), ...L.anchor.map((h) => h[1]));
    }
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    return {
      px: (x) => pad + ((clamp(x, x0, x1) - x0) / (x1 - x0 || 1)) * (c.width - 1.5 * pad),
      py: (y) => c.height - pad - ((clamp(y, y0, y1) - y0) / (y1 - y0 || 1)) * (c.height - 1.5 * pad),
    };
  }
  function drawLigands() {
    const c = $("lig-map"), g = c.getContext("2d"), v = (L.view = ligView()), z = L.cat.map.xy;
    g.clearRect(0, 0, c.width, c.height);
    g.fillStyle = "#121c21"; g.fillRect(0, 0, c.width, c.height);
    const inWorld = new Set(L.work), orig = new Set(originals());
    const dotR = L.showOut ? 2 : 4.2;
    for (let i = 0; i < L.cat.entry.length; i++) {
      if (!visibleLigIdx(i)) continue;
      g.fillStyle = L.cat.inside[i] ? "rgba(158,178,185,0.78)" : "rgba(212,163,115,0.52)";
      g.beginPath(); g.arc(v.px(z[0][i]), v.py(z[1][i]), dotR, 0, 7); g.fill();
    }
    if (L.hull.length) {
      g.setLineDash([6, 5]); g.strokeStyle = "rgba(124,188,198,0.9)"; g.lineWidth = 2;
      g.beginPath(); L.hull.forEach((h, k) => (k ? g.lineTo(v.px(h[0]), v.py(h[1])) : g.moveTo(v.px(h[0]), v.py(h[1])))); g.closePath(); g.stroke();
      g.setLineDash([]);
    }
    orig.forEach((e) => { const i = L.idx.get(e); g.strokeStyle = "#7cbcc6"; g.lineWidth = 2.4; g.beginPath(); g.arc(v.px(z[0][i]), v.py(z[1][i]), 7.5, 0, 7); g.stroke(); });
    inWorld.forEach((e) => { const i = L.idx.get(e); g.fillStyle = "#84bda4"; g.beginPath(); g.arc(v.px(z[0][i]), v.py(z[1][i]), 5.2, 0, 7); g.fill(); });
    if (L.sel >= 0 && visibleLigIdx(L.sel)) { g.strokeStyle = "#fff"; g.lineWidth = 2.6; g.beginPath(); g.arc(v.px(z[0][L.sel]), v.py(z[1][L.sel]), 10.5, 0, 7); g.stroke(); }
    g.fillStyle = "#9eb2b9"; g.font = "19px system-ui, sans-serif";
    const [lx, ly] = L.cat.map.labels.map((s) => s.split(" (")[0]);
    g.fillText(`${lx} →`, c.width - 140, c.height - 8);
    g.save(); g.translate(18, 145); g.rotate(-Math.PI / 2); g.fillText(`${ly} →`, 0, 0); g.restore();
    $("lig-count").textContent = `${L.work.length} selected`;
    $("lig-count").classList.toggle("active", !sameList(L.work, originals()));
  }
  function pickLigand(i) {
    L.sel = i;
    const e = L.cat.entry[i], inside = L.cat.inside[i], d = L.cat.descriptors, raw = L.cat.raw;
    const el = $("lig-pick");
    el.innerHTML = "";
    const head = document.createElement("div");
    const detail = d.length === 2
      ? `${d[0]} ${(+raw[0][i]).toFixed(1)} · ${d[1]} ${(+raw[1][i]).toFixed(4)}`
      : (inside ? "passes two-gate test (safe zone)"
        : `outside range on ${L.cat.n_outside_descriptors[i]} of ${d.length} properties`);
    head.innerHTML = `<b></b> · <span class="tag ${inside ? "in" : "out"}">${inside ? "safe zone" : "extrapolation"}</span> · ${detail}`;
    head.querySelector("b").textContent = nameOf(e);
    const smi = document.createElement("code");
    smi.textContent = L.cat.smiles[i];
    el.append(head, smi);
    const svgBox = $("lig-svg");
    if (svgBox) {
      if (L.svgs && L.svgs[e]) {
        svgBox.innerHTML = L.svgs[e];
      } else if (!inside) {
        svgBox.innerHTML = `<span class="small">2D drawings are pre-rendered for the 92 in-domain ligands</span>`;
      } else {
        svgBox.innerHTML = `<span class="small">Upload ligand structures to Railway with <code>python -m gymlab.web.upload_railway</code></span>`;
      }
    }
    $("lig-add").disabled = L.work.includes(e) || L.work.length >= 16;
    drawLigands();
  }
  function listLigands() {
    const ul = $("lig-list");
    ul.innerHTML = "";
    L.work.forEach((e) => {
      const i = L.idx.get(e), li = document.createElement("li");
      const name = document.createElement("button");
      name.type = "button"; name.className = "lig-name"; name.textContent = nameOf(e);
      name.onclick = () => pickLigand(i);
      const tag = document.createElement("span");
      tag.className = `tag ${L.cat.inside[i] ? "in" : "out"}`; tag.textContent = L.cat.inside[i] ? "safe" : "outside";
      const rm = document.createElement("button");
      rm.type = "button"; rm.className = "lig-rm"; rm.textContent = "×"; rm.title = "Remove from this world";
      rm.disabled = L.work.length <= 2;
      rm.onclick = () => { L.work = L.work.filter((x) => x !== e); changed(); };
      li.append(name, tag, rm);
      ul.appendChild(li);
    });
  }
  function changed() { drawLigands(); listLigands(); if (L.sel >= 0) pickLigand(L.sel); renderStudio(); pending(); }
  if ($("lig-show-out")) {
    $("lig-show-out").addEventListener("change", (ev) => {
      L.showOut = ev.target.checked;
      updateLigNote();
      drawLigands();
    });
  }
  $("lig-map").addEventListener("click", (ev) => {
    if (!L.cat) return;
    const c = $("lig-map"), x = (ev.offsetX * c.width) / c.clientWidth, y = (ev.offsetY * c.height) / c.clientHeight;
    let best = -1, bd = 18 * 18;
    for (let i = 0; i < L.cat.entry.length; i++) {
      if (!visibleLigIdx(i)) continue;
      const dx = L.view.px(L.cat.map.xy[0][i]) - x, dy = L.view.py(L.cat.map.xy[1][i]) - y, d2 = dx * dx + dy * dy;
      if (d2 < bd) { bd = d2; best = i; }
    }
    if (best >= 0) pickLigand(best);
  });

  // ---- ChemDraw-style 2D Molecule Comparison Studio (Ligands + Solvents + Bases + Substrates) ----
  const SUB_ROLES = [
    { key: "aryl_bromide", label: "Aryl bromide", origName: "1-bromo-2-fluorobenzene" },
    { key: "heteroarene", label: "Heteroarene", origName: "1-methylimidazole-4-carbonitrile" },
  ];
  const SUB = {
    d: null,
    legacy: !!S.dials.substrate,
    dist: { aryl_bromide: 0, heteroarene: 0 },
    idx: { aryl_bromide: 0, heteroarene: 0 },
    picked: { aryl_bromide: null, heteroarene: null },
  };
  function subBand(role, dist) {
    if (!SUB.d || dist <= 0) return [];
    const rows = (SUB.d.roles[role] || []).filter((r) => r.similarity < 0.999);
    const target = 0.60 - 0.25 * dist;
    let near = rows.filter((r) => Math.abs(r.similarity - target) <= 0.05);
    if (near.length < 3) {
      near = rows.slice().sort((a, b) => Math.abs(a.similarity - target) - Math.abs(b.similarity - target)).slice(0, 3);
    }
    return near.slice().sort((a, b) => Math.abs(a.similarity - target) - Math.abs(b.similarity - target));
  }
  function setSubDist(role, dist, idx) {
    const d = Math.max(0, Math.min(1, +(+dist).toFixed(2)));
    SUB.dist[role] = d;
    if (d <= 0) {
      SUB.idx[role] = 0;
      SUB.picked[role] = null;
    } else {
      const band = subBand(role, d);
      const k = band.length ? ((idx || 0) % band.length + band.length) % band.length : 0;
      SUB.idx[role] = k;
      SUB.picked[role] = band.length ? band[k].smiles : null;
    }
    syncSubControls();
  }
  function cycleSubRole(role) {
    SUB.legacy = false;
    if (SUB.dist[role] <= 0) {
      setSubDist(role, 0.5, 0);
    } else {
      setSubDist(role, SUB.dist[role], SUB.idx[role] + 1);
    }
    renderStudioSubstrates();
    pending();
  }
  function resetSubUI() {
    SUB.legacy = false;
    SUB_ROLES.forEach(({ key }) => {
      SUB.dist[key] = 0;
      SUB.idx[key] = 0;
      SUB.picked[key] = null;
    });
    syncSubControls();
  }
  function substratesFromUI() {
    const out = {};
    SUB_ROLES.forEach(({ key }) => {
      if (SUB.picked[key]) out[key] = SUB.picked[key];
      else if (SUB.dist[key] > 0) out[key] = SUB.dist[key].toFixed(2);
    });
    return Object.keys(out).length ? out : null;
  }
  function syncSubControls() {
    SUB_ROLES.forEach(({ key, origName }) => {
      const d = SUB.dist[key];
      const inp = $(`sub-${key}`);
      if (inp) inp.value = String(d);
      const val = $(`v-sub-${key}`);
      if (val) val.textContent = d.toFixed(2);
      const nextBtn = $(`next-${key}`);
      const band = subBand(key, d);
      if (nextBtn) nextBtn.disabled = d <= 0 || band.length <= 1;
      const hint = $(`hint-${key}`);
      if (hint) {
        if (d <= 0) {
          hint.textContent = `Original Shields (${origName})`;
        } else if (band.length) {
          const cur = band[SUB.idx[key]] || band[0];
          hint.textContent = `Analogue ${SUB.idx[key] + 1}/${band.length} at sim ${cur.similarity.toFixed(2)} (click ↻ for another)`;
        } else {
          hint.textContent = `Target similarity ${(0.60 - 0.25 * d).toFixed(2)}`;
        }
      }
    });
  }
  function syncSubFromActive() {
    const activeLayer = S.d && (S.d.layers || []).find((l) => l.operator === "substrate_analogues");
    if (!activeLayer) {
      if (!S.substrates && !S.dials.substrate && SUB_ROLES.every(({ key }) => SUB.dist[key] === 0)) {
        resetSubUI();
      }
      return;
    }
    SUB.legacy = !!S.dials.substrate && !S.substrates;
    const rd = activeLayer.role_dials || {};
    const synced = {};
    SUB_ROLES.forEach(({ key }) => {
      const info = activeLayer.substrates && activeLayer.substrates[key];
      if (!info || +info.similarity >= 0.999) {
        SUB.dist[key] = 0;
        SUB.idx[key] = 0;
        SUB.picked[key] = null;
        return;
      }
      const d = rd[key] != null
        ? +(+rd[key]).toFixed(2)
        : (activeLayer.dial ? +(+activeLayer.dial).toFixed(2)
          : Math.max(0.05, Math.min(1, Math.round(((0.60 - +info.similarity) / 0.25) / 0.05) * 0.05)));
      SUB.dist[key] = +d.toFixed(2);
      SUB.picked[key] = info.smiles;
      const band = subBand(key, SUB.dist[key]);
      const pos = band.findIndex((r) => r.smiles === info.smiles);
      SUB.idx[key] = pos >= 0 ? pos : 0;
      synced[key] = info.smiles;
    });
    if (!SUB.legacy && Object.keys(synced).length) S.substrates = synced;
    syncSubControls();
  }
  SUB_ROLES.forEach(({ key }) => {
    const inp = $(`sub-${key}`);
    if (inp) {
      inp.addEventListener("input", () => {
        SUB.legacy = false;
        setSubDist(key, +inp.value, 0);
        renderStudioSubstrates();
        pending();
      });
    }
    const nextBtn = $(`next-${key}`);
    if (nextBtn) nextBtn.addEventListener("click", () => cycleSubRole(key));
  });
  function renderStudio() {
    renderStudioLigands();
    if (SolvP) SolvP.renderStudio();
    if (BaseP) BaseP.renderStudio();
    renderStudioSubstrates();
  }
  function renderStudioSubstrates() {
    const origBox = $("studio-sub-orig"), workBox = $("studio-sub-work");
    if (!origBox || !workBox || !SUB.d) return;
    const activeLayer = S.d && (S.d.layers || []).find((l) => l.operator === "substrate_analogues");
    const makeSubCard = (title, badgeHtml, smi, stats, cls, onClick) => {
      const div = document.createElement("div");
      div.className = `mol-card ${onClick ? "clickable " : ""}${cls}`;
      if (onClick) {
        div.title = "Click to try another analogue at this distance";
        div.onclick = onClick;
      }
      div.innerHTML = `<div class="mol-card-top"><b>${esc(title)}</b>${badgeHtml}</div>` +
        `<div class="mol-card-svg">${SUB.d.svgs[smi] || `<div class="mol-fallback-smi">${esc(smi)}</div>`}</div>` +
        `<div class="mol-card-foot">${stats}<code>${esc(smi)}</code></div>`;
      return div;
    };

    const origCards = [], workCards = [];
    let nSwapped = 0, nActive = 0, nPreview = 0;
    SUB_ROLES.forEach(({ key: roleKey, label: roleLabel }) => {
      const list = SUB.d.roles[roleKey] || [];
      const orig = list.find((r) => r.similarity >= 0.999) || list[0];
      const findMeta = (smi) => list.find((r) => r.smiles === smi);
      const act = activeLayer && activeLayer.substrates && activeLayer.substrates[roleKey];
      const activeSmi = act && +act.similarity < 0.999 ? act.smiles : orig.smiles;
      const desiredSmi = SUB.picked[roleKey] || orig.smiles;
      const roleSwapped = desiredSmi !== orig.smiles;
      const roleMatchesServer = desiredSmi === activeSmi;
      let newSmi = desiredSmi, newBadge = `<span class="tag shields-tag">Shields</span>`, workCls = "is-shields";
      if (roleSwapped) {
        nSwapped += 1;
        const meta = findMeta(desiredSmi) || orig;
        if (roleMatchesServer) {
          nActive += 1;
          newBadge = `<span class="tag new-tag">analogue · sim ${meta.similarity.toFixed(2)}</span>`;
        } else {
          nPreview += 1;
          newBadge = `<span class="tag out">preview · sim ${meta.similarity.toFixed(2)}</span>`;
        }
        workCls = "is-new";
      } else if (!roleMatchesServer) {
        nPreview += 1;
        newBadge = `<span class="tag out">preview · Shields</span>`;
      }
      const om = findMeta(orig.smiles) || orig, nm = findMeta(newSmi) || orig;
      const oStats = `Hammett σ ${om.electronic >= 0 ? "+" : ""}${om.electronic.toFixed(2)} · %Vbur ${om.steric.toFixed(1)}%`;
      const nStats = `Hammett σ ${nm.electronic >= 0 ? "+" : ""}${nm.electronic.toFixed(2)} · %Vbur ${nm.steric.toFixed(1)}%`;
      const origBadge = roleSwapped ? `<span class="tag out">swapped</span>` : `<span class="tag shields-tag">kept</span>`;
      origCards.push(makeSubCard(roleLabel, origBadge, orig.smiles, oStats, roleSwapped ? "is-shields dim" : "is-shields", null));
      workCards.push(makeSubCard(roleLabel, newBadge, newSmi, nStats, workCls, roleSwapped ? () => { setMolSec("substrates", false); cycleSubRole(roleKey); } : null));
    });
    const stEl = $("studio-sub-status");
    if (stEl) {
      if (nPreview > 0) {
        stEl.textContent = "preview · click Keep analogues";
        stEl.classList.remove("active");
      } else if (nActive === 2) {
        stEl.textContent = "2 analogues active";
        stEl.classList.add("active");
      } else if (nActive === 1) {
        stEl.textContent = "1 kept · 1 analogue active";
        stEl.classList.add("active");
      } else {
        stEl.textContent = "2 original Shields";
        stEl.classList.remove("active");
      }
    }
    if ($("studio-sub-orig-count")) $("studio-sub-orig-count").textContent = `2 (${2 - nSwapped} kept)`;
    if ($("studio-sub-work-count")) $("studio-sub-work-count").textContent = "2";
    origBox.replaceChildren(...origCards);
    workBox.replaceChildren(...workCards);
  }
  function renderStudioLigands() {
    const origBox = $("studio-lig-orig"), workBox = $("studio-lig-work");
    if (!origBox || !workBox || !L.cat) return;
    const origList = originals(), origSet = new Set(origList), workSet = new Set(L.work);
    const nKept = origList.filter((e) => workSet.has(e)).length;
    const nNew = L.work.filter((e) => !origSet.has(e)).length;
    if ($("studio-orig-count")) $("studio-orig-count").textContent = `${origList.length} (${nKept} kept)`;
    if ($("studio-work-count")) $("studio-work-count").textContent = `${L.work.length}`;
    const st = $("studio-lig-status");
    if (st) {
      st.textContent = nNew ? `${nKept} kept · ${nNew} new safe` : "12 original Shields";
      st.classList.toggle("active", nNew > 0 || nKept < origList.length);
    }
    const notice = $("studio-lig-notice");
    if (notice) notice.hidden = !!L.svgs;
    const makeLigCard = (entry, badgeHtml, cls) => {
      const i = L.idx.get(entry);
      const div = document.createElement("div");
      div.className = `mol-card clickable ${cls}`;
      const svg = (L.svgs && L.svgs[entry])
        ? L.svgs[entry]
        : `<div class="mol-fallback-smi">${esc(L.cat.smiles[i])}</div>`;
      div.innerHTML = `<div class="mol-card-top"><b>${esc(nameOf(entry))}</b>${badgeHtml}</div>` +
        `<div class="mol-card-svg">${svg}</div>`;
      div.onclick = () => { setMolSec("ligands", false); pickLigand(i); };
      return div;
    };
    origBox.replaceChildren(...origList.map((e) => {
      const kept = workSet.has(e);
      return makeLigCard(e, kept ? `<span class="tag shields-tag">kept</span>` : `<span class="tag out">swapped</span>`, kept ? "is-shields" : "is-shields dim");
    }));
    workBox.replaceChildren(...L.work.map((e) => {
      const isOrig = origSet.has(e);
      const b = isOrig ? `<span class="tag shields-tag">Shields</span>`
        : `<span class="tag new-tag">new safe</span>`;
      return makeLigCard(e, b, isOrig ? "is-shields" : "is-new");
    }));
  }
  async function initSubstrates() {
    if (!root.dataset.subStructUrl || !$("studio-substrates")) return;
    try {
      const r = await fetch(root.dataset.subStructUrl);
      if (!r.ok) return;
      SUB.d = await r.json();
      syncSubFromActive();
      renderStudioSubstrates();
    } catch (_) { /* ignore */ }
  }
  initSubstrates();
  $("lig-add").addEventListener("click", () => {
    if (L.sel < 0) return;
    const e = L.cat.entry[L.sel];
    if (!L.work.includes(e) && L.work.length < 16) { L.work = [...L.work, e]; changed(); }
  });
  $("lig-random").addEventListener("click", () => {
    const orig = new Set(originals());
    const pool = L.cat.entry.filter((e, i) => L.cat.inside[i] && !orig.has(e));
    for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
    L.work = pool.slice(0, 12);
    changed();
  });
  $("lig-restore").addEventListener("click", () => { L.work = originals(); changed(); });
  initLigands();

  // ---- Solvents (Lapkin) & Bases (alkali alkanoates) pickers + 2D Studio (D-093, D-094) --------
  function makeComponentPicker(cfg) {
    const P = {
      cat: null, work: null, sel: -1, byName: new Map(), hull: [], anchor: [], view: null,
      origNames() { return P.cat ? P.cat.original.map((o) => o.name) : []; },
      fromUI() { return P.cat && P.work && !sameList(P.work, P.origNames()) ? P.work.slice() : null; },
      visible(i) { return Boolean(P.cat.items[i].in_pool); },
      reset(silent) {
        if (!P.cat) return;
        P.work = P.origNames();
        P.draw(); P.list(); P.listPool();
        if (P.sel >= 0) P.pick(P.sel);
        P.renderStudio();
        if (!silent) pending();
      },
      updateNote() {
        const el = $(`${cfg.prefix}-note`);
        if (!el || !P.cat) return;
        const nOrig = P.cat.original.length, nPoolNew = P.cat.n_new_pool;
        el.innerHTML = `Showing the <b>${nOrig}</b> Shields ${cfg.plural} and <b>${nPoolNew}</b> pool ${cfg.plural}. Click a dot or a pool level below to inspect it and add it to this world.`;
      },
      calcView() {
        const c = $(`${cfg.prefix}-map`), pad = 34;
        const vis = [];
        for (let i = 0; i < P.cat.items.length; i++) if (P.visible(i)) vis.push(P.cat.items[i]);
        const xs = vis.map((it) => it.z[0]), ys = vis.map((it) => it.z[1]);
        const dx = (Math.max(...xs) - Math.min(...xs)) * 0.14 || 0.6;
        const dy = (Math.max(...ys) - Math.min(...ys)) * 0.14 || 0.6;
        const x0 = Math.min(...xs) - dx, x1 = Math.max(...xs) + dx;
        const y0 = Math.min(...ys) - dy, y1 = Math.max(...ys) + dy;
        const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
        return {
          px: (x) => pad + ((clamp(x, x0, x1) - x0) / (x1 - x0 || 1)) * (c.width - 1.5 * pad),
          py: (y) => c.height - pad - ((clamp(y, y0, y1) - y0) / (y1 - y0 || 1)) * (c.height - 1.5 * pad),
        };
      },
      draw() {
        const c = $(`${cfg.prefix}-map`);
        if (!c || !P.cat) return;
        const g = c.getContext("2d"), v = (P.view = P.calcView());
        g.clearRect(0, 0, c.width, c.height);
        g.fillStyle = "#121c21"; g.fillRect(0, 0, c.width, c.height);
        const inWorld = new Set(P.work), orig = new Set(P.origNames());
        const dotR = P.cat.items.length > 30 ? 4.4 : 6.0;
        if (P.hull.length >= 3) {
          g.setLineDash([6, 5]); g.strokeStyle = "rgba(124,188,198,0.85)"; g.lineWidth = 2;
          g.fillStyle = "rgba(124,188,198,0.06)";
          g.beginPath(); P.hull.forEach((h, k) => (k ? g.lineTo(v.px(h[0]), v.py(h[1])) : g.moveTo(v.px(h[0]), v.py(h[1]))));
          g.closePath(); g.fill(); g.stroke();
          g.setLineDash([]);
        }
        P.cat.items.forEach((it, i) => {
          if (!P.visible(i)) return;
          g.fillStyle = "rgba(158,178,185,0.85)";
          g.beginPath(); g.arc(v.px(it.z[0]), v.py(it.z[1]), dotR, 0, 7); g.fill();
        });
        orig.forEach((name) => {
          const i = P.byName.get(name); if (i == null) return;
          const it = P.cat.items[i];
          const px = v.px(it.z[0]), py = v.py(it.z[1]);
          g.strokeStyle = "#7cbcc6"; g.lineWidth = 2.6;
          g.beginPath(); g.arc(px, py, dotR + 3.5, 0, 7); g.stroke();
        });
        inWorld.forEach((name) => {
          const i = P.byName.get(name); if (i == null) return;
          const it = P.cat.items[i];
          g.fillStyle = "#84bda4";
          g.beginPath(); g.arc(v.px(it.z[0]), v.py(it.z[1]), dotR + 1.2, 0, 7); g.fill();
        });
        // Label the 4 Shields corners directly on the hull so proximity is obvious at a glance
        g.font = "700 16px system-ui, sans-serif";
        g.fillStyle = "#a7d5dc";
        orig.forEach((name) => {
          const i = P.byName.get(name); if (i == null) return;
          const it = P.cat.items[i];
          const px = v.px(it.z[0]), py = v.py(it.z[1]);
          const onRight = px > c.width * 0.68;
          g.textAlign = onRight ? "right" : "left";
          const tx = onRight ? px - 12 : px + 12;
          const ty = py < 36 ? py + 20 : py - 10;
          g.fillText(name, tx, ty);
        });
        g.textAlign = "left";
        if (P.sel >= 0 && P.visible(P.sel)) {
          const it = P.cat.items[P.sel];
          g.strokeStyle = "#fff"; g.lineWidth = 2.6;
          g.beginPath(); g.arc(v.px(it.z[0]), v.py(it.z[1]), dotR + 6.5, 0, 7); g.stroke();
        }
        g.fillStyle = "#9eb2b9"; g.font = "18px system-ui, sans-serif";
        const [lx, ly] = P.cat.labels || P.cat.descriptors;
        g.fillText(`${lx} →`, c.width - 210, c.height - 8);
        g.save(); g.translate(18, 225); g.rotate(-Math.PI / 2); g.fillText(`${ly} →`, 0, 0); g.restore();
        const cnt = $(`${cfg.prefix}-count`);
        if (cnt) {
          cnt.textContent = `${P.work.length} selected`;
          cnt.classList.toggle("active", !sameList(P.work, P.origNames()));
        }
      },
      pick(i) {
        P.sel = i;
        const it = P.cat.items[i];
        const el = $(`${cfg.prefix}-pick`);
        if (el) {
          el.innerHTML = "";
          const head = document.createElement("div");
          const tagTxt = it.is_original
            ? "Shields"
            : `pool · distance ${(+it.distance).toFixed(2)}`;
          head.innerHTML = `<b></b> · <span class="tag in">${tagTxt}</span> · ${cfg.detail(it)}`;
          head.querySelector("b").textContent = it.name;
          const smi = document.createElement("code");
          smi.textContent = it.smiles || "";
          el.append(head, smi);
        }
        const svgBox = $(`${cfg.prefix}-svg`);
        if (svgBox) {
          svgBox.innerHTML = it.svg || `<span class="small">${esc(it.smiles || it.name)}</span>`;
        }
        const addBtn = $(`${cfg.prefix}-add`);
        if (addBtn) addBtn.disabled = !it.in_pool || P.work.includes(it.name) || P.work.length >= 12;
        P.draw();
      },
      list() {
        const ul = $(`${cfg.prefix}-list`);
        if (!ul || !P.cat) return;
        ul.innerHTML = "";
        P.work.forEach((name) => {
          const i = P.byName.get(name), it = P.cat.items[i];
          const li = document.createElement("li");
          const btn = document.createElement("button");
          btn.type = "button"; btn.className = "lig-name"; btn.textContent = name;
          btn.onclick = () => P.pick(i);
          const tag = document.createElement("span");
          tag.className = "tag in";
          tag.textContent = cfg.listTag(it);
          const rm = document.createElement("button");
          rm.type = "button"; rm.className = "lig-rm"; rm.textContent = "×"; rm.title = "Remove from this world";
          rm.disabled = P.work.length <= 2;
          rm.onclick = () => { P.work = P.work.filter((x) => x !== name); P.onChange(); };
          li.append(btn, tag, rm);
          ul.appendChild(li);
        });
      },
      listPool() {
        const ul = $(`${cfg.prefix}-pool`);
        if (!ul || !P.cat) return;
        ul.innerHTML = "";
        const poolItems = P.cat.items
          .map((it, idx) => ({ it, idx }))
          .filter(({ it }) => it.in_pool && !it.is_original)
          .sort((a, b) => a.it.distance - b.it.distance || a.it.name.localeCompare(b.it.name));
        poolItems.forEach(({ it, idx }) => {
          const li = document.createElement("li");
          const btn = document.createElement("button");
          btn.type = "button"; btn.className = "lig-name"; btn.textContent = it.name;
          btn.onclick = () => P.pick(idx);
          const tag = document.createElement("span");
          tag.className = "tag in";
          tag.textContent = cfg.poolTag(it);
          const add = document.createElement("button");
          const present = P.work.includes(it.name);
          add.type = "button"; add.className = "lig-rm";
          add.textContent = present ? "✓" : "+";
          add.title = present ? "Already in this world" : "Add to this world";
          add.disabled = present || P.work.length >= 12;
          add.onclick = () => { P.work = [...P.work, it.name]; P.onChange(); };
          li.append(btn, tag, add);
          ul.appendChild(li);
        });
      },
      renderStudio() {
        const origBox = $(`studio-${cfg.prefix}-orig`), workBox = $(`studio-${cfg.prefix}-work`);
        if (!origBox || !workBox || !P.cat) return;
        const origList = P.origNames(), origSet = new Set(origList), workSet = new Set(P.work);
        const nKept = origList.filter((n) => workSet.has(n)).length;
        const nNew = P.work.filter((n) => !origSet.has(n)).length;
        if ($(`studio-${cfg.prefix}-orig-count`)) $(`studio-${cfg.prefix}-orig-count`).textContent = `${origList.length} (${nKept} kept)`;
        if ($(`studio-${cfg.prefix}-work-count`)) $(`studio-${cfg.prefix}-work-count`).textContent = `${P.work.length}`;
        const st = $(`studio-${cfg.prefix}-status`);
        if (st) {
          st.textContent = nNew ? `${nKept} kept · ${nNew} new` : `${origList.length} original Shields`;
          st.classList.toggle("active", nNew > 0 || nKept < origList.length);
        }
        const makeCard = (name, badgeHtml, cls) => {
          const i = P.byName.get(name), it = P.cat.items[i];
          const div = document.createElement("div");
          div.className = `mol-card clickable ${cls}`;
          const svg = it.svg || `<div class="mol-fallback-smi">${esc(it.smiles || name)}</div>`;
          div.innerHTML = `<div class="mol-card-top"><b>${esc(name)}</b>${badgeHtml}</div>` +
            `<div class="mol-card-svg">${svg}</div>` +
            `<div class="mol-card-foot">${cfg.foot(it)}</div>`;
          div.onclick = () => { setMolSec(cfg.sec, false); P.pick(i); };
          return div;
        };
        origBox.replaceChildren(...origList.map((n) => {
          const kept = workSet.has(n);
          return makeCard(n, kept ? `<span class="tag shields-tag">kept</span>` : `<span class="tag out">swapped</span>`, kept ? "is-shields" : "is-shields dim");
        }));
        workBox.replaceChildren(...P.work.map((n) => {
          const isOrig = origSet.has(n);
          const b = isOrig ? `<span class="tag shields-tag">Shields</span>`
            : `<span class="tag new-tag">new pool</span>`;
          return makeCard(n, b, isOrig ? "is-shields" : "is-new");
        }));
      },
      onChange() {
        P.draw(); P.list(); P.listPool();
        if (P.sel >= 0) P.pick(P.sel);
        P.renderStudio();
        pending();
      },
      showMissing(msg) {
        if ($(`${cfg.prefix}-note`)) $(`${cfg.prefix}-note`).textContent = msg;
        if ($(`${cfg.prefix}-ui`)) $(`${cfg.prefix}-ui`).hidden = true;
        if ($(`studio-${cfg.prefix}-notice`)) $(`studio-${cfg.prefix}-notice`).hidden = false;
        if ($(`studio-${cfg.prefix}-cols`)) $(`studio-${cfg.prefix}-cols`).hidden = true;
      },
      async init() {
        const url = cfg.api;
        if (!url) return;
        if (cfg.available === false) {
          P.showMissing(cfg.missing);
          return;
        }
        try {
          const r = await fetch(url);
          const body = await r.json();
          if (!r.ok) throw new Error(body.error || r.statusText);
          P.cat = body;
          body.items.forEach((it, i) => P.byName.set(it.name, i));
          const origPts = P.origNames().map((n) => P.cat.items[P.byName.get(n)].z);
          P.anchor = origPts;
          P.hull = hullOf(origPts);
          const initial = cfg.initial();
          P.work = initial
            ? initial.filter((n) => P.byName.has(n) && P.cat.items[P.byName.get(n)].in_pool)
            : P.origNames();
          if (P.work.length < 2) P.work = P.origNames();
          P.updateNote();
          if ($(`${cfg.prefix}-ui`)) $(`${cfg.prefix}-ui`).hidden = false;
          if ($(`studio-${cfg.prefix}-notice`)) $(`studio-${cfg.prefix}-notice`).hidden = true;
          if ($(`studio-${cfg.prefix}-cols`)) $(`studio-${cfg.prefix}-cols`).hidden = false;
          P.draw(); P.list(); P.listPool(); P.renderStudio();
          if (P.work.length) P.pick(P.byName.get(P.work[0]));
          pending();
        } catch (_) {
          P.showMissing(cfg.missing);
        }
      },
    };
    const cvMap = $(`${cfg.prefix}-map`);
    if (cvMap) {
      cvMap.addEventListener("click", (ev) => {
        if (!P.cat || !P.view) return;
        const x = (ev.offsetX * cvMap.width) / cvMap.clientWidth;
        const y = (ev.offsetY * cvMap.height) / cvMap.clientHeight;
        let best = -1, bd = 20 * 20;
        P.cat.items.forEach((it, i) => {
          if (!P.visible(i)) return;
          const dx = P.view.px(it.z[0]) - x, dy = P.view.py(it.z[1]) - y, d2 = dx * dx + dy * dy;
          if (d2 < bd) { bd = d2; best = i; }
        });
        if (best >= 0) P.pick(best);
      });
    }
    const addBtn = $(`${cfg.prefix}-add`);
    if (addBtn) {
      addBtn.addEventListener("click", () => {
        if (P.sel < 0 || !P.cat) return;
        const it = P.cat.items[P.sel];
        if (it.in_pool && !P.work.includes(it.name) && P.work.length < 12) { P.work = [...P.work, it.name]; P.onChange(); }
      });
    }
    const rndBtn = $(`${cfg.prefix}-random`);
    if (rndBtn) {
      rndBtn.addEventListener("click", () => {
        if (!P.cat) return;
        const pool = P.cat.items.filter((it) => it.in_pool && !it.is_original).map((it) => it.name);
        for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
        P.work = pool.slice(0, 4);
        P.onChange();
      });
    }
    const rstBtn = $(`${cfg.prefix}-restore`);
    if (rstBtn) rstBtn.addEventListener("click", () => P.reset(false));
    return P;
  }

  SolvP = makeComponentPicker({
    prefix: "solv", sec: "solvents", plural: "solvents", api: root.dataset.solventsApi,
    available: root.dataset.solventsAvailable !== "0",
    missing: "Not available: solvent swaps need the Lapkin table on this server.",
    initial: () => S.solvents,
    listTag: (it) => (it.is_original ? "Shields" : `dist ${(+it.distance).toFixed(2)}`),
    poolTag: (it) => `dist ${(+it.distance).toFixed(2)}`,
    detail: (it) => `ε ${it.raw.dielectric} · HBA ${it.raw.hba} · b.p. ${it.raw.boiling_point} °C · ${esc(it.formula)}`,
    foot: (it) => `${it.is_original ? "Shields" : `dist ${(+it.distance).toFixed(2)}`} · ε ${it.raw.dielectric} · HBA ${it.raw.hba}`,
  });
  BaseP = makeComponentPicker({
    prefix: "base", sec: "bases", plural: "bases", api: root.dataset.basesApi,
    available: true,
    missing: "Base catalogue could not load.",
    initial: () => S.bases,
    listTag: (it) => (it.is_original
      ? `Shields · pKa ${(+it.raw.pka_water).toFixed(2)}`
      : `dist ${(+it.distance).toFixed(2)} · pKa ${(+it.raw.pka_water).toFixed(2)}`),
    poolTag: (it) => `dist ${(+it.distance).toFixed(2)} · pKa ${(+it.raw.pka_water).toFixed(2)}`,
    detail: (it) => `vol ${it.raw.anion_volume} Å³ · r(${esc(it.cation)}) ${it.raw.cation_radius} Å · pKa ${(+it.raw.pka_water).toFixed(2)}`,
    foot: (it) => `${it.is_original ? "Shields" : `dist ${(+it.distance).toFixed(2)}`} · vol ${it.raw.anion_volume} · pKa ${(+it.raw.pka_water).toFixed(2)}`,
  });
  function solventsFromUI() { return SolvP ? SolvP.fromUI() : null; }
  function basesFromUI() { return BaseP ? BaseP.fromUI() : null; }
  SolvP.init();
  BaseP.init();
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    S.view = b.dataset.view;
    syncURL();
    rebuild();
    rebuildRef();
  }));
  function showLoading(on) { $("loading").hidden = !on; if (on) $("loading").innerHTML = "<span>Building the world…</span>"; }

  // ---- controls -----------------------------------------------------------------------------------
  function initControls() {
    const fs = F();
    const comp = fs.map((f, i) => [f, i]).filter(([f]) => f.kind === "component");
    const cont = fs.map((f, i) => [f, i]).filter(([f]) => f.kind === "continuous");
    // default view: the factor with most levels across, temperature (or another continuous) in depth
    const across = comp.length ? comp.reduce((a, b) => (b[0].levels.length > a[0].levels.length ? b : a))[1] : 0;
    const depth = cont.length ? cont[cont.length - 1][1] : fs.findIndex((_, i) => i !== across);
    S.ax = [across, depth];
    fs.forEach((f, i) => { S.orderBy[i] = f.kind === "component" && f.descriptors.length ? 0 : -1; });
    for (const id of ["ax-x", "ax-y"]) {
      const sel = $(id);
      sel.innerHTML = "";
      fs.forEach((f, i) => sel.add(new Option(label(f), i)));
    }
    $("ax-x").value = S.ax[0];
    $("ax-y").value = S.ax[1];
    $("ax-x").onchange = () => setAxis(0, +$("ax-x").value);
    $("ax-y").onchange = () => setAxis(1, +$("ax-y").value);
    refreshFixedFromBest(true);
  }
  const UNITS = { degC: "°C", degc: "°C", C: "°C" };
  const unit = (u) => (u ? UNITS[u] || u : "");
  const label = (f) => f.name.charAt(0).toUpperCase() + f.name.slice(1) + (f.unit ? ` (${unit(f.unit)})` : "");
  // colour spans 0–100% whenever two 3D plots are side-by-side so colours match 1-to-1; adaptive otherwise
  const cmax = () => (leftMode() !== "chem" ? 100 : Math.max(10, Math.ceil(S.d.grid_max / 5) * 5));
  function setAxis(k, i) {
    if (S.ax[1 - k] === i) S.ax[1 - k] = S.ax[k]; // swap rather than duplicate
    S.ax[k] = i;
    $("ax-x").value = S.ax[0];
    $("ax-y").value = S.ax[1];
    drawFixed();
    rebuild();
    rebuildRef();
  }
  function refreshFixedFromBest(reset) {
    // hold every factor at the real optimum's level on first load (so the best design is in view)
    const best = S.d.pool.best;
    F().forEach((f, i) => {
      if (!reset && S.fixed[i] !== undefined) return;
      const idx = f.kind === "component" ? f.levels.indexOf(String(best[f.name]))
        : f.levels.reduce((bi, v, j) => (Math.abs(v - best[f.name]) < Math.abs(f.levels[bi] - best[f.name]) ? j : bi), 0);
      S.fixed[i] = Math.max(0, idx);
    });
    drawFixed();
  }
  function drawFixed() {
    const box = $("fixed");
    box.innerHTML = "";
    F().forEach((f, i) => {
      if (S.ax.includes(i)) return;
      if (f.kind === "component") {
        const lab = document.createElement("label");
        lab.className = "field";
        lab.textContent = label(f);
        const sel = document.createElement("select");
        f.levels.forEach((v, j) => sel.add(new Option(v, j)));
        sel.value = S.fixed[i];
        sel.onchange = () => { S.fixed[i] = +sel.value; rebuild(); rebuildRef(); };
        lab.appendChild(sel);
        box.appendChild(lab);
      } else {
        const div = document.createElement("div");
        div.className = "ctl";
        div.innerHTML = `<div class="ctl-head"><span>${label(f)}</span><span class="ctl-val"></span></div>`;
        const inp = document.createElement("input");
        Object.assign(inp, { type: "range", min: 0, max: f.levels.length - 1, step: 1, value: S.fixed[i] });
        inp.setAttribute("aria-label", label(f));
        const val = div.querySelector(".ctl-val");
        const show = () => { val.textContent = fmt(i, +inp.value) + (isPool(i, +inp.value) ? " · lab level" : ""); };
        inp.oninput = () => { S.fixed[i] = +inp.value; show(); rebuild(); rebuildRef(); };
        show();
        div.appendChild(inp);
        box.appendChild(div);
      }
    });
    const ob = $("order-box");
    ob.innerHTML = "";
    S.ax.forEach((i) => {
      const f = F()[i];
      if (f.kind !== "component" || !f.descriptors.length) return;
      const lab = document.createElement("label");
      lab.className = "field";
      lab.textContent = `Order ${f.name}s`;
      const sel = document.createElement("select");
      sel.add(new Option("as listed", -1));
      f.descriptors.forEach((d, j) => sel.add(new Option(`by ${d}`, j)));
      sel.value = S.orderBy[i];
      sel.onchange = () => { S.orderBy[i] = +sel.value; rebuild(); rebuildRef(); };
      lab.appendChild(sel);
      ob.appendChild(lab);
    });
  }
  const MAX_SEED = +root.dataset.maxSeed || 999999;
  function openSeed(seed) {
    seed = Math.round(+seed);
    if (!(seed >= 1 && seed <= MAX_SEED)) { $("seed").setCustomValidity(`A seed from 1 to ${MAX_SEED}`); $("seed").reportValidity(); return; }
    $("seed").setCustomValidity("");
    $("seed").value = seed;
    if (seed === S.seed && S.d) return;
    S.seed = seed;
    S.coreData = null;
    S.base = null; // each world has its own parameters: sliders restart from the new world's values
    S.edits = {};
    S.dials = {};
    S.substrates = null;
    S.touched.clear();
    setDialsUI({});
    resetSubUI();
    load();
  }
  $("seed-form").addEventListener("submit", (e) => { e.preventDefault(); openSeed($("seed").value); });
  $("seed-random").addEventListener("click", () => openSeed(1 + Math.floor(Math.random() * MAX_SEED)));

  // ---- the core world's credentials (viz/core.py): this seed at dial 0 against the real grid ------
  const coreCache = new Map();
  const pct = (x) => (x == null ? "—" : x > 0 && x < 0.1 ? `${(100 * x).toFixed(1)}%` : `${Math.round(100 * x)}%`);
  const num = (x, d = 2) => (x == null || Number.isNaN(+x) ? "—" : (+x).toFixed(d));
  async function loadCore() {
    const seed = S.seed, lq = query({}, {}, S.ligands, S.bases, S.solvents), ckey = `${seed}${lq}`;
    let body = coreCache.get(ckey);
    if (!body) {
      $("core-verdict").lastElementChild.textContent = "Measuring this core world…";
      try {
        const r = await fetch(`${API}/${seed}/core${lq}`);
        body = await r.json();
        if (!r.ok) throw new Error(body.error || r.statusText);
        coreCache.set(ckey, body);
      } catch (e) {
        $("core-verdict").lastElementChild.textContent = `Could not measure this world: ${String(e.message || e)}`;
        return;
      }
    }
    if (seed !== S.seed || lq !== query({}, {}, S.ligands, S.bases, S.solvents)) return; // the visitor moved on
    const w = body.world, real = body.real || {}, fw = w.fingerprint, fr = real.fingerprint || {};
    const rnd = (x) => (x == null ? "more than 300" : String(x));
    const rows = [
      ["Plausible reaction screen", w.dead ? "no: dead" : w.saturated ? "no: saturated" : "yes", "yes",
        "Checks that the world is neither dead (95%+ of recipes below 10% yield) nor maxed out (half or more above 99%)."],
      ["Highest true yield", `${num(w.best_yield, 0)}%`, real.best_yield != null ? `${num(real.best_yield, 0)}%` : "—", "The best yield achievable anywhere among the allowed recipes."],
      ["Dead recipes (< 10% yield)", pct(w.inactive_share), pct(real.inactive_share), "How much of the experiment grid produces almost no product."],
      ["Winning target (≥ 90% of best)", `${pct(w.near_best_share)} (${w.near_best_count})`,
        real.near_best_share != null ? `${pct(real.near_best_share)} (${real.near_best_count})` : "—",
        "How many recipes sit near the peak. A much wider target makes a world unrealistically easy to optimise."],
      ["Random tries to hit near-best", rnd(w.random_median), real.random_median != null ? rnd(real.random_median) : "—",
        "Number of blind random experiments needed for a 50/50 chance of landing near the peak."],
      ["Trap peaks (local optima)", num(fw.local_optima, 0), num(fr.local_optima, 0), "Recipes better than every single-step neighbour — false hills where simple hill-climbers get stuck."],
      ["Easy uphill zone", num(fw.global_basin_share), num(fr.global_basin_share), "Share of starting recipes from which simply stepping uphill reaches the true optimum."],
      ["Combination effects", num(fw.interaction_share), num(fr.interaction_share), "How much yield depends on matching pairs (this ligand with that base) rather than each ingredient alone."],
      ["Smoothness distance", num(fw.correlation_length), num(fr.correlation_length), "How many recipe steps apart two reactions can be and still have similar yields."],
      ["Sharp activity cliffs", num(fw.cliff_share), num(fr.cliff_share), "Share of neighbouring recipes whose yields suddenly jump or drop by 30+ percentage points."],
      ["Driven by chemistry", pct(w.mechanistic_share), "—", "Share of yield variation explained by measured molecular properties and kinetics rather than random quirks."],
    ];
    $("core-rows").replaceChildren(...rows.map((r) => {
      const tr = document.createElement("tr");
      r.forEach((c, i) => { const td = document.createElement(i ? "td" : "th"); td.textContent = c; if (i === 3) td.className = "wrap-ok"; tr.appendChild(td); });
      return tr;
    }));
    let verdict = "Comparable with the real reaction in the size of its winning target.", ok = true;
    if (w.dead || w.saturated) { verdict = "Not a plausible screen: too dead or too saturated compared with real lab screens."; ok = false; }
    else if (real.near_best_share && w.near_best_share > 3 * real.near_best_share) { verdict = `Easier than the real reaction: ${(w.near_best_share / real.near_best_share).toFixed(0)} times as many recipes near the best.`; ok = false; }
    else if (real.near_best_share && w.near_best_share < real.near_best_share / 3) verdict = "Harder than the real reaction: a narrower winning target than the real dataset.";
    $("core-verdict").className = `verdict ${ok ? "ok" : ""}`;
    $("core-verdict").lastElementChild.textContent = verdict;
    const m9 = real.m9 || {};
    const swapBits = [];
    if (body.ligands) swapBits.push(`${body.ligands.length} custom ligands (${body.ligands.filter((x) => !x.inside).length} outside)`);
    if (body.solvents) swapBits.push(`${body.solvents.length} custom solvents (D-094 close-neighbour pool)`);
    if (body.bases) swapBits.push(`${body.bases.length} custom bases (D-094 single-swap pool)`);
    $("core-note").textContent = (swapBits.length ? `This world uses ${swapBits.join(", ")}; the real lab dataset uses the original Shields sets. ` : "") + `On the real dataset, Bayesian optimisation typically needs about ${m9.gp_ei_median ?? "—"} experiments and blind random search ${m9.random_median ?? "—"} to reach the top region. Shape statistics above are measured from one simulated noisy round, matching how the real dataset was measured once.` + (body.synthetic_descriptors ? " Note: this server is currently using synthetic property values rather than the real phosphine library." : "");
  }

  DIALS.forEach((k) => $(k).addEventListener("input", () => {
    $(`v-${k}`).textContent = (+$(k).value).toFixed(2);
    if (k === "substrate") renderStudioSubstrates();
    pending();
  }));
  $("show-pool").addEventListener("change", (e) => { S.showPool = e.target.checked; rebuild(); });

  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  function layerText(l) {
    if (l.operator === "substrate_analogues") {
      const subs = Object.entries(l.substrates).map(([role, x]) => {
        const tag = +x.similarity >= 0.999 ? "original Shields" : `Tanimoto ${(+x.similarity).toFixed(2)}`;
        return `${esc(role.replace("_", " "))} <code>${esc(x.smiles)}</code> (${tag})`;
      }).join("; ");
      const d = l.delta_ln_k || {};
      const basis = l.basis
        ? esc(l.basis)
        : "invented: the Shields data hold one substrate pair, so no substrate effect comes from experimental data";
      return `<div class="small" style="color:var(--orange)">Substrates (${basis}): ${subs}. Rate shifts: ln k turnover ${(+(d.cat || 0)).toFixed(2)}, side reaction ${(+(d.side || 0)).toFixed(2)}${l.coupling && l.coupling.descriptor ? `, coupled to ${esc(l.coupling.descriptor)} (${(+l.coupling.per_unit).toFixed(2)} per unit of steric change)` : ""}. The agent sees the substrates on its card, not their effects.</div>`;
    }
    if (l.operator === "parallel_pathway") {
      return `<div class="small" style="color:var(--teal)">Hidden: a second pathway (${Math.round(100 * l.share_at_centre)}% of turnover at the centre) driven by ${Object.entries(l.beta).map(([d, b]) => `${esc(d)} ${b > 0 ? "+" : "−"}`).join(", ")}; the agent is not told.</div>`;
    }
    return `<div class="small">Layer: ${esc(l.operator || "unknown")}</div>`;
  }
  function summary() {
    const p = S.d.pool, b = p.best;
    const design = F().map((f) => (f.kind === "component" ? b[f.name] : `${b[f.name]}${f.unit ? " " + unit(f.unit) : ""}`)).join(" · ");
    $("summary").innerHTML =
      `<div>Best allowed recipe: <b>${p.best.yield.toFixed(1)}%</b></div>` +
      `<div class="small">${design}</div>` +
      `<div>Below ${p.y_cut.toFixed(0)}% yield: <b>${(100 * p.inactive_share).toFixed(0)}%</b> · median <b>${p.median.toFixed(1)}%</b></div>` +
      `<div class="small">Driven by chemistry: <b>${(100 * S.d.mechanistic_share).toFixed(0)}%</b>${S.d.names_hidden ? " · chemical names hidden" : ""}</div>` +
      (Object.keys(S.dials).length ? `<div class="small">Active dials: ${Object.entries(S.dials).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(", ")}</div>` : "") +
      (S.d.layers || []).map(layerText).join("") +
      (Object.keys(S.edits).length ? `<div class="small" style="color:var(--orange)">Custom kinetics: ${Object.keys(S.edits).filter((k) => !k.startsWith("gate_")).map((k) => (PARAMS.find((p) => p.key === k) || { label: "steric cutoff" }).label.toLowerCase()).join(", ")}</div>` : "");
    $("synthetic-note").hidden = !S.d.synthetic_descriptors;
    const labs = document.querySelectorAll(".colorbar-labels span");
    labs[1].textContent = `${cmax() / 2}%`;
    labs[2].textContent = `${cmax()}%`;
  }

  // ---- three.js scenes (main world + synchronised unmodified Shields reference) ------------------
  function makeStageScene(container) {
    const r = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.prepend(r.domElement);
    const sc = new THREE.Scene();
    sc.fog = new THREE.FogExp2(0x0f171b, 0.022);
    const cam = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
    sc.add(new THREE.AmbientLight(0xffffff, 2.1));
    const s1 = new THREE.DirectionalLight(0xffffff, 2.8); s1.position.set(6, 12, 8); sc.add(s1);
    const s2 = new THREE.DirectionalLight(0x9ec9d4, 1.1); s2.position.set(-8, 6, -6); sc.add(s2);
    const fl = new THREE.GridHelper(SIZE, 12, 0x3b535e, 0x1c2b33); fl.position.y = -0.01; sc.add(fl);
    const fr = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SIZE, H, SIZE)),
      new THREE.LineBasicMaterial({ color: 0x324752, transparent: true, opacity: 0.6 }));
    fr.position.y = H / 2; sc.add(fr);
    const grp = new THREE.Group(); sc.add(grp);
    const mk = new THREE.Mesh(new THREE.SphereGeometry(0.09, 16, 16), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    mk.visible = false; sc.add(mk);
    const lbl = new THREE.Group(); sc.add(lbl);
    return { view: container, renderer: r, cv: r.domElement, scene: sc, camera: cam, world: grp, marker: mk, labels: lbl, surface: null };
  }
  const view = $("viewport");
  const M = makeStageScene(view);
  const { renderer, scene, camera, world, marker, cv } = M;
  let surface = null, labels = M.labels;
  const refView = $("ref-viewport");
  const REF_S = refView ? makeStageScene(refView) : null;

  // ---- synchronised orbit, zoom and pan across both canvases -------------------------------------
  const orbit = { target: new THREE.Vector3(-0.3, 1.0, 0.4), r: 18, theta: 0.85, phi: 1.02 };
  function placeCamera() {
    const { target: t, r, theta, phi } = orbit;
    const px = t.x + r * Math.sin(phi) * Math.cos(theta);
    const py = t.y + r * Math.cos(phi);
    const pz = t.z + r * Math.sin(phi) * Math.sin(theta);
    camera.position.set(px, py, pz);
    camera.lookAt(t);
    dirty = true;
    if (REF_S) {
      REF_S.camera.position.set(px, py, pz);
      REF_S.camera.lookAt(t);
      refDirty = true;
    }
  }
  let moved = false;
  function attachOrbit(el, onHover, onLeave) {
    const pointers = new Map();
    let drag = null, pinch = 0;
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    el.addEventListener("pointerdown", (e) => {
      moved = true;
      el.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
      if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = Math.hypot(a[0] - b[0], a[1] - b[1]); }
    });
    el.addEventListener("pointerup", (e) => { pointers.delete(e.pointerId); if (!pointers.size) drag = null; });
    el.addEventListener("pointercancel", (e) => { pointers.delete(e.pointerId); drag = null; });
    el.addEventListener("pointermove", (e) => {
      if (pointers.has(e.pointerId)) pointers.set(e.pointerId, [e.clientX, e.clientY]);
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) { orbit.r = Math.max(6, Math.min(32, orbit.r * pinch / d)); placeCamera(); }
        pinch = d;
        return;
      }
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        drag.x = e.clientX; drag.y = e.clientY;
        if (drag.pan) {
          const right = new THREE.Vector3().subVectors(camera.position, orbit.target).cross(camera.up).normalize();
          orbit.target.addScaledVector(right, dx * 0.012 * orbit.r / 15);
          orbit.target.y = Math.max(-1, Math.min(4, orbit.target.y + dy * 0.012 * orbit.r / 15));
        } else {
          orbit.theta += dx * 0.006;
          orbit.phi = Math.max(0.12, Math.min(1.52, orbit.phi - dy * 0.006));
        }
        placeCamera();
        hideHover();
        hideRefHover();
        return;
      }
      onHover(e);
    });
    el.addEventListener("pointerleave", onLeave);
    el.addEventListener("wheel", (e) => {
      moved = true;
      e.preventDefault();
      orbit.r = Math.max(6, Math.min(32, orbit.r * Math.exp(e.deltaY * 0.0012)));
      placeCamera();
    }, { passive: false });
  }
  attachOrbit(cv, hover, hideHover);
  if (REF_S) attachOrbit(REF_S.cv, hoverRef, hideRefHover);

  let dirty = true, refDirty = true;
  function resizeOne(st) {
    const w = st.view.clientWidth, h = Math.max(st.view.clientHeight, 1);
    if (!w || !h) return 1;
    st.renderer.setSize(w, h, false);
    st.camera.aspect = w / h;
    st.camera.clearViewOffset();
    st.camera.updateProjectionMatrix();
    return w / h;
  }
  function resize() {
    const aspect = resizeOne(M);
    if (REF_S && !$("ref-pane").hidden) resizeOne(REF_S);
    if (!moved) { orbit.r = Math.min(32, 17.5 * Math.max(1, 1.15 / Math.max(aspect, 0.5))); placeCamera(); }
    dirty = true;
    refDirty = true;
  }
  const ro = new ResizeObserver(resize);
  ro.observe(view);
  if (refView) ro.observe(refView);
  (function frameLoop() {
    if (dirty) { renderer.render(scene, camera); dirty = false; }
    if (REF_S && refDirty && !$("ref-pane").hidden) { REF_S.renderer.render(REF_S.scene, REF_S.camera); refDirty = false; }
    requestAnimationFrame(frameLoop);
  })();

  // ---- geometry ------------------------------------------------------------------------------------
  function layout(fi) {
    // positions along an axis: one smooth segment for a continuous factor, one strip per level
    const f = F()[fi];
    if (f.kind === "continuous") {
      const lo = f.levels[0], hi = f.levels[f.levels.length - 1];
      const pos = (v) => -SIZE / 2 + (v - lo) / (hi - lo || 1) * SIZE;
      return { kind: "c", segs: [f.levels.map((v, i) => ({ p: pos(v), i }))], pos, centre: (i) => pos(f.levels[i]) };
    }
    let order = f.levels.map((_, i) => i);
    const by = S.orderBy[fi];
    if (by >= 0 && f.z && Object.keys(f.z).length) order.sort((a, b) => f.z[f.levels[a]][by] - f.z[f.levels[b]][by]);
    const n = order.length, slot = SIZE / n, gap = slot * 0.2;
    const at = {};
    const segs = order.map((i, k) => { const x0 = -SIZE / 2 + k * slot + gap / 2, x1 = x0 + slot - gap; at[i] = (x0 + x1) / 2; return [{ p: x0, i }, { p: x1, i }]; });
    return { kind: "k", segs, order, slot, centre: (i) => at[i] };
  }
  function design(ix, iy) { const idx = F().map((_, i) => S.fixed[i]); idx[S.ax[0]] = ix; idx[S.ax[1]] = iy; return idx; }

  function rebuild() {
    if (!S.d) return;
    if (surface) { world.remove(surface); surface.traverse((o) => { if (o.geometry) o.geometry.dispose(); }); }
    surface = new THREE.Group();
    const X = layout(S.ax[0]), Y = layout(S.ax[1]);
    const pos = [], col = [], ind = [];
    const cm = cmax();
    const solid = X.kind === "k" || Y.kind === "k";
    const vert = (x, h, z, c) => { pos.push(x, h, z); col.push(c[0], c[1], c[2]); return pos.length / 3 - 1; };
    for (const sx of X.segs) for (const sy of Y.segs) {
      const nx = sx.length, ny = sy.length, base = pos.length / 3, tops = [];
      for (let a = 0; a < nx; a++) for (let b = 0; b < ny; b++) {
        const y = yieldAt(design(sx[a].i, sy[b].i)), failed = y < 0;
        const h = failed ? 0 : y / 100 * H;
        vert(sx[a].p, h, sy[b].p, failed ? GREY : cmap(y / cm));
        tops.push([sx[a].p, h, sy[b].p, Math.max(y, 0)]);
      }
      for (let a = 0; a < nx - 1; a++) for (let b = 0; b < ny - 1; b++) {
        const p = base + a * ny + b, q = p + ny;
        ind.push(p, p + 1, q, q, p + 1, q + 1);
      }
      if (solid) { // walls down to the floor: blocks and slabs, never a bridge between two chemicals
        const edge = (list) => {
          for (let k = 0; k < list.length - 1; k++) {
            const [a, b] = [list[k], list[k + 1]];
            const i0 = vert(a[0], a[1], a[2], cmap(a[3] / cm, 0.7)), i1 = vert(b[0], b[1], b[2], cmap(b[3] / cm, 0.7));
            const i2 = vert(a[0], 0, a[2], cmap(0, 0.55)), i3 = vert(b[0], 0, b[2], cmap(0, 0.55));
            ind.push(i0, i2, i1, i1, i2, i3);
          }
        };
        const T = (a, b) => tops[a * ny + b];
        edge([...Array(ny).keys()].map((b) => T(0, b)));
        edge([...Array(ny).keys()].map((b) => T(nx - 1, b)));
        edge([...Array(nx).keys()].map((a) => T(a, 0)));
        edge([...Array(nx).keys()].map((a) => T(a, ny - 1)));
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    geo.setIndex(ind);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0, side: THREE.DoubleSide }));
    surface.add(mesh);
    surface.userData.mesh = mesh;
    if (!solid) surface.add(contours(X, Y));
    if (S.showPool) surface.add(poolMarkers(X, Y));
    world.add(surface);
    axisLabels(X, Y);
    drawSlice(null);
    dirty = true;
  }
  function contours(X, Y) {
    const pts = [], nx = X.segs[0].length, ny = Y.segs[0].length, every = Math.max(1, Math.round(nx / 7));
    const P = (a, b) => { const y = Math.max(0, yieldAt(design(X.segs[0][a].i, Y.segs[0][b].i))); return [X.segs[0][a].p, y / 100 * H + 0.01, Y.segs[0][b].p]; };
    for (let a = 0; a < nx; a += every) for (let b = 0; b < ny - 1; b++) pts.push(...P(a, b), ...P(a, b + 1));
    for (let b = 0; b < ny; b += every) for (let a = 0; a < nx - 1; a++) pts.push(...P(a, b), ...P(a + 1, b));
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x0b1020, transparent: true, opacity: 0.35 }));
  }
  function poolMarkers(X, Y) {
    const fx = S.ax[0], fy = S.ax[1];
    const heldReal = F().every((f, i) => S.ax.includes(i) || isPool(i, S.fixed[i]));
    const g = new THREE.Group();
    if (!heldReal) return g; // held at a level no experiment uses: no real point in this slice
    const xs = F()[fx].levels.map((_, i) => i).filter((i) => isPool(fx, i));
    const ys = F()[fy].levels.map((_, i) => i).filter((i) => isPool(fy, i));
    const inst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.055, 10, 10), new THREE.MeshBasicMaterial({ color: 0xffffff }), xs.length * ys.length);
    const m = new THREE.Matrix4();
    let k = 0;
    for (const a of xs) for (const b of ys) {
      m.makeTranslation(X.centre(a), Math.max(0, yieldAt(design(a, b))) / 100 * H + 0.07, Y.centre(b));
      inst.setMatrixAt(k++, m);
    }
    g.add(inst);
    return g;
  }

  // ---- labels -----------------------------------------------------------------------------------
  function sprite(text, colour, size, w = 3.2) {
    const c = document.createElement("canvas");
    c.width = 512; c.height = 128;
    const g = c.getContext("2d");
    g.font = `600 ${size}px "Segoe UI", system-ui, sans-serif`;
    g.fillStyle = colour; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(text, 256, 64);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
    s.scale.set(w, w / 4, 1);
    return s;
  }
  function axisLabels(X, Y) {
    scene.remove(labels);
    labels.traverse((o) => { if (o.material) { o.material.map.dispose(); o.material.dispose(); } });
    labels = new THREE.Group();
    const half = SIZE / 2, fx = F()[S.ax[0]], fy = F()[S.ax[1]];
    const title = (f) => label(f);
    const tx = sprite(title(fx), "#f1f5f9", 44); tx.position.set(0, -0.5, half + 1.35); labels.add(tx);
    const ty = sprite(title(fy), "#f1f5f9", 44); ty.position.set(half + 0.9, -0.5, -half * 0.45); labels.add(ty);
    const tz = sprite("Yield (%)", "#f1f5f9", 44); tz.position.set(-half - 0.6, H + 0.5, -half); labels.add(tz);
    const ticks = (A, f, place) => {
      const idx = A.kind === "k" ? A.order : [0, Math.floor((f.levels.length - 1) / 2), f.levels.length - 1];
      const many = idx.length > 6;
      idx.forEach((i) => {
        const txt = f.kind === "component" ? String(f.levels[i]).slice(0, 11) : `${+(+f.levels[i]).toPrecision(3)}`;
        const s = sprite(txt, "#9aa5bd", many ? 34 : 30, many ? 2.2 : 2.6);
        place(s, A.centre(i));
        labels.add(s);
      });
    };
    ticks(X, fx, (s, p) => s.position.set(p, -0.2, half + 0.55));
    ticks(Y, fy, (s, p) => s.position.set(half + 0.7, -0.2, p));
    [0, 50, 100].forEach((v) => { const s = sprite(String(v), "#b8c1d6", 44, 2.6); s.position.set(-half - 0.5, v / 100 * H, -half); labels.add(s); });
    scene.add(labels);
  }

  // ---- hover readout and the 2D slice ---------------------------------------------------------------
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(), tip = $("tooltip");
  function locate(A, fi, p) {
    if (A.kind === "c") {
      const seg = A.segs[0];
      return seg.reduce((best, s) => (Math.abs(s.p - p) < Math.abs(best.p - p) ? s : best)).i;
    }
    return A.order.reduce((best, i) => (Math.abs(A.centre(i) - p) < Math.abs(A.centre(best) - p) ? i : best), A.order[0]);
  }
  function hover(e) {
    if (!surface) return;
    const r = cv.getBoundingClientRect();
    mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObject(surface.userData.mesh)[0];
    if (!hit) { hideHover(); return; }
    const X = layout(S.ax[0]), Y = layout(S.ax[1]);
    const ix = locate(X, S.ax[0], hit.point.x), iy = locate(Y, S.ax[1], hit.point.z);
    const idx = design(ix, iy), y = yieldAt(idx);
    marker.position.set(X.centre(ix), Math.max(0, y) / 100 * H, Y.centre(iy));
    marker.visible = true;
    const real = F().every((_, i) => isPool(i, idx[i]));
    const what = y < 0 ? "failed run" : `${y.toFixed(1)}% ${S.view === "measured" ? "measured" : "yield"}`;
    tip.innerHTML = `<div class="y">${what}</div>` +
      F().map((f, i) => `${S.ax.includes(i) ? "<b>" : ""}${f.name}: ${fmt(i, idx[i])}${S.ax.includes(i) ? "</b>" : ""}`).join("<br>") +
      `<br><span class="small">${real ? "A real experiment an agent can run." : "Between real grid levels."}</span>`;
    tip.hidden = false;
    const vr = view.getBoundingClientRect();
    tip.style.left = Math.min(e.clientX - vr.left + 16, vr.width - 290) + "px";
    tip.style.top = Math.min(e.clientY - vr.top + 16, vr.height - 170) + "px";
    drawSlice({ ix, iy });
    dirty = true;
  }
  function hideHover() { tip.hidden = true; if (marker.visible) { marker.visible = false; dirty = true; } }
  function drawSlice(h) {
    const c = $("slice"), g = c.getContext("2d"), W = c.width, Hh = c.height;
    g.clearRect(0, 0, W, Hh);
    const fx = S.ax[0], fy = S.ax[1], X = layout(fx);
    const iy = h ? h.iy : (S.fixed[fy] || 0);
    $("slice-title").textContent = `Yield across ${F()[fx].name}, at ${F()[fy].name} = ${fmt(fy, iy)}`;
    $("slice-note").textContent = h ? `Highlighted: ${fmt(fx, h.ix)}` : "Hover the landscape to slice it.";
    const pad = 8, pw = W - 2 * pad, ph = Hh - 2 * pad;
    g.strokeStyle = "rgba(148,163,184,0.25)"; g.lineWidth = 1;
    [0, 0.5, 1].forEach((t) => { g.beginPath(); g.moveTo(pad, pad + ph * (1 - t)); g.lineTo(pad + pw, pad + ph * (1 - t)); g.stroke(); });
    const xpos = (p) => pad + (p + SIZE / 2) / SIZE * pw, ypos = (y) => pad + ph * (1 - y / 100);
    if (X.kind === "c") {
      g.beginPath();
      X.segs[0].forEach((s, k) => { const y = Math.max(0, yieldAt(design(s.i, iy))); k ? g.lineTo(xpos(s.p), ypos(y)) : g.moveTo(xpos(s.p), ypos(y)); });
      g.strokeStyle = "#7cbcc6"; g.lineWidth = 2.5; g.stroke();
      g.lineTo(pad + pw, pad + ph); g.lineTo(pad, pad + ph); g.closePath(); g.fillStyle = "rgba(124,188,198,0.16)"; g.fill();
    } else {
      X.order.forEach((i) => {
        const y = Math.max(0, yieldAt(design(i, iy))), cx = xpos(X.centre(i)), bw = X.slot / SIZE * pw * 0.7;
        g.fillStyle = h && h.ix === i ? "#84bda4" : cssColour(y / cmax());
        g.fillRect(cx - bw / 2, ypos(y), bw, pad + ph - ypos(y));
      });
    }
    if (h && X.kind === "c") {
      const y = Math.max(0, yieldAt(design(h.ix, iy)));
      g.fillStyle = "#84bda4"; g.beginPath(); g.arc(xpos(X.centre(h.ix)), ypos(y), 4, 0, 7); g.fill();
    }
  }

  // ---- left 3D comparison pane (Real Shields in Tab 1, Raw Core World in Tab 2, selectable in Tab 3)
  const R = { d: null };
  function activeRefData() { return leftMode() === "core" ? S.coreData : R.d; }
  function refYieldAt(data, idx) {
    let k = 0;
    for (let i = 0; i < idx.length; i++) k += idx[i] * data.strides[i];
    const useMeas = leftMode() === "core" && S.view === "measured" && data.measured;
    const raw = (useMeas ? data.measured : data.values)[k];
    if (data.failed_code !== undefined && raw === data.failed_code) return -1;
    return raw * data.scale;
  }
  function refFmt(data, fi, i) {
    const f = data.factors[fi], v = f.levels[i];
    return f.kind === "component" ? v : `${+(+v).toPrecision(3)}${f.unit ? " " + unit(f.unit) : ""}`;
  }
  function refFixedIdx(data) {
    return data.factors.map((rf, i) => {
      if (!S.d || !F()[i]) return 0;
      const sf = F()[i], sv = sf.levels[S.fixed[i] || 0];
      if (rf.kind === "component") {
        const hit = rf.levels.indexOf(String(sv));
        return hit >= 0 ? hit : 0;
      }
      return rf.levels.reduce((bi, v, j) => (Math.abs(v - sv) < Math.abs(rf.levels[bi] - sv) ? j : bi), 0);
    });
  }
  function refLayout(data, fi, forceDiscrete) {
    const rf = data.factors[fi];
    if (!forceDiscrete && rf.kind === "continuous") {
      const lo = rf.levels[0], hi = rf.levels[rf.levels.length - 1];
      const pos = (v) => -SIZE / 2 + (v - lo) / (hi - lo || 1) * SIZE;
      return { kind: "c", segs: [rf.levels.map((v, i) => ({ p: pos(v), i }))], pos, centre: (i) => pos(rf.levels[i]) };
    }
    let order = rf.levels.map((_, i) => i);
    const sf = S.d && F()[fi];
    const by = S.orderBy[fi];
    const zmap = (rf.z && Object.keys(rf.z).length) ? rf.z : (sf && sf.z);
    if (rf.kind === "component" && by >= 0 && zmap && Object.keys(zmap).length) {
      const zval = (i) => (zmap[rf.levels[i]] ? zmap[rf.levels[i]][by] : 1e9);
      order.sort((a, b) => zval(a) - zval(b));
    }
    const n = order.length, slot = SIZE / n, gap = slot * (forceDiscrete ? 0.22 : 0.2);
    const at = {};
    const segs = order.map((i, k) => {
      const x0 = -SIZE / 2 + k * slot + gap / 2, x1 = x0 + slot - gap;
      at[i] = (x0 + x1) / 2;
      return [{ p: x0, i }, { p: x1, i }];
    });
    return { kind: "k", segs, order, slot, centre: (i) => at[i] };
  }
  function rebuildRef() {
    const mode = leftMode();
    if (!REF_S || !S.d || mode === "chem") return;
    const isShields = mode === "shields";
    const data = activeRefData();
    if ($("ref-badge-title")) {
      $("ref-badge-title").textContent = isShields
        ? "Real Shields lab data (unmodified)"
        : `Raw core world · Seed #${S.seed} (before dials)`;
    }
    if ($("ref-badge")) {
      $("ref-badge").classList.toggle("ref", isShields);
      $("ref-badge").classList.toggle("sim", !isShields);
    }
    if ($("ref-empty")) $("ref-empty").hidden = !isShields || !!data;
    if (!data) return;

    if (REF_S.surface) { REF_S.world.remove(REF_S.surface); REF_S.surface.traverse((o) => { if (o.geometry) o.geometry.dispose(); }); }
    const grp = new THREE.Group();
    const X = refLayout(data, S.ax[0], isShields), Y = refLayout(data, S.ax[1], isShields);
    const baseIdx = refFixedIdx(data);
    const designAt = (ix, iy) => { const idx = baseIdx.slice(); idx[S.ax[0]] = ix; idx[S.ax[1]] = iy; return idx; };
    const pos = [], col = [], ind = [], cm = 100;
    const solid = isShields || X.kind === "k" || Y.kind === "k";
    const vert = (x, h, z, c) => { pos.push(x, h, z); col.push(c[0], c[1], c[2]); return pos.length / 3 - 1; };
    for (const sx of X.segs) for (const sy of Y.segs) {
      const nx = sx.length, ny = sy.length, base = pos.length / 3, tops = [];
      for (let a = 0; a < nx; a++) for (let b = 0; b < ny; b++) {
        const y = refYieldAt(data, designAt(sx[a].i, sy[b].i)), failed = y < 0;
        const h = failed ? 0 : y / 100 * H;
        vert(sx[a].p, h, sy[b].p, failed ? GREY : cmap(y / cm));
        tops.push([sx[a].p, h, sy[b].p, Math.max(y, 0)]);
      }
      for (let a = 0; a < nx - 1; a++) for (let b = 0; b < ny - 1; b++) {
        const p = base + a * ny + b, q = p + ny;
        ind.push(p, p + 1, q, q, p + 1, q + 1);
      }
      if (solid) {
        const edge = (list) => {
          for (let k = 0; k < list.length - 1; k++) {
            const [a, b] = [list[k], list[k + 1]];
            const i0 = vert(a[0], a[1], a[2], cmap(a[3] / cm, 0.7)), i1 = vert(b[0], b[1], b[2], cmap(b[3] / cm, 0.7));
            const i2 = vert(a[0], 0, a[2], cmap(0, 0.55)), i3 = vert(b[0], 0, b[2], cmap(0, 0.55));
            ind.push(i0, i2, i1, i1, i2, i3);
          }
        };
        const T = (a, b) => tops[a * ny + b];
        edge([...Array(ny).keys()].map((b) => T(0, b)));
        edge([...Array(ny).keys()].map((b) => T(nx - 1, b)));
        edge([...Array(nx).keys()].map((a) => T(a, 0)));
        edge([...Array(nx).keys()].map((a) => T(a, ny - 1)));
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    geo.setIndex(ind);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0, side: THREE.DoubleSide }));
    grp.add(mesh);
    grp.userData.mesh = mesh;
    REF_S.surface = grp;
    REF_S.world.add(grp);

    REF_S.scene.remove(REF_S.labels);
    REF_S.labels.traverse((o) => { if (o.material) { o.material.map.dispose(); o.material.dispose(); } });
    REF_S.labels = new THREE.Group();
    const half = SIZE / 2, fx = data.factors[S.ax[0]], fy = data.factors[S.ax[1]];
    const tx = sprite(label(fx), "#f1f5f9", 44); tx.position.set(0, -0.5, half + 1.35); REF_S.labels.add(tx);
    const ty = sprite(label(fy), "#f1f5f9", 44); ty.position.set(half + 0.9, -0.5, -half * 0.45); REF_S.labels.add(ty);
    const tz = sprite("Yield (%)", "#f1f5f9", 44); tz.position.set(-half - 0.6, H + 0.5, -half); REF_S.labels.add(tz);
    const addTicks = (A, f, place) => {
      const idx = A.kind === "k" ? A.order : [0, Math.floor((f.levels.length - 1) / 2), f.levels.length - 1];
      const many = idx.length > 6;
      idx.forEach((i) => {
        const txt = f.kind === "component" ? String(f.levels[i]).slice(0, 11) : `${+(+f.levels[i]).toPrecision(3)}`;
        const s = sprite(txt, "#9eb2b9", many ? 34 : 30, many ? 2.2 : 2.6);
        place(s, A.centre(i));
        REF_S.labels.add(s);
      });
    };
    addTicks(X, fx, (s, p) => s.position.set(p, -0.2, half + 0.55));
    addTicks(Y, fy, (s, p) => s.position.set(half + 0.7, -0.2, p));
    [0, 50, 100].forEach((v) => { const s = sprite(String(v), "#b8c1d6", 44, 2.6); s.position.set(-half - 0.5, v / 100 * H, -half); REF_S.labels.add(s); });
    REF_S.scene.add(REF_S.labels);

    const held = data.factors.map((f, i) => (S.ax.includes(i) ? null : `${f.name}=${refFmt(data, i, baseIdx[i])}`)).filter(Boolean).join(" · ");
    if ($("ref-sub")) {
      $("ref-sub").textContent = isShields
        ? `1,728 measured runs (discrete) · ${held}`
        : `Unmodified dial-0 baseline · ${held}`;
    }
    drawRefSlice(null);
    refDirty = true;
  }
  function drawRefSlice(h) {
    const c = $("ref-slice"), data = activeRefData();
    if (!c || !data || leftMode() === "chem") return;
    const g = c.getContext("2d"), W = c.width, Hh = c.height;
    g.clearRect(0, 0, W, Hh);
    const isShields = leftMode() === "shields";
    const fx = S.ax[0], fy = S.ax[1];
    const X = refLayout(data, fx, isShields);
    const baseIdx = refFixedIdx(data);
    const iy = h ? Math.min(h.iy, data.factors[fy].levels.length - 1) : baseIdx[fy];
    const tag = isShields ? "Shields" : "Raw core";
    if ($("ref-slice-title")) {
      $("ref-slice-title").textContent = `${tag} across ${data.factors[fx].name}, at ${data.factors[fy].name} = ${refFmt(data, fy, iy)}`;
    }
    if ($("ref-slice-note")) {
      $("ref-slice-note").textContent = h ? `Highlighted: ${refFmt(data, fx, h.ix)}` : "Hover either 3D plot to compare slices.";
    }
    const pad = 7, pw = W - 2 * pad, ph = Hh - 2 * pad;
    g.strokeStyle = "rgba(148,163,184,0.22)"; g.lineWidth = 1;
    [0, 0.5, 1].forEach((t) => { g.beginPath(); g.moveTo(pad, pad + ph * (1 - t)); g.lineTo(pad + pw, pad + ph * (1 - t)); g.stroke(); });
    const xpos = (p) => pad + (p + SIZE / 2) / SIZE * pw, ypos = (y) => pad + ph * (1 - y / 100);
    const idxAt = (ix) => { const idx = baseIdx.slice(); idx[fx] = ix; idx[fy] = iy; return idx; };
    if (X.kind === "c") {
      g.beginPath();
      X.segs[0].forEach((s, k) => {
        const y = Math.max(0, refYieldAt(data, idxAt(s.i)));
        k ? g.lineTo(xpos(s.p), ypos(y)) : g.moveTo(xpos(s.p), ypos(y));
      });
      g.strokeStyle = "#d4a373"; g.lineWidth = 2.4; g.stroke();
      g.lineTo(pad + pw, pad + ph); g.lineTo(pad, pad + ph); g.closePath();
      g.fillStyle = "rgba(212,163,115,0.16)"; g.fill();
    } else {
      X.order.forEach((i) => {
        const y = Math.max(0, refYieldAt(data, idxAt(i))), cx = xpos(X.centre(i)), bw = X.slot / SIZE * pw * 0.7;
        g.fillStyle = h && h.ix === i ? "#d4a373" : cssColour(y / 100);
        g.fillRect(cx - bw / 2, ypos(y), bw, pad + ph - ypos(y));
      });
    }
    if (h && X.kind === "c") {
      const y = Math.max(0, refYieldAt(data, idxAt(h.ix)));
      g.fillStyle = "#d4a373"; g.beginPath(); g.arc(xpos(X.centre(h.ix)), ypos(y), 4, 0, 7); g.fill();
    }
  }
  const refRay = new THREE.Raycaster(), refMouse = new THREE.Vector2(), refTip = $("ref-tooltip");
  function hoverRef(e) {
    const mode = leftMode(), data = activeRefData();
    if (!REF_S || !REF_S.surface || !data || mode === "chem") return;
    const isShields = mode === "shields";
    const r = REF_S.cv.getBoundingClientRect();
    refMouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    refRay.setFromCamera(refMouse, REF_S.camera);
    const hit = refRay.intersectObject(REF_S.surface.userData.mesh)[0];
    if (!hit) { hideRefHover(); return; }
    const X = refLayout(data, S.ax[0], isShields), Y = refLayout(data, S.ax[1], isShields);
    const ix = locate(X, S.ax[0], hit.point.x), iy = locate(Y, S.ax[1], hit.point.z);
    const idx = refFixedIdx(data); idx[S.ax[0]] = ix; idx[S.ax[1]] = iy;
    const y = refYieldAt(data, idx);
    REF_S.marker.position.set(X.centre(ix), Math.max(0, y) / 100 * H, Y.centre(iy));
    REF_S.marker.visible = true;
    const head = isShields ? `${y.toFixed(1)}% real lab yield` : (y < 0 ? "failed run" : `${y.toFixed(1)}% core yield`);
    const foot = isShields ? "Unmodified Shields et al. (2021) experiment." : `Core world #${S.seed} (before dials).`;
    refTip.innerHTML = `<div class="y">${head}</div>` +
      data.factors.map((f, i) => `${S.ax.includes(i) ? "<b>" : ""}${f.name}: ${refFmt(data, i, idx[i])}${S.ax.includes(i) ? "</b>" : ""}`).join("<br>") +
      `<br><span class="small">${foot}</span>`;
    refTip.hidden = false;
    const vr = refView.getBoundingClientRect();
    refTip.style.left = Math.min(e.clientX - vr.left + 16, vr.width - 265) + "px";
    refTip.style.top = Math.min(e.clientY - vr.top + 16, vr.height - 165) + "px";
    drawRefSlice({ ix, iy });
    refDirty = true;
  }
  function hideRefHover() {
    if (refTip) refTip.hidden = true;
    if (REF_S && REF_S.marker.visible) { REF_S.marker.visible = false; refDirty = true; }
  }
  async function loadRef() {
    if (!REF_S || !root.dataset.refApi) return;
    try {
      const resp = await fetch(root.dataset.refApi);
      const body = await resp.json();
      if (!resp.ok) throw new Error(body.error || resp.statusText);
      body.values = decode(body.yield_u16);
      body.strides = body.shape.map((_, i) => body.shape.slice(i + 1).reduce((a, b) => a * b, 1));
      R.d = body;
      rebuildRef();
    } catch (_) {
      rebuildRef();
    }
  }

  // ---- instant hover / focus explanations for controls ([data-tip]) -------------------------------
  const uiTip = $("ui-tip");
  if (uiTip) {
    let activeEl = null;
    const placeTip = (el) => {
      uiTip.textContent = el.dataset.tip;
      uiTip.hidden = false;
      const r = el.getBoundingClientRect();
      const tw = uiTip.offsetWidth, th = uiTip.offsetHeight;
      let left, top;
      if (el.closest(".explorer-top")) {
        // Horizontal stepper: always open cleanly BELOW so adjacent steps are never covered
        left = Math.max(12, Math.min(r.left, window.innerWidth - tw - 12));
        top = r.bottom + 8;
      } else {
        const panelEl = document.querySelector(".panel");
        const pr = panelEl ? panelEl.getBoundingClientRect() : r;
        left = pr.right + 10;
        top = r.top + (r.height - th) / 2;
        if (left + tw > window.innerWidth - 12) {
          left = Math.max(12, Math.min(r.left, window.innerWidth - tw - 12));
          top = r.bottom + 8;
        }
        if (top + th > window.innerHeight - 12) top = Math.max(12, r.top - th - 8);
      }
      uiTip.style.left = `${Math.round(left)}px`;
      uiTip.style.top = `${Math.round(Math.max(12, top))}px`;
    };
    const hideTip = () => { activeEl = null; uiTip.hidden = true; };
    [document.querySelector(".explorer-top"), document.querySelector(".panel")].filter(Boolean).forEach((box) => {
      box.addEventListener("pointerover", (e) => {
        const el = e.target.closest("[data-tip]");
        if (el && el !== activeEl) { activeEl = el; placeTip(el); }
      });
      box.addEventListener("pointerout", (e) => {
        if (!activeEl) return;
        const next = e.relatedTarget && e.relatedTarget.closest && e.relatedTarget.closest("[data-tip]");
        if (next !== activeEl) hideTip();
      });
      box.addEventListener("focusin", (e) => {
        const el = e.target.closest("[data-tip]");
        if (el) { activeEl = el; placeTip(el); }
      });
      box.addEventListener("focusout", hideTip);
      box.addEventListener("scroll", hideTip, { passive: true });
    });
  }

  setTab(S.tab);
  placeCamera();
  resize();
  loadRef();
  load();
})();
