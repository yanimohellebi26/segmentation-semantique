// Démo en relecture : vues précalculées par scripts/build_demo.py (assets/demo.json + planches WebP).
"use strict";

// La langue est celle de la page : index.html en français, en/index.html en anglais (textes dans strings.js).
const T = STRINGS[document.documentElement.lang] || STRINGS.fr;
const ASSETS = new URL("assets/", document.currentScript.src).href;
const NF = new Intl.NumberFormat(T.locale);
const pct = (x, digits = 1) =>
  new Intl.NumberFormat(T.locale, { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits }).format(x);
const NF1 = new Intl.NumberFormat(T.locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
// « 89,3 % ± 1,5 » : moyenne des graines et écart-type ; une seule graine n'a pas d'écart-type.
const withSd = (m, sd) => (sd == null ? pct(m) : `${pct(m)} ± ${NF1.format(sd * 100)}`);
const pctSd = (model, key) => withSd(model[key], model.sd?.[key]);
const compact = (n) =>
  n >= 1e6 ? `${new Intl.NumberFormat(T.locale, { maximumFractionDigits: 1 }).format(n / 1e6)}${T.million}` : n >= 1e3 ? `${Math.round(n / 1e3)}${T.thousand}` : NF.format(n);
// Encre du plan : les couleurs vives sont réservées aux classes.
const INK_RAMP = ["#edf3f8", "#cfdbe5", "#a9bccb", "#7f98ac", "#59768d", "#3d5b74", "#29475f", "#14283a"];
const SERIES = { ptv3: "#29475f", pn2: "#a3b5c4" };
const FRAME_MS = 170;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (sel) => document.querySelector(sel);
const el = (tag, attrs = {}, children = []) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "style") Object.assign(node.style, v);
    else node.setAttribute(k, v);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
};
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/* ── Couleurs ───────────────────────────────────────── */
function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function luminance(hex) {
  const lin = hexToRgb(hex).map((c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}
function inkOn(hex) {
  const l = luminance(hex);
  return 1.05 / (l + 0.05) >= (l + 0.05) / (luminance("#0b0b0b") + 0.05) ? "#ffffff" : "#0b0b0b";
}
function rampColor(t) {
  const x = Math.min(1, Math.max(0, t)) * (INK_RAMP.length - 1);
  const i = Math.min(INK_RAMP.length - 2, Math.floor(x));
  const a = hexToRgb(INK_RAMP[i]);
  const b = hexToRgb(INK_RAMP[i + 1]);
  const f = x - i;
  return "#" + a.map((v, k) => Math.round(v + (b[k] - v) * f).toString(16).padStart(2, "0")).join("");
}

/* ── Infobulle ──────────────────────────────────────── */
const tooltip = $("#tooltip");
function placeTip(x, y) {
  const pad = 14;
  const r = tooltip.getBoundingClientRect();
  let left = x + pad;
  let top = y + pad;
  if (left + r.width > window.innerWidth - 8) left = x - r.width - pad;
  if (top + r.height > window.innerHeight - 8) top = y - r.height - pad;
  tooltip.style.left = `${Math.max(8, left)}px`;
  tooltip.style.top = `${Math.max(8, top)}px`;
}
function bindTip(node, html) {
  const show = (x, y) => {
    tooltip.innerHTML = html();
    tooltip.hidden = false;
    placeTip(x, y);
  };
  node.addEventListener("pointerenter", (e) => show(e.clientX, e.clientY));
  node.addEventListener("pointermove", (e) => placeTip(e.clientX, e.clientY));
  node.addEventListener("pointerleave", () => (tooltip.hidden = true));
  node.addEventListener("focus", () => {
    const r = node.getBoundingClientRect();
    show(r.left + r.width / 2, r.bottom);
  });
  node.addEventListener("blur", () => (tooltip.hidden = true));
}

const zoneLabel = (b) => T.zone(b.city, b.number);
const className = (i) => T.classes[i];

/* ── Visionneuse ────────────────────────────────────── */
function createViewer(demo) {
  const { frames, columns, frame_size: [fw, fh] } = demo;
  const classes = demo.classes;
  const canvases = { left: $("#canvas-left"), right: $("#canvas-right") };
  for (const c of Object.values(canvases)) Object.assign(c, { width: fw, height: fh });
  const ctx = { left: canvases.left.getContext("2d"), right: canvases.right.getContext("2d") };
  const viewer = $("#viewer");
  const frame = $("#frame");
  const handle = $("#handle");
  const loading = $("#loading");
  const angle = $("#angle");
  const angleValue = $("#angle-value");
  const playButton = $("#play");
  const modeGroup = $("#right-modes");
  const cache = new Map();
  const loaded = new Map();
  const state = { block: 0, mode: "ptv3", frame: 0, playing: !reduceMotion, visible: true };
  angle.max = String(frames - 1);

  /* Planches de vues, chargées une par une et gardées en mémoire */
  function atlas(blockId, mode) {
    const key = `${blockId}-${mode}`;
    if (!cache.has(key)) {
      cache.set(
        key,
        new Promise((resolve, reject) => {
          const img = new Image();
          img.decoding = "async";
          img.onload = () => {
            loaded.set(key, img);
            resolve(img);
          };
          img.onerror = () => {
            cache.delete(key); // un nouveau clic réessaie
            reject(new Error(key));
          };
          img.src = `${ASSETS}blocks/${key}.webp`;
        }),
      );
    }
    return cache.get(key);
  }
  // Ouverture : la première vue seule (environ vingt fois plus légère que la planche), le temps que tout arrive.
  const first = new Map();
  function openingView(b) {
    for (const mode of [b.left, state.mode]) {
      const img = new Image();
      img.onload = () => {
        first.set(`${b.id}-${mode}`, img);
        draw();
      };
      img.src = `${ASSETS}blocks/${b.id}-${mode}-first.webp`;
    }
  }
  const ensure = (b, mode) => Promise.all([atlas(b.id, b.left), atlas(b.id, mode)]);

  function drawOne(side, mode) {
    const key = `${demo.blocks[state.block].id}-${mode}`;
    const img = loaded.get(key);
    ctx[side].clearRect(0, 0, fw, fh);
    if (!img) {
      if (state.frame === 0 && first.has(key)) ctx[side].drawImage(first.get(key), 0, 0, fw, fh);
      return false;
    }
    ctx[side].drawImage(img, (state.frame % columns) * fw, Math.floor(state.frame / columns) * fh, fw, fh, 0, 0, fw, fh);
    return true;
  }
  function draw() {
    const left = drawOne("left", demo.blocks[state.block].left);
    const ready = drawOne("right", state.mode) && left;
    loading.hidden = ready;
    viewer.setAttribute("aria-busy", String(!ready));
    angle.value = String(state.frame);
    angleValue.textContent = `${Math.round((state.frame * 360) / frames)}°`;
    angle.setAttribute("aria-valuetext", angleValue.textContent);
    return ready;
  }
  async function load() {
    const { block, mode } = state;
    const current = () => state.block === block && state.mode === mode;
    loading.textContent = T.loading;
    draw();
    try {
      await ensure(demo.blocks[block], mode);
      if (current()) draw();
    } catch {
      if (current()) loading.textContent = T.loadError;
    }
  }

  /* Rotation */
  function setFrame(f) {
    state.frame = ((f % frames) + frames) % frames;
    draw();
  }
  function setPlaying(on) {
    state.playing = on;
    playButton.textContent = on ? T.pause : T.play;
  }
  let last = 0;
  function tick(t) {
    if (state.playing && state.visible && loading.hidden && t - last >= FRAME_MS) {
      last = t;
      setFrame(state.frame + 1);
    }
    requestAnimationFrame(tick);
  }
  new IntersectionObserver(([entry]) => (state.visible = entry.isIntersecting)).observe(frame);
  angle.addEventListener("input", () => {
    setPlaying(false);
    setFrame(Number(angle.value));
  });
  playButton.addEventListener("click", () => setPlaying(!state.playing));

  /* Ligne de comparaison */
  let sweep = 0;
  function setSplit(percent) {
    const v = Math.min(100, Math.max(0, percent));
    frame.style.setProperty("--split", `${v}%`);
    handle.setAttribute("aria-valuenow", String(Math.round(v)));
    handle.setAttribute("aria-valuetext", T.split(T.left[demo.blocks[state.block].left], pct(v / 100, 0), T.modes[state.mode], pct(1 - v / 100, 0)));
  }
  function openingSweep() {
    const start = performance.now();
    const step = (t) => {
      const x = Math.min(1, Math.max(0, (t - start) / 1400));
      setSplit(96 - 46 * (1 - (1 - x) ** 3));
      if (x < 1) sweep = requestAnimationFrame(step);
    };
    sweep = requestAnimationFrame(step);
  }
  const stopSweep = () => cancelAnimationFrame(sweep);

  // Tirer la ligne la déplace ; tirer ailleurs fait tourner la zone.
  let drag = null;
  frame.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    stopSweep();
    const onLine = handle.contains(e.target);
    const box = frame.getBoundingClientRect();
    drag = onLine
      ? { box, offset: e.clientX - box.left - (parseFloat(frame.style.getPropertyValue("--split")) / 100) * box.width }
      : { x: e.clientX, frame: state.frame, step: (box.width * 1.2) / frames };
    if (!onLine) {
      setPlaying(false);
      frame.classList.add("dragging");
    }
    frame.setPointerCapture(e.pointerId);
  });
  frame.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (drag.box) setSplit(((e.clientX - drag.offset - drag.box.left) / drag.box.width) * 100);
    else setFrame(drag.frame + Math.round(-(e.clientX - drag.x) / drag.step));
  });
  const release = () => {
    drag = null;
    frame.classList.remove("dragging");
  };
  frame.addEventListener("pointerup", release);
  frame.addEventListener("pointercancel", release);
  handle.addEventListener("keydown", (e) => {
    const now = Number(handle.getAttribute("aria-valuenow"));
    const next = { ArrowLeft: now - 2, ArrowDown: now - 2, ArrowRight: now + 2, ArrowUp: now + 2, PageDown: now - 10, PageUp: now + 10, Home: 0, End: 100 }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    stopSweep();
    setSplit(next);
  });

  const errorKey = el("div", { class: "error-key" }, [
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.correct } }), T.rightPoint]),
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.wrong } }), T.wrongPoint]),
  ]);
  frame.append(errorKey);
  function setMode(mode) {
    state.mode = mode;
    modeGroup.querySelectorAll("button").forEach((btn) => btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode)));
    errorKey.hidden = mode !== "errors";
    updateLabels();
    return load();
  }
  function buildModes(b) {
    if (!b.right.includes(state.mode)) state.mode = b.right[0];
    modeGroup.replaceChildren(
      ...b.right.map((m) => {
        const btn = el("button", { type: "button", "data-mode": m, "aria-pressed": "false", text: T.modes[m] });
        btn.addEventListener("click", () => setMode(m));
        return btn;
      }),
    );
  }

  const picker = $("#block-picker");
  const perCity = {};
  for (const b of demo.blocks) if (b.unseen) b.number = perCity[b.city] = (perCity[b.city] || 0) + 1;
  const tabs = demo.blocks.map((b, i) => {
    const score = b.unseen ? T.tabUnseen : T.tabScore(pct(b.models.ptv3.accuracy));
    const tab = el("button", { type: "button", role: "tab", class: "zone", "aria-controls": "viewer", "aria-selected": "false", tabindex: "-1" }, [
      el("img", { src: `${ASSETS}blocks/${b.id}-thumb.webp`, alt: "", width: "280", height: "210" }),
      el("span", {}, [el("b", { text: `${b.city} ${b.number}` }), el("span", { text: score })]),
    ]);
    tab.addEventListener("click", () => selectBlock(i));
    tab.addEventListener("keydown", (e) => {
      const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      const k = (next + tabs.length) % tabs.length;
      tabs[k].focus();
      selectBlock(k);
    });
    picker.append(tab);
    return tab;
  });

  function describe(counts, total) {
    return counts
      .map((n, i) => [n, i])
      .filter(([n]) => n > 0)
      .sort((a, b) => b[0] - a[0])
      .map(([n, i]) => `${className(i)} ${pct(n / total, 0)}`)
      .join(", ");
  }
  function updateLabels() {
    const b = demo.blocks[state.block];
    $("#left-title").textContent = T.left[b.left];
    $("#right-title").textContent = T.modes[state.mode];
    canvases.left.setAttribute(
      "aria-label",
      b.left === "truth" ? T.ariaTruth(zoneLabel(b), describe(b.truth_counts, b.points)) : T.ariaRaw(zoneLabel(b)),
    );
    const m = b.models[state.mode];
    canvases.right.setAttribute(
      "aria-label",
      state.mode === "errors"
        ? T.ariaErrors(zoneLabel(b), pct(1 - b.models.ptv3.accuracy))
        : T.ariaPrediction(T.modes[state.mode], zoneLabel(b), describe(m.pred_counts, b.points)),
    );
    setSplit(parseFloat(frame.style.getPropertyValue("--split")) || 0);
    renderCartouche(b);
  }
  function renderCartouche(b) {
    const key = state.mode === "pn2" ? "pn2" : "ptv3";
    $("#block-title").textContent = zoneLabel(b);
    const rows = b.unseen
      ? [
          [T.score, T.noScore, "main none"],
          [T.zonePoints, NF.format(b.points)],
          [T.model, T.modes[key]],
          [T.trainedOn, T.fourStreets],
        ]
      : [
          [T.streetMiou(b.street), pctSd(demo.results[b.street].models[key], "mean_iou"), "main"],
          [T.zoneAccuracy, pct(b.models[key].accuracy)],
          [T.zonePoints, NF.format(b.points)],
          [T.model, T.modes[key]],
          [T.trainedOn, demo.results[b.street].train.join(", ")],
        ];
    $("#cartouche").replaceChildren(
      ...rows.map(([label, value, kind = ""]) => {
        const [main, none] = kind.split(" ");
        return el("div", { class: main || "" }, [el("dt", { text: label }), el("dd", { class: none || "", text: value })]);
      }),
    );
  }
  function noteOf(b) {
    if (b.unseen) return T.unseenNote;
    const e = b.models.ptv3.main_error;
    const text = T.note(pct(b.models.ptv3.accuracy), pct(b.models.pn2.accuracy));
    return `${text}${e ? T.noteError(NF.format(e.points), T.quote(className(e.truth)), T.quote(className(e.pred))) : ""}.`;
  }
  function segBar(container, counts, total, model) {
    container.setAttribute("role", "img");
    container.setAttribute("aria-label", model ? T.barAriaBy(model, describe(counts, total)) : T.barAriaTruth(describe(counts, total)));
    counts.forEach((n, i) => {
      if (!n) return;
      const share = n / total;
      const c = classes[i];
      const part = el("div", { class: "seg-part", style: { flex: `${n} 1 0`, background: c.color, color: inkOn(c.color) } });
      if (share >= 0.16) part.textContent = pct(share, 0);
      bindTip(part, () => `<strong>${escapeHtml(className(i))}</strong><br>${T.share(model ? T.pointsBy(NF.format(n), model) : T.pointsTruth(NF.format(n)), pct(share))}`);
      container.append(part);
    });
  }
  function renderInfo(b) {
    $("#block-note").textContent = noteOf(b);
    const rows = $("#bars");
    rows.replaceChildren();
    const addRow = (label, counts, model) => {
      const bar = el("div", { class: "seg-bar" });
      rows.append(el("div", { class: "seg-row" }, [el("span", { class: "seg-label", text: label }), bar]));
      segBar(bar, counts, b.points, model);
    };
    if (!b.unseen) addRow(T.barTruth, b.truth_counts, null);
    addRow("PTv3", b.models.ptv3.pred_counts, "PTv3");
    if (b.models.pn2) addRow("PointNet++", b.models.pn2.pred_counts, "PointNet++");
    const present = (c) => Object.values(b.models).some((m) => m.pred_counts[c.index] > 0) || (b.truth_counts || [])[c.index] > 0;
    $("#block-legend").replaceChildren(
      ...classes.map((c) =>
        el("li", present(c) ? {} : { class: "absent", title: T.absent }, [el("i", { class: "swatch", style: { background: c.color } }), className(c.index)]),
      ),
      ...(b.ignored ? [el("li", { title: T.ignoredTitle }, [el("i", { class: "swatch", style: { background: demo.colors.ignored } }), T.ignored])] : []),
    );
  }
  function selectBlock(i) {
    state.block = i;
    tabs.forEach((t, k) => {
      t.setAttribute("aria-selected", String(k === i));
      t.tabIndex = k === i ? 0 : -1;
    });
    const t = tabs[i];
    picker.scrollTo({ left: t.offsetLeft - (picker.clientWidth - t.offsetWidth) / 2, behavior: reduceMotion ? "auto" : "smooth" });
    const b = demo.blocks[i];
    renderInfo(b);
    buildModes(b);
    return setMode(state.mode);
  }

  setSplit(reduceMotion ? 50 : 96);
  setPlaying(state.playing);
  openingView(demo.blocks[0]);
  selectBlock(0).then(() => {
    if (!reduceMotion && !drag) openingSweep();
  });
  requestAnimationFrame(tick);
}

/* ── Résultats par rue de test ──────────────────────── */
function renderResults(demo) {
  const classes = demo.classes;
  const streets = Object.keys(demo.results);
  const group = $("#street-switch");
  const buttons = streets.map((s) => {
    const r = demo.results[s];
    const btn = el("button", { type: "button", "aria-pressed": "false", text: r.city === s ? s : `${r.city} (${s})` });
    btn.addEventListener("click", () => show(s));
    group.append(btn);
    return btn;
  });
  $("#series-legend").replaceChildren(
    ...Object.entries(SERIES).map(([k, color]) => el("span", {}, [el("i", { class: "swatch square", style: { background: color } }), T.series[k]])),
  );

  function show(street) {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(streets[i] === street)));
    const r = demo.results[street];
    const p = r.models.ptv3;
    const q = r.models.pn2;
    const support = classes.map((c) => p.support[c.name]);
    const total = support.reduce((a, b) => a + b, 0);
    const order = classes.map((c) => c.index).sort((a, b) => support[b] - support[a]);
    const iou = (m, i) => m.iou[classes[i].name]; // moyenne des graines
    const iouSd = (m, i) => withSd(iou(m, i), m.sd?.iou[classes[i].name]);
    const name = className;

    $("#results-lead").textContent =
      T.lead(r.city, NF.format(p.points), r.train.join(", "));

    const ground = support[classes.findIndex((c) => c.name === "sol")] / total;
    const values = [[p, "mean_iou"], [q, "mean_iou"], [p, "overall_accuracy"]];
    const tiles = T.tiles(pct(ground, 0), p.seeds).map(([label, note], i) => [label, values[i], note]);
    $("#tiles").replaceChildren(
      ...tiles.map(([label, value, note]) =>
        el("div", { class: "tile" }, [el("div", { class: "tile-label", text: label }), el("div", { class: "tile-value" }, [pct(value[0][value[1]]), el("small", { text: ` ± ${NF1.format(value[0].sd[value[1]] * 100)}` })]), el("div", { class: "tile-note", text: note })]),
      ),
    );

    const chart = $("#iou-chart");
    chart.replaceChildren();
    for (const i of order) {
      const vals = { ptv3: iou(p, i), pn2: iou(q, i) };
      const track = el("div", { class: "iou-track", role: "img", tabindex: "0", "aria-label": T.iouAria(name(i), pct(vals.ptv3), pct(vals.pn2)) });
      const values = el("div", { class: "iou-values", "aria-hidden": "true" });
      for (const [k, v] of Object.entries(vals)) {
        track.append(el("div", { class: "iou-bar", style: { width: `${v * 100}%`, background: SERIES[k] } }));
        values.append(el("span", { text: pct(v) }));
      }
      bindTip(track, () => T.iouTip(escapeHtml(name(i)), iouSd(p, i), iouSd(q, i), NF.format(support[i])));
      chart.append(el("div", { class: "iou-row" }, [el("div", { class: "iou-name" }, [name(i), " ", el("small", { text: `(${compact(support[i])})` })]), track, values]));
    }
    chart.append(el("div", { class: "iou-axis", "aria-hidden": "true" }, [el("div", { class: "iou-ticks" }, [0, 0.5, 1].map((v) => el("span", { text: pct(v, 0) })))]));

    const conf = p.confusion;
    const rowShare = (a, b) => conf[a][b] / Math.max(1, conf[a].reduce((x, y) => x + y, 0));
    const table = $("#matrix");
    table.setAttribute("aria-label", T.matrixAria);
    const head = el("tr", {}, [el("th", { class: "corner", scope: "col", text: T.corner })]);
    order.forEach((j) => head.append(el("th", { scope: "col" }, [el("span", { text: name(j) })])));
    const body = el("tbody");
    for (const i of order) {
      const tr = el("tr", {}, [el("th", { scope: "row", text: name(i) })]);
      for (const j of order) {
        const share = rowShare(i, j);
        const count = conf[i][j];
        const bg = count === 0 ? "#f8fbfd" : rampColor(0.08 + 0.92 * share);
        const td = el("td", { class: i === j ? "diag" : "", style: { background: bg, color: inkOn(bg) } });
        if (share >= 0.05) td.textContent = pct(share, 0);
        bindTip(td, () => T.cellTip(escapeHtml(name(i)), escapeHtml(name(j)), NF.format(count), pct(share)));
        tr.append(td);
      }
      body.append(tr);
    }
    table.replaceChildren(el("thead", {}, head), body);
    document.querySelector(".ramp").style.background = `linear-gradient(to right, ${INK_RAMP.join(", ")})`;

    $("#class-table").replaceChildren(
      el("thead", {}, el("tr", {}, T.tableHead.map((t) => el("th", { scope: "col", text: t })))),
      el("tbody", {}, order.map((i) => el("tr", {}, [el("td", { text: name(i) }), el("td", { text: NF.format(support[i]) }), el("td", { text: iouSd(p, i) }), el("td", { text: iouSd(r.models.scratch, i) }), el("td", { text: iouSd(q, i) })]))),
    );

    // Lecture : chiffres tirés du rapport de la rue affichée.
    const weakest = [...order].sort((a, b) => iou(p, a) - iou(p, b)).slice(0, 2);
    const confusedWith = (i) => {
      const row = conf[i].map((n, j) => (j === i ? -1 : n));
      const j = row.indexOf(Math.max(...row));
      return [name(j), rowShare(i, j)];
    };
    const weakText = weakest
      .map((i) => {
        const [other, share] = confusedWith(i);
        return T.weak(T.quote(escapeHtml(name(i))), pct(iou(p, i)), pct(share, 0), T.quote(escapeHtml(other)));
      })
      .join(T.and);
    const items = T.limits(weakText, pct(ground, 0), pctSd(p, "mean_iou"), pct(r.models.scratch.mean_iou));
    $("#honest-list").replaceChildren(
      ...items.map((html) => {
        const li = el("li");
        li.innerHTML = html;
        return li;
      }),
    );
  }
  show(streets[0]);
}

fetch(`${ASSETS}demo.json`)
  .then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  })
  .then((demo) => {
    createViewer(demo);
    renderResults(demo);
  })
  .catch((err) => {
    $("#viewer").replaceChildren(el("p", { class: "intro", text: T.dataError(err.message) }));
  });
