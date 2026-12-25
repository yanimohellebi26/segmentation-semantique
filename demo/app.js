// Démo en relecture : vues précalculées par scripts/build_demo.py (assets/demo.json + planches WebP).
"use strict";

const NF = new Intl.NumberFormat("fr-FR");
const pct = (x, digits = 1) =>
  new Intl.NumberFormat("fr-FR", { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits }).format(x);
const compact = (n) =>
  n >= 1e6 ? `${new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 }).format(n / 1e6)} M` : n >= 1e3 ? `${Math.round(n / 1e3)} k` : NF.format(n);
// Encre du plan : les couleurs vives sont réservées aux classes.
const INK_RAMP = ["#edf3f8", "#cfdbe5", "#a9bccb", "#7f98ac", "#59768d", "#3d5b74", "#29475f", "#14283a"];
const SERIES = { ptv3: "#29475f", pn2: "#a3b5c4" };
const MODE_LABELS = { ptv3: "Point Transformer V3", pn2: "PointNet++", errors: "Erreurs du modèle" };
const LEFT = { truth: "Vérité terrain", refl: "Relevé brut" };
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

const zoneLabel = (b) => `${b.city}, zone ${b.number}`;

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
          img.src = `assets/blocks/${key}.webp`;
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
      img.src = `assets/blocks/${b.id}-${mode}-first.webp`;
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
    loading.textContent = "Chargement des vues…";
    draw();
    try {
      await ensure(demo.blocks[block], mode);
      if (current()) draw();
    } catch {
      if (current()) loading.textContent = "Vues non chargées. Choisissez la zone à nouveau pour réessayer.";
    }
  }

  /* Rotation */
  function setFrame(f) {
    state.frame = ((f % frames) + frames) % frames;
    draw();
  }
  function setPlaying(on) {
    state.playing = on;
    playButton.textContent = on ? "Pause" : "Tourner";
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
    handle.setAttribute("aria-valuetext", `${Math.round(v)} % ${LEFT[demo.blocks[state.block].left]}, ${Math.round(100 - v)} % ${MODE_LABELS[state.mode]}`);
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
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.correct } }), "point juste"]),
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.wrong } }), "point mal classé, grossi"]),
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
        const btn = el("button", { type: "button", "data-mode": m, "aria-pressed": "false", text: MODE_LABELS[m] });
        btn.addEventListener("click", () => setMode(m));
        return btn;
      }),
    );
  }

  const picker = $("#block-picker");
  const perCity = {};
  for (const b of demo.blocks) if (b.unseen) b.number = perCity[b.city] = (perCity[b.city] || 0) + 1;
  const tabs = demo.blocks.map((b, i) => {
    const score = b.unseen ? "sans vérité terrain" : `${pct(b.models.ptv3.accuracy)} justes`;
    const tab = el("button", { type: "button", role: "tab", class: "zone", "aria-controls": "viewer", "aria-selected": "false", tabindex: "-1" }, [
      el("img", { src: `assets/blocks/${b.id}-thumb.webp`, alt: "", width: "280", height: "210" }),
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
      .map(([n, i]) => `${classes[i].name} ${pct(n / total, 0)}`)
      .join(", ");
  }
  function updateLabels() {
    const b = demo.blocks[state.block];
    $("#left-title").textContent = LEFT[b.left];
    $("#right-title").textContent = MODE_LABELS[state.mode];
    canvases.left.setAttribute(
      "aria-label",
      b.left === "truth" ? `Vérité terrain, ${zoneLabel(b)}. ${describe(b.truth_counts, b.points)}` : `Relevé brut, ${zoneLabel(b)}, intensité du retour laser en niveaux de gris.`,
    );
    const m = b.models[state.mode];
    canvases.right.setAttribute(
      "aria-label",
      state.mode === "errors"
        ? `Erreurs de Point Transformer V3, ${zoneLabel(b)} : ${pct(1 - b.models.ptv3.accuracy)} des points mal classés, en rouge.`
        : `Prédiction ${MODE_LABELS[state.mode]}, ${zoneLabel(b)}. ${describe(m.pred_counts, b.points)}`,
    );
    setSplit(parseFloat(frame.style.getPropertyValue("--split")) || 0);
    renderCartouche(b);
  }
  function renderCartouche(b) {
    const key = state.mode === "pn2" ? "pn2" : "ptv3";
    $("#block-title").textContent = zoneLabel(b);
    const rows = b.unseen
      ? [
          ["Score", "aucun : pas de vérité terrain publique", "main none"],
          ["Points de la zone", NF.format(b.points)],
          ["Modèle", MODE_LABELS[key]],
          ["Entraîné sur", "les quatre rues annotées de Paris et de Lille"],
        ]
      : [
          [`mIoU sur toute la rue (${b.street})`, pct(demo.results[b.street].models[key].mean_iou), "main"],
          ["Points justes dans la zone", pct(b.models[key].accuracy)],
          ["Points de la zone", NF.format(b.points)],
          ["Modèle", MODE_LABELS[key]],
          ["Entraîné sur", demo.results[b.street].train.join(", ")],
        ];
    $("#cartouche").replaceChildren(
      ...rows.map(([label, value, kind = ""]) => {
        const [main, none] = kind.split(" ");
        return el("div", { class: main || "" }, [el("dt", { text: label }), el("dd", { class: none || "", text: value })]);
      }),
    );
  }
  function segBar(container, counts, total, word) {
    container.setAttribute("role", "img");
    container.setAttribute("aria-label", `Points ${word} : ${describe(counts, total)}`);
    counts.forEach((n, i) => {
      if (!n) return;
      const share = n / total;
      const c = classes[i];
      const part = el("div", { class: "seg-part", style: { flex: `${n} 1 0`, background: c.color, color: inkOn(c.color) } });
      if (share >= 0.16) part.textContent = pct(share, 0);
      bindTip(part, () => `<strong>${escapeHtml(c.name)}</strong><br>${NF.format(n)} points ${word}, soit ${pct(share)}`);
      container.append(part);
    });
  }
  function renderInfo(b) {
    $("#block-note").textContent = b.unseen
      ? "Cette ville est absente de l'entraînement et ses étiquettes ne sont pas publiques : la prédiction ne peut pas être notée. " +
        "À gauche de la ligne, l'intensité du retour laser, sans annotation."
      : b.note;
    const rows = $("#bars");
    rows.replaceChildren();
    const addRow = (label, counts, word) => {
      const bar = el("div", { class: "seg-bar" });
      rows.append(el("div", { class: "seg-row" }, [el("span", { class: "seg-label", text: label }), bar]));
      segBar(bar, counts, b.points, word);
    };
    if (!b.unseen) addRow("Vérité", b.truth_counts, "réels");
    addRow("PTv3", b.models.ptv3.pred_counts, "prédits par PTv3");
    if (b.models.pn2) addRow("PointNet++", b.models.pn2.pred_counts, "prédits par PointNet++");
    const present = (c) => Object.values(b.models).some((m) => m.pred_counts[c.index] > 0) || (b.truth_counts || [])[c.index] > 0;
    $("#block-legend").replaceChildren(
      ...classes.map((c) =>
        el("li", present(c) ? {} : { class: "absent", title: "absente de cette zone" }, [el("i", { class: "swatch", style: { background: c.color } }), c.name]),
      ),
      ...(b.ignored ? [el("li", { title: "points exclus du score" }, [el("i", { class: "swatch", style: { background: demo.colors.ignored } }), "non classé (exclu)"])] : []),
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
    ...Object.entries(SERIES).map(([k, color]) => el("span", {}, [el("i", { class: "swatch square", style: { background: color } }), demo.models[k]])),
  );

  function show(street) {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(streets[i] === street)));
    const r = demo.results[street];
    const p = r.models.ptv3;
    const q = r.models.pn2;
    const support = classes.map((c) => p.support[c.name]);
    const total = support.reduce((a, b) => a + b, 0);
    const order = classes.map((c) => c.index).sort((a, b) => support[b] - support[a]);
    const name = (i) => classes[i].name;

    $("#results-lead").textContent =
      `Rue de test à ${r.city}, ${NF.format(p.points)} points, absente de l'entraînement : les deux modèles ont appris sur ` +
      `${r.train.join(", ")}. Chaque point reçoit une prédiction ; les points « non classés » sont exclus, comme dans le benchmark.`;

    const ground = support[classes.findIndex((c) => c.name === "sol")] / total;
    const tiles = [
      ["mIoU, Point Transformer V3", pct(p.mean_iou), "moyenne de l'IoU des neuf classes, l'indicateur à retenir"],
      ["mIoU, PointNet++ réentraîné", pct(q.mean_iou), "même rue, mêmes données, même évaluation"],
      ["Précision globale, PTv3", pct(p.overall_accuracy), `le sol fait à lui seul ${pct(ground, 0)} des points`],
    ];
    $("#tiles").replaceChildren(
      ...tiles.map(([label, value, note]) =>
        el("div", { class: "tile" }, [el("div", { class: "tile-label", text: label }), el("div", { class: "tile-value", text: value }), el("div", { class: "tile-note", text: note })]),
      ),
    );

    const chart = $("#iou-chart");
    chart.replaceChildren();
    for (const i of order) {
      const vals = { ptv3: p.iou[name(i)] ?? 0, pn2: q.iou[name(i)] ?? 0 };
      const track = el("div", { class: "iou-track", role: "img", tabindex: "0", "aria-label": `${name(i)} : IoU ${pct(vals.ptv3)} pour PTv3, ${pct(vals.pn2)} pour PointNet++` });
      const values = el("div", { class: "iou-values", "aria-hidden": "true" });
      for (const [k, v] of Object.entries(vals)) {
        track.append(el("div", { class: "iou-bar", style: { width: `${v * 100}%`, background: SERIES[k] } }));
        values.append(el("span", { text: pct(v) }));
      }
      bindTip(track, () => `<strong>${escapeHtml(name(i))}</strong><br>PTv3 : IoU ${pct(vals.ptv3)}<br>PointNet++ : IoU ${pct(vals.pn2)}<br>${NF.format(support[i])} points réels`);
      chart.append(el("div", { class: "iou-row" }, [el("div", { class: "iou-name" }, [name(i), " ", el("small", { text: `(${compact(support[i])})` })]), track, values]));
    }
    chart.append(el("div", { class: "iou-axis", "aria-hidden": "true" }, [el("div", { class: "iou-ticks" }, [0, 50, 100].map((v) => el("span", { text: `${v} %` })))]));

    const conf = p.confusion;
    const rowShare = (a, b) => conf[a][b] / Math.max(1, conf[a].reduce((x, y) => x + y, 0));
    const table = $("#matrix");
    table.setAttribute("aria-label", "Matrice de confusion de Point Transformer V3, normalisée par ligne");
    const head = el("tr", {}, [el("th", { class: "corner", scope: "col", text: "réel \\ prédit" })]);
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
        bindTip(td, () => `Réel <strong>${escapeHtml(name(i))}</strong> → prédit <strong>${escapeHtml(name(j))}</strong><br>${NF.format(count)} points, soit ${pct(share)} des points ${escapeHtml(name(i))}`);
        tr.append(td);
      }
      body.append(tr);
    }
    table.replaceChildren(el("thead", {}, head), body);
    document.querySelector(".ramp").style.background = `linear-gradient(to right, ${INK_RAMP.join(", ")})`;

    $("#class-table").replaceChildren(
      el("thead", {}, el("tr", {}, ["Classe", "Points réels", "IoU PTv3", "IoU PointNet++"].map((t) => el("th", { scope: "col", text: t })))),
      el("tbody", {}, order.map((i) => el("tr", {}, [el("td", { text: name(i) }), el("td", { text: NF.format(support[i]) }), el("td", { text: pct(p.iou[name(i)] ?? 0) }), el("td", { text: pct(q.iou[name(i)] ?? 0) })]))),
    );

    // Lecture : chiffres tirés du rapport de la rue affichée.
    const weakest = [...order].sort((a, b) => (p.iou[name(a)] ?? 0) - (p.iou[name(b)] ?? 0)).slice(0, 2);
    const confusedWith = (i) => {
      const row = conf[i].map((n, j) => (j === i ? -1 : n));
      const j = row.indexOf(Math.max(...row));
      return [name(j), rowShare(i, j)];
    };
    const weakText = weakest
      .map((i) => {
        const [other, share] = confusedWith(i);
        return `« ${escapeHtml(name(i))} » (IoU ${pct(p.iou[name(i)] ?? 0)}, ${pct(share, 0)} de ses points pris pour « ${escapeHtml(other)} »)`;
      })
      .join(" et ");
    const items = [
      "<strong>La rue de test n'a jamais été vue.</strong> Les hyperparamètres ont été fixés avant toute évaluation et c'est le modèle de la dernière étape qui est noté : aucune rue de test n'a servi à les régler. Un seul entraînement par modèle et par rue : l'écart entre graines n'est pas mesuré.",
      `<strong>Les classes les plus difficiles ici sont</strong> ${weakText}.`,
      `<strong>La précision globale flatte les modèles.</strong> Le sol fait ${pct(ground, 0)} des points : le reconnaître suffit à afficher une précision élevée. Le mIoU, qui pèse autant un potelet qu'une façade, est l'indicateur à retenir.`,
      "<strong>Ces chiffres ne se comparent pas au classement officiel du benchmark</strong>, calculé sur trois autres rues (Ajaccio et Dijon) dont les étiquettes ne sont pas publiques.",
    ];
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

fetch("assets/demo.json")
  .then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  })
  .then((demo) => {
    createViewer(demo);
    renderResults(demo);
  })
  .catch((err) => {
    $("#viewer").replaceChildren(el("p", { class: "intro", text: `Impossible de charger les données de la démo (${err.message}).` }));
  });
