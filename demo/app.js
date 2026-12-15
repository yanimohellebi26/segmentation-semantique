// Démo en relecture : vues précalculées par scripts/build_demo.py (assets/demo.json + planches WebP).
"use strict";

const NF = new Intl.NumberFormat("fr-FR");
const pct = (x, digits = 1) =>
  new Intl.NumberFormat("fr-FR", { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits }).format(x);
const compact = (n) =>
  n >= 1e6 ? `${new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 2 }).format(n / 1e6)} M` : n >= 1e3 ? `${Math.round(n / 1e3)} k` : NF.format(n);
const CITY = { lille1: "Lille", lille2: "Lille", paris: "Paris" };
const BLUE_RAMP = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const FRAME_MS = 90;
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
// Texte posé sur un aplat : blanc ou quasi-noir, celui qui contraste le plus.
function inkOn(hex) {
  const l = luminance(hex);
  return (1.05) / (l + 0.05) >= (l + 0.05) / (luminance("#0b0b0b") + 0.05) ? "#ffffff" : "#0b0b0b";
}
function rampColor(t) {
  const x = Math.min(1, Math.max(0, t)) * (BLUE_RAMP.length - 1);
  const i = Math.min(BLUE_RAMP.length - 2, Math.floor(x));
  const a = hexToRgb(BLUE_RAMP[i]);
  const b = hexToRgb(BLUE_RAMP[i + 1]);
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

/* ── Visionneuse ────────────────────────────────────── */
function createViewer(demo) {
  const { frames, columns, frame_size: [fw, fh] } = demo;
  const classes = demo.classes;
  const canvases = { left: $("#canvas-truth"), right: $("#canvas-right") };
  const ctx = { left: canvases.left.getContext("2d"), right: canvases.right.getContext("2d") };
  const loaders = document.querySelectorAll(".viewer .loading");
  const viewer = $("#viewer");
  const angle = $("#angle");
  const angleValue = $("#angle-value");
  const playButton = $("#play");
  const cache = new Map();
  const state = { block: 0, mode: "pred", frame: 0, playing: !reduceMotion };

  angle.max = String(frames - 1);

  function atlas(blockId, mode) {
    const key = `${blockId}-${mode}`;
    if (!cache.has(key)) {
      cache.set(
        key,
        new Promise((resolve, reject) => {
          const img = new Image();
          img.decoding = "async";
          img.onload = () => resolve(img);
          img.onerror = reject;
          img.src = `assets/blocks/${key}.webp`;
        }),
      );
    }
    return cache.get(key);
  }
  const loaded = new Map();
  async function ensure(blockId) {
    const pending = ["truth", "pred", "errors"].map((m) =>
      atlas(blockId, m).then((img) => loaded.set(`${blockId}-${m}`, img)),
    );
    await Promise.all(pending);
  }

  function drawOne(side, mode) {
    const img = loaded.get(`${demo.blocks[state.block].id}-${mode}`);
    if (!img) return false;
    const c = state.frame % columns;
    const r = Math.floor(state.frame / columns);
    ctx[side].drawImage(img, c * fw, r * fh, fw, fh, 0, 0, fw, fh);
    return true;
  }
  function draw() {
    const ok = drawOne("left", "truth") & drawOne("right", state.mode);
    loaders.forEach((n) => (n.hidden = !!ok));
    viewer.setAttribute("aria-busy", ok ? "false" : "true");
    angle.value = String(state.frame);
    angleValue.textContent = `${Math.round((state.frame * 360) / frames)}°`;
  }

  function setFrame(f) {
    state.frame = ((f % frames) + frames) % frames;
    draw();
  }
  function setPlaying(on) {
    state.playing = on;
    playButton.textContent = on ? "Pause" : "Tourner";
    playButton.setAttribute("aria-pressed", String(on));
  }

  let last = 0;
  function tick(t) {
    if (state.playing && t - last >= FRAME_MS) {
      last = t;
      setFrame(state.frame + 1);
    }
    requestAnimationFrame(tick);
  }

  // Glisser sur une vue : un tour complet pour un peu plus d'une largeur de vue.
  for (const canvas of Object.values(canvases)) {
    let start = null;
    canvas.addEventListener("pointerdown", (e) => {
      start = { x: e.clientX, frame: state.frame, step: (canvas.clientWidth * 1.2) / frames };
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add("dragging");
      setPlaying(false);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (start) setFrame(start.frame + Math.round(-(e.clientX - start.x) / start.step));
    });
    const end = () => {
      start = null;
      canvas.classList.remove("dragging");
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }
  angle.addEventListener("input", () => {
    setPlaying(false);
    setFrame(Number(angle.value));
  });
  playButton.addEventListener("click", () => setPlaying(!state.playing));

  // Prédiction / erreurs
  const modeButtons = document.querySelectorAll(".segmented button");
  const errorKey = el("div", { class: "error-key" }, [
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.correct } }), " point juste"]),
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.wrong } }), " point mal classé"]),
  ]);
  canvases.right.parentElement.append(errorKey);
  function setMode(mode) {
    state.mode = mode;
    modeButtons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    errorKey.hidden = mode !== "errors";
    updateLabels();
    draw();
  }
  modeButtons.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

  // Onglets des blocs
  const picker = $("#block-picker");
  const tabs = demo.blocks.map((b, i) => {
    const tab = el("button", { type: "button", role: "tab", class: "block-tab", "aria-controls": "viewer", "aria-selected": "false", tabindex: "-1" }, [
      el("img", { src: `assets/blocks/${b.id}-thumb.webp`, alt: "", width: "320", height: "240", loading: "lazy" }),
      el("span", { class: "tab-name", text: `${CITY[b.city] || b.city} · bloc ${b.number}` }),
      el("span", { class: "tab-score", text: `${pct(b.accuracy, 0)} de points justes` }),
    ]);
    tab.addEventListener("click", () => selectBlock(i));
    tab.addEventListener("keydown", (e) => {
      const delta = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!delta) return;
      e.preventDefault();
      const next = (i + delta + tabs.length) % tabs.length;
      tabs[next].focus();
      selectBlock(next);
    });
    picker.append(tab);
    return tab;
  });

  function blockLabel(b) {
    return `${CITY[b.city] || b.city} · bloc ${b.number}`;
  }
  function updateLabels() {
    const b = demo.blocks[state.block];
    canvases.left.setAttribute("aria-label", `Vérité terrain, ${blockLabel(b)}. ${describe(b.truth_counts, b.points)}`);
    canvases.right.setAttribute(
      "aria-label",
      state.mode === "pred"
        ? `Prédiction PointNet++, ${blockLabel(b)}. ${describe(b.pred_counts, b.points)}`
        : `Erreurs, ${blockLabel(b)} : ${pct(1 - b.accuracy)} des points mal classés, en rouge.`,
    );
  }
  function describe(counts, total) {
    return counts
      .map((n, i) => [n, i])
      .filter(([n]) => n > 0)
      .sort((a, b) => b[0] - a[0])
      .map(([n, i]) => `${classes[i].name} ${pct(n / total, 0)}`)
      .join(", ");
  }

  function renderInfo(b) {
    $("#block-title").textContent = `${blockLabel(b)} — ${NF.format(b.points)} points`;
    $("#block-note").textContent = b.note;
    const parts = [`${pct(b.accuracy)} de points justes`];
    if (b.main_error) {
      const e = b.main_error;
      parts.push(`erreur la plus fréquente : ${classes[e.truth].name} prédit ${classes[e.pred].name} (${NF.format(e.points)} points)`);
    }
    $("#block-stats").textContent = parts.join(" · ");
    segBar($("#bar-truth"), b.truth_counts, b.points, "réels");
    segBar($("#bar-pred"), b.pred_counts, b.points, "prédits");
    const legend = $("#block-legend");
    legend.replaceChildren(
      ...classes
        .filter((c) => b.truth_counts[c.index] > 0 || b.pred_counts[c.index] > 0)
        .map((c) => el("li", {}, [el("i", { class: "swatch", style: { background: c.color } }), c.name])),
    );
  }
  function segBar(container, counts, total, word) {
    container.replaceChildren();
    container.setAttribute("role", "img");
    container.setAttribute("aria-label", `Points ${word} : ${describe(counts, total)}`);
    counts.forEach((n, i) => {
      if (!n) return;
      const share = n / total;
      const c = classes[i];
      const part = el("div", { class: "seg-part", style: { flex: `${n} 1 0`, background: c.color, color: inkOn(c.color) } });
      if (share >= 0.12) part.textContent = pct(share, 0);
      bindTip(part, () => `<strong>${escapeHtml(c.name)}</strong><br>${NF.format(n)} points ${word} · ${pct(share)}`);
      container.append(part);
    });
  }

  async function selectBlock(i) {
    state.block = i;
    tabs.forEach((t, k) => {
      t.setAttribute("aria-selected", String(k === i));
      t.tabIndex = k === i ? 0 : -1;
    });
    const b = demo.blocks[i];
    renderInfo(b);
    updateLabels();
    draw();
    try {
      await ensure(b.id);
    } catch {
      loaders.forEach((n) => (n.textContent = "Impossible de charger les vues de ce bloc."));
      return;
    }
    if (state.block === i) draw();
    // Précharge le bloc suivant pendant que l'utilisateur regarde celui-ci.
    const next = demo.blocks[(i + 1) % demo.blocks.length];
    ensure(next.id).catch(() => {});
  }

  setPlaying(state.playing);
  setMode("pred");
  selectBlock(0);
  requestAnimationFrame(tick);
}

/* ── Résultats globaux ──────────────────────────────── */
function renderResults(demo) {
  const m = demo.metrics;
  const classes = demo.classes;
  const present = m.per_class.filter((c) => c.support > 0);
  const name = (i) => classes[i].name;
  const rowShare = (r, c) => {
    const row = m.confusion_matrix[r];
    return row[c] / row.reduce((a, b) => a + b, 0);
  };
  const majority = name(m.majority_baseline.class);

  $("#results-lead").textContent =
    `Modèle ${m.checkpoint} évalué sur les ${m.num_blocks} blocs de test, soit ${NF.format(m.num_points)} points : ` +
    "chaque point reçoit une prédiction.";

  const tiles = [
    ["Précision globale", pct(m.overall_accuracy), "part des points bien classés"],
    [`mIoU (${m.classes_present} classes présentes)`, pct(m.mean_iou), "moyenne de l'IoU par classe : l'indicateur à retenir"],
    [`Tout prédire « ${majority} »`, pct(m.majority_baseline.accuracy), "précision globale d'un modèle qui ne dirait que la classe majoritaire"],
  ];
  $("#tiles").replaceChildren(
    ...tiles.map(([label, value, note]) =>
      el("div", { class: "tile" }, [
        el("div", { class: "tile-label", text: label }),
        el("div", { class: "tile-value", text: value }),
        el("div", { class: "tile-note", text: note }),
      ]),
    ),
  );

  // IoU par classe, une seule série : pas de légende.
  const chart = $("#iou-chart");
  const sorted = [...present].sort((a, b) => b.iou - a.iou);
  for (const c of sorted) {
    const track = el("div", { class: "iou-track", tabindex: "0", "aria-label": `${c.name} : IoU ${pct(c.iou)}, rappel ${pct(c.recall)}` }, [
      el("div", { class: "iou-bar", style: { width: `${c.iou * 100}%` } }),
      el("span", { class: "iou-value", style: { left: `${c.iou * 100}%` }, text: pct(c.iou, 0) }),
    ]);
    bindTip(
      track,
      () =>
        `<strong>${escapeHtml(c.name)}</strong><br>IoU ${pct(c.iou)} · rappel ${pct(c.recall)}<br>` +
        `${NF.format(c.support)} points réels · ${NF.format(c.predicted)} prédits`,
    );
    chart.append(
      el("div", { class: "iou-row" }, [
        el("div", { class: "iou-name" }, [c.name, el("br"), el("small", { text: `(${compact(c.support)} pts)` })]),
        track,
      ]),
    );
  }
  chart.append(
    el("div", { class: "iou-axis", "aria-hidden": "true" }, [
      el("span"),
      el("div", { class: "iou-ticks" }, [0, 25, 50, 75, 100].map((v) => el("span", { style: { left: `${v}%` }, text: `${v} %` }))),
    ]),
  );

  // Matrice de confusion normalisée par ligne, classes triées par nombre de points.
  const order = [...present].sort((a, b) => b.support - a.support).map((c) => c.index);
  const table = $("#matrix");
  table.setAttribute("aria-label", "Matrice de confusion normalisée par ligne (classe réelle en ligne, classe prédite en colonne)");
  const head = el("tr", {}, [el("th", { class: "corner", scope: "col", text: "réel ↓ / prédit →" })]);
  order.forEach((j) => head.append(el("th", { scope: "col" }, [el("span", { text: name(j) })])));
  const body = el("tbody");
  for (const i of order) {
    const tr = el("tr", {}, [el("th", { scope: "row", text: name(i) })]);
    for (const j of order) {
      const share = rowShare(i, j);
      const count = m.confusion_matrix[i][j];
      const bg = count === 0 ? "#f6f6f6" : rampColor(0.08 + 0.92 * share);
      const td = el("td", { class: i === j ? "diag" : "", style: { background: bg, color: inkOn(bg) } });
      if (share >= 0.05) td.textContent = pct(share, 0);
      bindTip(
        td,
        () =>
          `Réel <strong>${escapeHtml(name(i))}</strong> → prédit <strong>${escapeHtml(name(j))}</strong><br>` +
          `${NF.format(count)} points · ${pct(share)} des points ${escapeHtml(name(i))}`,
      );
      tr.append(td);
    }
    body.append(tr);
  }
  table.replaceChildren(el("thead", {}, head), body);
  document.querySelector(".ramp").style.background = `linear-gradient(to right, ${BLUE_RAMP.join(", ")})`;

  // Tableau complet (toutes les classes, y compris celles absentes du test).
  const rows = m.per_class.map((c) =>
    el("tr", {}, [
      el("td", { text: c.name }),
      el("td", { text: NF.format(c.support) }),
      el("td", { text: NF.format(c.predicted) }),
      el("td", { text: c.support ? pct(c.iou) : "—" }),
      el("td", { text: c.support ? pct(c.recall) : "—" }),
    ]),
  );
  $("#class-table").replaceChildren(
    el("thead", {}, el("tr", {}, ["Classe", "Points réels", "Points prédits", "IoU", "Rappel"].map((t) => el("th", { scope: "col", text: t })))),
    el("tbody", {}, rows),
  );

  // Lecture honnête : chiffres calculés à partir du rapport.
  const byName = Object.fromEntries(classes.map((c) => [c.name, c.index]));
  const predictedClasses = m.per_class.filter((c) => c.predicted > 0).map((c) => c.name);
  const items = [
    `<strong>Le modèle est dominé par la classe majoritaire.</strong> La classe « ${escapeHtml(majority)} » fait ${pct(m.majority_baseline.accuracy)} des points de test : ` +
      `la prédire partout donnerait déjà ${pct(m.majority_baseline.accuracy)} de précision globale. Les ${pct(m.overall_accuracy)} obtenus ne valent guère mieux ; ` +
      `le mIoU (${pct(m.mean_iou)}) est l'indicateur à retenir.`,
    `<strong>Seules ${predictedClasses.length} classes sont prédites au moins une fois</strong> (${predictedClasses.map(escapeHtml).join(", ")}). ` +
      `${pct(rowShare(byName["bâtiment"], byName["arbre"]))} des points de bâtiment sont classés « arbre », ` +
      `comme ${pct(rowShare(byName["piéton"], byName["arbre"]), 0)} des points de piéton.`,
    "<strong>Les blocs de test viennent des mêmes scènes que l'entraînement</strong> : le découpage est aléatoire par blocs, " +
      "des blocs voisins peuvent se retrouver de part et d'autre. Sur une ville jamais vue, le score serait probablement plus bas.",
    "<strong>Pistes :</strong> pondérer la perte par l'inverse de la fréquence des classes, ajouter l'intensité et la hauteur absolue " +
      "aux seules coordonnées XYZ, découper par zones géographiques plutôt que par blocs aléatoires.",
  ];
  $("#honest-list").replaceChildren(
    ...items.map((html) => {
      const li = el("li");
      li.innerHTML = html;
      return li;
    }),
  );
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
    $("#viewer").replaceChildren(el("p", { class: "section-lead", text: `Impossible de charger les données de la démo (${err.message}).` }));
  });
