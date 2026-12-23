// Démo en relecture : vues précalculées par scripts/build_demo.py (assets/demo.json + planches WebP).
"use strict";

const NF = new Intl.NumberFormat("fr-FR");
const pct = (x, digits = 1) =>
  new Intl.NumberFormat("fr-FR", { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits }).format(x);
const compact = (n) =>
  n >= 1e6 ? `${new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 }).format(n / 1e6)} M` : n >= 1e3 ? `${Math.round(n / 1e3)} k` : NF.format(n);
const BLUE_RAMP = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const SERIES = { ptv3: "#2370cd", pn2: "#a9b6c4" };
const MODE_LABELS = { ptv3: "Point Transformer V3", pn2: "PointNet++", errors: "Erreurs de PTv3" };
const LEFT = {
  truth: ["Vérité terrain", "annotation du jeu de données"],
  refl: ["Relevé brut", "intensité du retour laser, sans annotation"],
};
const FRAME_MS = 135;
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

const zoneLabel = (b) => `${b.city} · zone ${b.number}`;

/* ── Visionneuse ────────────────────────────────────── */
function createViewer(demo) {
  const { frames, columns, frame_size: [fw, fh] } = demo;
  const classes = demo.classes;
  const canvases = { left: $("#canvas-left"), right: $("#canvas-right") };
  for (const c of Object.values(canvases)) Object.assign(c, { width: fw, height: fh });
  const ctx = { left: canvases.left.getContext("2d"), right: canvases.right.getContext("2d") };
  const loaders = document.querySelectorAll(".viewer .loading");
  const viewer = $("#viewer");
  const angle = $("#angle");
  const angleValue = $("#angle-value");
  const playButton = $("#play");
  const modeGroup = $("#right-modes");
  const cache = new Map();
  const loaded = new Map();
  const state = { block: 0, mode: "ptv3", frame: 0, playing: !reduceMotion };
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
  async function ensure(b) {
    await Promise.all([b.left, ...b.right].map((m) => atlas(b.id, m).then((img) => loaded.set(`${b.id}-${m}`, img))));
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
    const b = demo.blocks[state.block];
    const ok = drawOne("left", b.left) & drawOne("right", state.mode);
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

  const errorKey = el("div", { class: "error-key" }, [
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.correct } }), " point juste"]),
    el("span", {}, [el("i", { class: "swatch", style: { background: demo.colors.wrong } }), " point mal classé (grossi et dessiné devant)"]),
  ]);
  canvases.right.parentElement.append(errorKey);
  function setMode(mode) {
    state.mode = mode;
    modeGroup.querySelectorAll("button").forEach((btn) => btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode)));
    errorKey.hidden = mode !== "errors";
    updateLabels();
    draw();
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
    setMode(state.mode);
  }

  const picker = $("#block-picker");
  const perCity = {};
  for (const b of demo.blocks) if (b.unseen) b.number = perCity[b.city] = (perCity[b.city] || 0) + 1;
  const tabs = demo.blocks.map((b, i) => {
    const score = b.unseen
      ? "ville jamais vue, sans vérité terrain"
      : `points justes : PTv3 ${pct(b.models.ptv3.accuracy, 0)}, PointNet++ ${pct(b.models.pn2.accuracy, 0)}`;
    const tab = el("button", { type: "button", role: "tab", class: "block-tab", "aria-controls": "viewer", "aria-selected": "false", tabindex: "-1" }, [
      el("img", { src: `assets/blocks/${b.id}-thumb.webp`, alt: "", width: "320", height: "240", loading: "lazy" }),
      el("span", { class: "tab-name", text: zoneLabel(b) }),
      el("span", { class: "tab-score", text: score }),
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
    const [title, hint] = LEFT[b.left];
    $("#left-title").textContent = title;
    $("#left-hint").textContent = hint;
    canvases.left.setAttribute(
      "aria-label",
      b.left === "truth" ? `Vérité terrain, ${zoneLabel(b)}. ${describe(b.truth_counts, b.points)}` : `Relevé brut, ${zoneLabel(b)}, en niveaux de gris.`,
    );
    const m = b.models[state.mode];
    canvases.right.setAttribute(
      "aria-label",
      state.mode === "errors"
        ? `Erreurs de Point Transformer V3, ${zoneLabel(b)} : ${pct(1 - b.models.ptv3.accuracy)} des points mal classés, en rouge.`
        : `Prédiction ${MODE_LABELS[state.mode]}, ${zoneLabel(b)}. ${describe(m.pred_counts, b.points)}`,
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
  function renderInfo(b) {
    $("#block-title").textContent = `${zoneLabel(b)} — ${NF.format(b.points)} points`;
    $("#block-note").textContent = b.unseen
      ? "Ville absente de l'entraînement, dont les étiquettes ne sont pas publiques : la prédiction ne peut pas être notée ici. " +
        "Le modèle montré ici a appris sur les quatre rues annotées de Paris et de Lille."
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
    const shown = classes.filter((c) => Object.values(b.models).some((m) => m.pred_counts[c.index] > 0) || (b.truth_counts || [])[c.index] > 0);
    $("#block-legend").replaceChildren(...shown.map((c) => el("li", {}, [el("i", { class: "swatch", style: { background: c.color } }), c.name])));
  }
  async function selectBlock(i) {
    state.block = i;
    tabs.forEach((t, k) => {
      t.setAttribute("aria-selected", String(k === i));
      t.tabIndex = k === i ? 0 : -1;
    });
    const b = demo.blocks[i];
    renderInfo(b);
    buildModes(b);
    try {
      await ensure(b);
    } catch {
      loaders.forEach((n) => (n.textContent = "Impossible de charger les vues de cette zone."));
      return;
    }
    if (state.block === i) draw();
    ensure(demo.blocks[(i + 1) % demo.blocks.length]).catch(() => {});
  }

  setPlaying(state.playing);
  selectBlock(0);
  requestAnimationFrame(tick);
}

/* ── Résultats par rue de test ──────────────────────── */
function renderResults(demo) {
  const classes = demo.classes;
  const streets = Object.keys(demo.results);
  const group = $("#street-switch");
  const buttons = streets.map((s) => {
    const r = demo.results[s];
    const btn = el("button", { type: "button", "aria-pressed": "false", text: `${r.city} (${s})` });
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
      `Rue de ${r.city} (${street}), ${NF.format(p.points)} points, absente de l'entraînement : les deux modèles ont appris sur ` +
      `${r.train.join(", ")}. Chaque point reçoit une prédiction ; les points « non classés » sont exclus, comme dans le benchmark.`;

    const ground = support[classes.findIndex((c) => c.name === "sol")] / total;
    const tiles = [
      ["mIoU, Point Transformer V3", pct(p.mean_iou), "moyenne de l'IoU des 9 classes : l'indicateur à retenir"],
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
      const track = el("div", { class: "iou-track two", tabindex: "0", "aria-label": `${name(i)} : IoU ${pct(vals.ptv3)} pour PTv3, ${pct(vals.pn2)} pour PointNet++` });
      Object.entries(vals).forEach(([k, v], j) => {
        track.append(el("div", { class: `iou-bar s${j}`, style: { width: `${v * 100}%`, background: SERIES[k] } }));
        track.append(el("span", { class: `iou-value s${j}`, style: { left: `${v * 100}%` }, text: pct(v, 0) }));
      });
      bindTip(track, () => `<strong>${escapeHtml(name(i))}</strong><br>PTv3 : IoU ${pct(vals.ptv3)}<br>PointNet++ : IoU ${pct(vals.pn2)}<br>${NF.format(support[i])} points réels`);
      chart.append(el("div", { class: "iou-row" }, [el("div", { class: "iou-name" }, [name(i), el("br"), el("small", { text: `(${compact(support[i])} pts)` })]), track]));
    }
    chart.append(
      el("div", { class: "iou-axis", "aria-hidden": "true" }, [
        el("span"),
        el("div", { class: "iou-ticks" }, [0, 25, 50, 75, 100].map((v) => el("span", { style: { left: `${v}%` }, text: `${v} %` }))),
      ]),
    );

    const conf = p.confusion;
    const rowShare = (a, b) => conf[a][b] / Math.max(1, conf[a].reduce((x, y) => x + y, 0));
    const table = $("#matrix");
    table.setAttribute("aria-label", "Matrice de confusion de Point Transformer V3, normalisée par ligne");
    const head = el("tr", {}, [el("th", { class: "corner", scope: "col", text: "réel ↓ / prédit →" })]);
    order.forEach((j) => head.append(el("th", { scope: "col" }, [el("span", { text: name(j) })])));
    const body = el("tbody");
    for (const i of order) {
      const tr = el("tr", {}, [el("th", { scope: "row", text: name(i) })]);
      for (const j of order) {
        const share = rowShare(i, j);
        const count = conf[i][j];
        const bg = count === 0 ? "#f6f6f6" : rampColor(0.08 + 0.92 * share);
        const td = el("td", { class: i === j ? "diag" : "", style: { background: bg, color: inkOn(bg) } });
        if (share >= 0.05) td.textContent = pct(share, 0);
        bindTip(td, () => `Réel <strong>${escapeHtml(name(i))}</strong> → prédit <strong>${escapeHtml(name(j))}</strong><br>${NF.format(count)} points · ${pct(share)} des points ${escapeHtml(name(i))}`);
        tr.append(td);
      }
      body.append(tr);
    }
    table.replaceChildren(el("thead", {}, head), body);
    document.querySelector(".ramp").style.background = `linear-gradient(to right, ${BLUE_RAMP.join(", ")})`;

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
    $("#viewer").replaceChildren(el("p", { class: "section-lead", text: `Impossible de charger les données de la démo (${err.message}).` }));
  });
