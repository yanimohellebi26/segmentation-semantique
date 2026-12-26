// Vérification de bout en bout de la démo web (dossier demo/) dans Chrome headless, sans dépendance npm.
// Pilote Chrome par le protocole DevTools (Node 22+ : WebSocket et fetch globaux).
//
//   node scripts/check_demo.mjs                      # sert demo/ en local puis vérifie
//   node scripts/check_demo.mjs https://…vercel.app  # vérifie la démo déployée
//   node scripts/check_demo.mjs --screenshots=__output__  # enregistre aussi des captures
//   CHROME_PATH=/usr/bin/chromium node scripts/check_demo.mjs
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, existsSync, statSync } from "node:fs";
import { rm } from "node:fs/promises";
import { createServer } from "node:http";
import { once } from "node:events";
import { tmpdir } from "node:os";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL("..", import.meta.url)));
const DEMO = join(ROOT, "demo");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const TYPES = { ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".json": "application/json", ".webp": "image/webp", ".jpg": "image/jpeg", ".woff2": "font/woff2" };

function serveDemo() {
  const server = createServer((req, res) => {
    const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^([/\\])+/, "");
    let file = join(DEMO, path || "index.html");
    if (!file.startsWith(DEMO)) return res.writeHead(403).end();
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
    if (!existsSync(file)) return res.writeHead(404).end();
    res.writeHead(200, { "content-type": TYPES[extname(file)] || "application/octet-stream" }).end(readFileSync(file));
  });
  server.listen(0, "127.0.0.1");
  return once(server, "listening").then(() => ({ url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() }));
}

function connect(url) {
  const socket = new WebSocket(url);
  const pending = new Map();
  const listeners = [];
  let id = 0;
  socket.addEventListener("message", (event) => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) {
      const { ok, ko } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? ko(new Error(msg.error.message)) : ok(msg.result);
    } else if (msg.method) listeners.forEach((fn) => fn(msg));
  });
  return new Promise((ok, ko) => {
    socket.addEventListener("error", ko, { once: true });
    socket.addEventListener("open", () =>
      ok({
        send: (method, params = {}) =>
          new Promise((done, fail) => {
            pending.set(++id, { ok: done, ko: fail });
            socket.send(JSON.stringify({ id, method, params }));
          }),
        on: (fn) => listeners.push(fn),
        close: () => socket.close(),
      }),
    );
  });
}

async function launchChrome() {
  const profile = mkdtempSync(join(tmpdir(), "seg3d-chrome-"));
  const chrome = spawn(process.env.CHROME_PATH || "google-chrome", [
    "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
    "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank",
  ]);
  const port = await new Promise((ok, ko) => {
    let buffer = "";
    const timer = setTimeout(() => ko(new Error(`Chrome n'a pas démarré :\n${buffer}`)), 15000);
    chrome.stderr.on("data", (chunk) => {
      buffer += chunk;
      const m = buffer.match(/ws:\/\/[^:\s]+:(\d+)\/devtools\/browser/);
      if (m) {
        clearTimeout(timer);
        ok(m[1]);
      }
    });
    chrome.once("exit", (code) => ko(new Error(`Chrome s'est arrêté (${code}) :\n${buffer}`)));
  });
  const targets = await fetch(`http://127.0.0.1:${port}/json/list`).then((r) => r.json());
  const page = await connect(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  const close = async () => {
    page.close();
    chrome.kill("SIGTERM");
    await Promise.race([once(chrome, "exit"), sleep(3000)]);
    if (chrome.exitCode === null) chrome.kill("SIGKILL");
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }).catch(() => {});
  };
  return { page, close };
}

const results = [];
let lang = "fr";
function check(name, ok, detail = "") {
  results.push(ok);
  console.log(`${ok ? "ok  " : "ÉCHEC"} [${lang}] ${name}${detail ? ` — ${detail}` : ""}`);
}

const args = process.argv.slice(2);
const screenshots = args.find((a) => a.startsWith("--screenshots="))?.split("=")[1] || process.env.SCREENSHOTS;
const target = args.find((a) => !a.startsWith("--"));
const server = target ? null : await serveDemo();
const url = (target || server.url).replace(/\/?$/, "/");
// La démo existe en deux langues, qui partagent app.js : mêmes contrôles, textes attendus différents.
const PAGES = {
  fr: { path: "", locale: "fr-FR", raw: "Relevé brut", noScore: "pas de vérité terrain", unseen: "sans vérité terrain", other: "en/" },
  en: { path: "en/", locale: "en-GB", raw: "Raw scan", noScore: "no public ground truth", unseen: "no ground truth", other: "" },
};
// Restes de français dans la page anglaise : textes, infobulles et étiquettes pour lecteur d'écran.
const FRENCH = `(() => {
  const texts = [document.title];
  for (const n of document.querySelectorAll("body *")) {
    if (n.closest(".lang, script, noscript")) continue;
    for (const c of n.childNodes) if (c.nodeType === 3) texts.push(c.textContent);
    for (const a of ["aria-label", "aria-valuetext", "title", "alt"]) if (n.hasAttribute(a)) texts.push(n.getAttribute(a));
  }
  const french = /[éèêàùœ«»]|\\b(le|la|les|des|une|du|et|sur|sol|poubelle|barri|voiture|potelet|poteau|rue|classe|erreurs|justes|soit)\\b|\\d,\\d(?!\\d\\d)|\\s%/i;
  return texts.filter((t) => french.test(t.replace(/et al\\./g, ""))).map((t) => t.trim().slice(0, 60));
})()`;
const { page, close } = await launchChrome();
const errors = [];
page.on((msg) => {
  if (msg.method === "Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
  if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") errors.push(msg.params.args.map((a) => a.value ?? a.description).join(" "));
  if (msg.method === "Network.responseReceived" && msg.params.response.status >= 400) errors.push(`HTTP ${msg.params.response.status} ${msg.params.response.url}`);
});
const evaluate = async (expression) => {
  const { result, exceptionDetails } = await page.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description || exceptionDetails.text);
  return result.value;
};
const waitFor = async (expression, timeout = 15000) => {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await evaluate(expression)) return true;
    await sleep(100);
  }
  return false;
};
// Étiquettes qui sortent de l'écran ou de leur cadre (zone défilante comprise dans son cadre).
const SPILLS = `(() => {
  const out = [];
  const width = document.documentElement.clientWidth;
  const name = (n) => (n.className || n.tagName) + " « " + n.textContent.trim().slice(0, 24) + " »";
  const inside = (n, box) => {
    const a = n.getBoundingClientRect();
    return a.width === 0 || (a.left >= box.left - 1 && a.right <= box.right + 1);
  };
  const page = { left: 0, right: width };
  const scrolls = ".zones, .matrix-scroll, .table-scroll, .code, .tooltip, .skip, .handle";
  for (const n of document.querySelectorAll("body *")) if (!n.closest(scrolls) && !inside(n, page)) out.push(name(n));
  for (const [items, frame] of [[".iou-values span, .iou-ticks span, .iou-name", "#iou-chart"], [".cartouche dd, .cartouche dt", ".cartouche"], [".modes button", ".modes"]])
    for (const n of document.querySelectorAll(items)) if (!inside(n, n.closest(frame).getBoundingClientRect())) out.push(name(n));
  for (const n of document.querySelectorAll(".iou-values span, .seg-part, .zone b, .zone span, .modes button, .cartouche dd, .matrix td, .tile-value")) if (n.scrollWidth > n.clientWidth + 1 && n.clientWidth) out.push("coupé : " + name(n));
  return out;
})()`;
// Part de la vue (canevas) visible dans le premier écran, sans défiler.
const VISIBLE = `(() => {
  const r = document.getElementById("frame").getBoundingClientRect();
  return Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0)) / r.height;
})()`;
// Part des pixels non blancs d'un canevas, et part des pixels « rouge erreur ».
const PIXELS = (id) => `(() => {
  const c = document.getElementById(${JSON.stringify(id)});
  const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
  let ink = 0, red = 0;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] === 0) continue;
    if (d[i] < 240 || d[i + 1] < 240 || d[i + 2] < 240) ink++;
    if (d[i] > 180 && d[i + 1] < 110 && d[i + 2] < 110) red++;
  }
  return { ink: ink / (d.length / 4), red: red / (d.length / 4) };
})()`;
const shot = async (name) => {
  if (!screenshots) return;
  const { data } = await page.send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
  writeFileSync(join(screenshots, name), Buffer.from(data, "base64"));
};

try {
  await page.send("Page.enable");
  await page.send("Runtime.enable");
  await page.send("Network.enable");
  await page.send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  await page.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  for (const [code, want] of Object.entries(PAGES)) {
    lang = code;
    await page.send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
    await page.send("Page.navigate", { url: url + want.path });
    await waitFor(`document.readyState === "complete" && document.documentElement.lang === "${lang}"`);

    // Les valeurs attendues sont relues dans demo.json : le script vaut pour toute régénération de la démo.
    const demo = JSON.parse(await (await fetch(new URL("assets/demo.json", url))).text());
    const pct = (x) => new Intl.NumberFormat(want.locale, { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(x);
    const nf1 = new Intl.NumberFormat(want.locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    const withSd = (m, key) => `${pct(m[key])} ± ${nf1.format(m.sd[key] * 100)}`;
    const streets = Object.keys(demo.results);
    const n = demo.classes.length;

    check(`${demo.blocks.length} onglets de zones`, await waitFor(`document.querySelectorAll('.zone').length === ${demo.blocks.length}`));
    check("vues de la première zone chargées", await waitFor("document.getElementById('viewer').getAttribute('aria-busy') === 'false'"));
    const first = await evaluate(PIXELS("canvas-left"));
    check("vue de gauche dessinée", first.ink > 0.01, `${(first.ink * 100).toFixed(1)} % de pixels non blancs`);
    const b0 = demo.blocks[0];
    check("vue de droite dessinée", (await evaluate(PIXELS("canvas-right"))).ink > 0.01);
    check("titre de la première zone", (await evaluate("document.getElementById('block-title').textContent")).startsWith(b0.city));
    check("un bouton par vue de droite", (await evaluate("document.querySelectorAll('#right-modes button').length")) === b0.right.length);

    const ready = () => waitFor("document.getElementById('viewer').getAttribute('aria-busy') === 'false'");
    const split = () => evaluate("Number(document.getElementById('handle').getAttribute('aria-valuenow'))");
    check("ligne de comparaison au milieu", (await split()) === 50);
    const grip = await evaluate("(() => { const r = document.querySelector('.grip').getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2, w: document.getElementById('frame').clientWidth }; })()");
    const mouse = (type, x) => page.send("Input.dispatchMouseEvent", { type, x, y: grip.y, button: "left", buttons: type === "mouseReleased" ? 0 : 1, clickCount: 1 });
    await mouse("mousePressed", grip.x);
    await mouse("mouseMoved", grip.x + grip.w / 4);
    await mouse("mouseReleased", grip.x + grip.w / 4);
    check("tirer la ligne la déplace", Math.abs((await split()) - 75) <= 1, `${await split()} %`);
    check("tirer la ligne ne fait pas tourner la zone", (await evaluate("document.getElementById('angle-value').textContent")) === "0°");
    await evaluate("document.getElementById('handle').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }))");
    check("ligne au clavier", Math.abs((await split()) - 73) <= 1, `${await split()} %`);

    await evaluate("document.querySelector('[data-mode=errors]').click()");
    await ready();
    const red = await evaluate(PIXELS("canvas-right"));
    check("mode erreurs : points rouges", red.red > 0.002, `${(red.red * 100).toFixed(1)} % de pixels rouges`);
    check("légende des erreurs visible", await evaluate("!document.querySelector('.error-key').hidden"));
    await evaluate("document.querySelector('[data-mode=pn2]').click()");
    await ready();
    check("vue PointNet++ dessinée", (await evaluate(PIXELS("canvas-right"))).ink > 0.01);

    check("cartouche : mIoU de PointNet++", (await evaluate("document.querySelector('.cartouche .main dd').textContent")) === withSd(demo.results[b0.street].models.pn2, "mean_iou"));

    await evaluate(`const a = document.getElementById('angle'); a.value = '${demo.frames / 2}'; a.dispatchEvent(new Event('input'))`);
    check("curseur d'angle → 180°", (await evaluate("document.getElementById('angle-value').textContent")) === "180°");

    const unseen = demo.blocks.findIndex((b) => b.unseen);
    if (unseen >= 0) {
      await evaluate(`document.querySelectorAll('.zone')[${unseen}].click()`);
      await ready();
      check("ville jamais vue : relevé brut à gauche", (await evaluate("document.getElementById('left-title').textContent")) === want.raw);
      check("ville jamais vue : aucun score", (await evaluate("document.getElementById('cartouche').textContent")).includes(want.noScore) && !/%/.test(await evaluate("document.getElementById('cartouche').textContent")));
      const marked = await evaluate(`[...document.querySelectorAll('.zone')].filter(n => n.textContent.includes("${want.unseen}")).length`);
      check("zones sans vérité terrain signalées dans la bande", marked === demo.blocks.filter((b) => b.unseen).length, `${marked}`);
      check("ville jamais vue : une seule vue à droite", (await evaluate("document.querySelectorAll('#right-modes button').length")) === 1);
    }

    for (const [k, street] of streets.entries()) {
      await evaluate(`document.querySelectorAll('#street-switch button')[${k}].click()`);
      const r = demo.results[street].models;
      const tiles = await evaluate("[...document.querySelectorAll('.tile-value')].map(n => n.textContent)");
      const expected = [withSd(r.ptv3, "mean_iou"), withSd(r.pn2, "mean_iou"), withSd(r.ptv3, "overall_accuracy")];
      check(`tuiles de ${street}`, JSON.stringify(tiles) === JSON.stringify(expected), `${tiles.join(" | ")} (attendu ${expected.join(" | ")})`);
    }
    check(`IoU : ${n} classes`, (await evaluate("document.querySelectorAll('.iou-track').length")) === n);
    check(`matrice ${n} × ${n}`, (await evaluate("document.querySelectorAll('#matrix tbody td').length")) === n * n);
    check(`tableau des ${n} classes`, (await evaluate("document.querySelectorAll('#class-table tbody tr').length")) === n);
    check("lecture honnête : 5 points", (await evaluate("document.querySelectorAll('#honest-list li').length")) === 5);
    const link = await evaluate("document.querySelector('.lang').href");
    check("lien vers l'autre langue", link === new URL(want.other, url).href, link);
    if (lang === "en") {
      const left = [];
      for (const k of [0, unseen]) {
        await evaluate(`document.querySelectorAll('.zone')[${k}].click()`);
        await ready();
        await evaluate("document.querySelector('.seg-part').dispatchEvent(new PointerEvent('pointerenter'))");
        left.push(...(await evaluate(FRENCH)));
      }
      for (const sel of [".iou-track", "#matrix td"]) {
        await evaluate(`document.querySelector('${sel}').dispatchEvent(new PointerEvent('pointerenter'))`);
        left.push(...(await evaluate(FRENCH)));
      }
      await evaluate("document.getElementById('tooltip').hidden = true");
      check("aucun reste de français", left.length === 0, [...new Set(left)].slice(0, 6).join(" ; "));
    }
    await shot(`demo-${lang}-desktop.png`);

    for (const [width, height] of [[1440, 900], [1280, 720], [768, 1024], [390, 844]]) {
      await page.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
      await sleep(300);
      const overflow = await evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth");
      check(`${width} px : pas de défilement horizontal`, overflow <= 0, `${overflow} px`);
      for (const [k, street] of streets.entries()) {
        await evaluate(`document.querySelectorAll('#street-switch button')[${k}].click()`);
        const spills = await evaluate(SPILLS);
        check(`${width} px, ${street} : aucune étiquette hors de son cadre`, spills.length === 0, spills.slice(0, 5).join(" ; "));
      }
      await evaluate("window.scrollTo({ top: 0, behavior: 'instant' })");
      const visible = await evaluate(VISIBLE);
      check(`${width} × ${height} : la vue tient dans le premier écran`, visible > 0.99, `${Math.round(visible * 100)} %`);
      const out = await evaluate("(() => { const s = document.getElementById('viewer').getBoundingClientRect(); return [...document.querySelectorAll('.margin *')].filter(n => n.getBoundingClientRect().bottom > s.bottom + 1).map(n => n.className || n.tagName); })()");
      check(`${width} × ${height} : les marges tiennent dans la planche`, out.length === 0, out.slice(0, 4).join(", "));
      if (width === 390) await shot(`demo-${lang}-mobile.png`);
    }
  }

  check("aucune erreur JavaScript ni ressource manquante", errors.length === 0, errors.join(" ; "));
} catch (error) {
  check("exécution", false, error.message);
} finally {
  await close();
  server?.close();
}
const failed = results.filter((ok) => !ok).length;
console.log(failed ? `${failed} vérification(s) en échec sur ${results.length}` : `${results.length} vérifications sur ${results.length} passent`);
process.exit(failed ? 1 : 0);
