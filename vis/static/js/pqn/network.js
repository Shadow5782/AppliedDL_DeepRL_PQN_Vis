// The Q-network diagram above the stages:  [s] -> Q-Network -> [Q]  (+ [Q_a] -> MSE Loss -> [L] and the update
// arrow back into the network during training).
import { Scene } from "../scene.js";
import { Clock, svg } from "../common.js";
import { lab } from "./tips.js";

const NET_W = 210, NET_H = 138, BOX_W = 52, BOX_H = 36, MSE_W = 132, MSE_H = 48;

function netSvg(sub) {
  const w = NET_W, h = NET_H, t = h * 0.27;
  let ports = "";
  for (let i = 0; i < 4; i++) ports += `<rect x="1" y="${(h * (i + 1)) / 5 - 7}" width="13" height="14" rx="2.5" fill="#fff" stroke="#1c2333" stroke-width="1.6"/>`;
  for (let j = 0; j < 2; j++) ports += `<rect x="${w - 14}" y="${t + ((h - 2 * t) * (j + 1)) / 3 - 7}" width="13" height="14" rx="2.5" fill="#fff" stroke="#1c2333" stroke-width="1.6"/>`;
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
    <defs><linearGradient id="netgrad" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#27304a"/><stop offset="1" stop-color="#4a5684"/></linearGradient></defs>
    <polygon points="14,1 ${w - 14},${t} ${w - 14},${h - t} 14,${h - 1}" fill="url(#netgrad)" stroke="#1c2333" stroke-width="2" stroke-linejoin="round"/>
    ${ports}
    <text x="${w / 2 - 4}" y="${h / 2 + 1}" text-anchor="middle" class="net-title">Q-Network</text>
    <text x="${w / 2 - 4}" y="${h / 2 + 19}" text-anchor="middle" class="net-sub">${sub}</text>
  </svg>`;
}

export class Network {
  constructor(root, meta) {
    this.root = root;
    this.scene = new Scene(root);
    this.mode = "basic";
    const marker = svg("marker", { id: "arrow-dark", viewBox: "0 0 10 10", refX: "8", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" }, this.scene.defs);
    svg("path", { d: "M0,0 L10,5 L0,10 z", fill: "#2b3245" }, marker);
    const sub = `MLP ${meta.num_layers}×${meta.hidden_size} · ${meta.use_layernorm ? "LayerNorm · " : ""}${meta.activations}`;
    this.netHtml = netSvg(sub);
    this.layout(true);
    new ResizeObserver(() => this.layout(true)).observe(root);
  }

  el(id) { return this.scene.elOf(id); }

  positions() {
    const W = this.root.clientWidth || 1200;
    const cy = 34 + NET_H / 2;
    const seq = this.mode === "train"
      ? [["s", BOX_W, 36], ["net", NET_W, 34], ["q", BOX_W, 46], ["qa", BOX_W, 46], ["mse", MSE_W, 46], ["L", BOX_W, 0]]
      : [["s", BOX_W, 36], ["net", NET_W, 36], ["q", BOX_W, 0]];
    const total = seq.reduce((a, [, w, g]) => a + w + g, 0);
    let x = Math.max(this.mode === "train" ? 300 : 260, W * 0.52 - total / 2);
    const pos = {};
    for (const [id, w, gap] of seq) {
      const h = id === "net" ? NET_H : id === "mse" ? MSE_H : BOX_H;
      pos[id] = { x, y: cy - h / 2, w, h };
      x += w + gap;
    }
    return pos;
  }

  layout(instant = false) {
    const p = this.positions();
    const dur = instant ? 0 : undefined;
    const S = this.scene;
    S.node("net", { ...p.net, cls: "net", html: this.netHtml, dur, appear: "none" });
    if (!S.has("s")) S.node("s", { ...p.s, cls: "box k-s empty", html: lab("s"), dur, appear: "none" });
    else S.node("s", { ...p.s, dur });
    if (!S.has("q")) S.node("q", { ...p.q, cls: "box k-q empty", html: lab("Q"), dur, appear: "none" });
    else S.node("q", { ...p.q, dur });
    for (let i = 0; i < 4; i++) S.link(`in${i}`, "s", "r", "net", (c) => [c.x + 2, c.y + (c.h * (i + 1)) / 5], { route: "hcurve", cls: "soft", draw: false });
    const t = NET_H * 0.27;
    for (let j = 0; j < 2; j++) S.link(`out${j}`, "net", (c) => [c.x + c.w - 2, c.y + t + ((c.h - 2 * t) * (j + 1)) / 3], "q", "l", { route: "hcurve", cls: "soft", draw: false });

    if (this.mode === "train") {
      const fresh = !S.has("mse");
      const o = (id, extra) => S.node(id, { ...p[id], dur, ...(fresh ? { from: { x: p[id].x - 40, opacity: 0 } } : {}), ...extra });
      o("qa", S.has("qa") ? {} : { cls: "box k-q empty", html: lab("Q", "a") });
      o("mse", S.has("mse") ? {} : { cls: "box k-dark mse", html: "MSE Loss" });
      o("L", S.has("L") ? {} : { cls: "box k-R empty", html: lab("L") });
      const ty = 10;
      S.node("upd", { x: p.net.x + p.net.w + 20, y: ty + 4, w: 150, h: 18, cls: "update-tag", html: "", dur });
      S.link("q-qa", "q", "r", "qa", "l", { cls: "", delay: 200 });
      S.link("qa-mse", "qa", "r", "mse", "l", { delay: 300 });
      S.link("mse-L", "mse", "r", "L", "l", { delay: 400 });
      S.link("feedback", "L", "t", "net", (c) => [c.x + c.w * 0.62, c.y + c.h * 0.17], {
        cls: "feedback", delay: 450, dur: 700,
        route: (a, b) => [a, [a[0], ty], [b[0], ty], [b[0], b[1] - 3]],
      });
      S.links.get("feedback").path.setAttribute("marker-end", "url(#arrow-dark)");
    } else {
      for (const id of ["qa", "mse", "L", "upd"]) S.remove(id);
    }
  }

  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    this.layout();
  }

  /** Set the label / tooltip of one of the boxes (s, q, qa, L). html = null resets the box to its empty state. */
  set(id, html, tip, cls) {
    const base = { s: "k-s", q: "k-q", qa: "k-q", L: "k-R" }[id];
    const empty = { s: lab("s"), q: lab("Q"), qa: lab("Q", "a"), L: lab("L") }[id];
    if (!this.scene.has(id)) return;
    if (html === null) {
      this.scene.node(id, { html: empty, cls: `box ${base} empty`, tip: () => null });
    } else {
      this.scene.node(id, { html, cls: `box ${base} ${cls || ""}`, tip });
      this.scene.flash(id);
    }
  }

  highlight(ids) {
    for (const id of ["s", "q", "qa", "L"]) {
      const e = this.el(id);
      if (e) e.classList.toggle("hl", ids.includes(id));
    }
    const e = this.el("mse");
    if (e) e.classList.toggle("hl", ids.includes("mse"));
  }

  linkStyle(id, cls) { this.scene.linkClass(id, cls); }

  reset() {
    for (const id of ["s", "q", "qa", "L"]) this.set(id, null);
    this.highlight([]);
    this.linkStyle("q-qa", "");
    this.linkStyle("qa-mse", "");
    this.linkStyle("mse-L", "");
  }

  pulse(text) {
    const net = this.el("net");
    if (net) { net.classList.remove("pulse"); void net.offsetWidth; net.classList.add("pulse"); }
    this.scene.linkClass("feedback", "feedback active");
    if (this.scene.has("upd")) this.scene.node("upd", { html: text });
    clearTimeout(this._pt);
    this._pt = setTimeout(() => this.scene.linkClass("feedback", "feedback"), Math.max(400, Clock.dur(1600)));
  }
}
