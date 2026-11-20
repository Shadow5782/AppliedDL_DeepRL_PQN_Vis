// Stage 1: Exploration. Rows = environments, chain s - a - r - s - ... along the timesteps.
import { Scene, busConnector } from "../scene.js";
import { clamp, el, tex } from "../common.js";
import { lab, word, stateTip, greedyTip, randomTip, actionTip, rewardTip, qTip, tableTip, STATE_COLS } from "./tips.js";

/** Geometry shared by the exploration and the lambda-return stage (so the chains look identical). */
export function chainGeometry(cfg, meta, viewW, viewH) {
  const L = cfg.layout;
  const bw = L.box_width, bh = L.box_height, g = L.open_gap, cw = L.choice_width;
  const T = meta.timesteps, E = meta.num_envs;
  const labelW = L.env_label_width;
  const padR = 28;
  const openW = 4 * bw + cw + 4 * g;                    // s | Greedy/Random | a | r | s'
  const coefW = 58, slotW = bw + 14, plusW = 48;
  const bracketW = 12 + coefW + slotW + 18;
  const F = plusW + bracketW + 10 + 40;                 // extra width of the opened lambda box (+ room for the buses)
  const baseX = labelW + 30;
  const avail = viewW - baseX - padR;
  const cands = [(avail - bw) / (3 * T) - bw, (avail - bw - F) / (3 * T) - bw];
  if (T > 1) cands.push((avail - openW) / (3 * (T - 1)) - bw);
  const gap = clamp(Math.floor(Math.min(...cands)), L.min_gap, L.max_gap);
  const u = bw + gap, slot = 3 * u;
  const contentW = Math.max(T * slot + bw, (T - 1) * slot + openW, T * slot + bw + F) + baseX + padR;
  const offX = Math.max(0, (viewW - contentW) / 2);
  const rowH = L.row_height;
  const padTop = clamp((viewH - E * rowH) / 2, 14, 70);
  const x0 = baseX + offX;
  return {
    bw, bh, g, cw, T, E, rowH, labelW, u, slot, openW, F, coefW, slotW, plusW, bracketW, padTop, offX,
    x0, width: Math.max(viewW, contentW), height: Math.max(viewH, padTop * 2 + E * rowH),
    sx: (k) => x0 + k * slot,
    cy: (i) => padTop + i * rowH + rowH / 2,
  };
}

export const imgUrl = (ep, t, env) => `/api/vis/render?ep=${ep}&t=${t}&env=${env}`;

export class ExploreStage {
  constructor(app, column) {
    this.app = app;
    this.col = column;
    this.body = column.querySelector(".stage-body");
    this.body.innerHTML = `<div class="viewport"><div class="canvas"></div></div>
      <div class="footer"><div class="timeline"></div><div class="stage-name center">Exploration</div></div>`;
    this.viewport = this.body.querySelector(".viewport");
    this.canvas = this.body.querySelector(".canvas");
    this.timeline = this.body.querySelector(".timeline");
    this.scene = new Scene(this.canvas);
    this.viewport.addEventListener("scroll", () => {
      this.timeline.style.transform = `translateX(${-this.viewport.scrollLeft}px)`;
    });
  }

  get D() { return this.app.D; }

  layout(width, height) {
    this.body.style.width = `${width}px`;
    const G = chainGeometry(this.app.cfg, this.app.meta, width, height - 100);
    this.G = G;
    this.canvas.style.width = `${G.width}px`;
    this.canvas.style.height = `${G.height}px`;
    this.buildTimeline();
  }

  buildTimeline() {
    const G = this.G;
    this.timeline.innerHTML = "";
    this.timeline.style.width = `${G.width}px`;
    const left = G.sx(0) + G.bw / 2, right = G.sx(G.T) + G.bw / 2;
    this.timeline.append(el("div", { class: "axis", style: { left: `${left - 6}px`, width: `${right - left + 34}px` } }));
    this.ticks = [];
    for (let k = 0; k <= G.T; k++) {
      const t = el("div", { class: "tick", style: { left: `${G.sx(k) + G.bw / 2}px` } }, el("span", { text: String(k + 1) }));
      this.ticks.push(t);
      this.timeline.append(t);
    }
    this.timeline.append(el("div", { class: "steps-label", style: { left: `${right + 18}px` }, text: "Steps" }));
  }

  setTick(k) {
    (this.ticks || []).forEach((t, i) => { t.classList.toggle("on", i === k); t.classList.toggle("past", k !== null && i < k); });
  }

  /** New episode: empty rows with labels. */
  reset() {
    this.scene.clear();
    this.viewport.scrollLeft = 0;
    const G = this.G;
    for (let i = 0; i < G.E; i++) {
      this.scene.node(`lbl${i}`, { x: G.offX + 14, y: G.cy(i) - 13, w: G.labelW, h: 26, cls: "envlabel", html: `Env ${i + 1}`, appear: "rise", delay: i * 40 });
    }
    this.setTick(null);
  }

  // ---------------------------------------------------------------------------------------------- tooltips
  sTip(i, k) {
    return () => {
      const D = this.D; const st = D.states[k] && D.states[k][i];
      if (!st) return null;
      const notes = [];
      if (D.done[k] && D.done[k][i]) notes.push(`<span class="tag warn">episode end</span> Last observation of an episode – the environment resets in the next step.`);
      return stateTip(`State ${tex(`s_{${i + 1},${k + 1}}`)}`, st, imgUrl(D.ep, k, i), notes);
    };
  }

  // ------------------------------------------------------------------------------------------------ helpers
  pos(kind, i, k, open) {
    const G = this.G, cy = G.cy(i), y = cy - G.bh / 2;
    const s = G.sx(k);
    const gx = s + G.bw + G.g, ax = gx + G.cw + G.g, rx = ax + G.bw + G.g, s2 = rx + G.bw + G.g;
    switch (kind) {
      case "s": return { x: s, y, w: G.bw, h: G.bh };
      case "a": return { x: open ? ax : s + G.u, y, w: G.bw, h: G.bh };
      case "r": return { x: open ? rx : s + 2 * G.u, y, w: G.bw, h: G.bh };
      case "s2": return { x: open ? s2 : G.sx(k + 1), y, w: G.bw, h: G.bh };
      case "g": return { x: gx, y: cy - G.bh - 4, w: G.cw, h: G.bh };
      case "rd": return { x: gx, y: cy + 4, w: G.cw, h: G.bh };
      case "box": return { x: s - 11, y: cy - G.bh - 4 - 11, w: G.openW + 22, h: 2 * G.bh + 8 + 22 };
      default: return null;
    }
  }

  stateNode(i, k, o = {}) {
    const D = this.D;
    const ends = D.done[k] && D.done[k][i];
    return this.scene.node(`s${i}_${k}`, {
      ...this.pos("s", i, k), ...o,
      cls: `box k-s${ends ? " ends" : ""}`, html: lab("s", `${i + 1},${k + 1}`), tip: this.sTip(i, k),
    });
  }

  scrollTo(x0, x1) {
    const v = this.viewport;
    if (x1 > v.scrollLeft + v.clientWidth - 30 || x0 < v.scrollLeft + 10) {
      v.scrollTo({ left: Math.max(0, x0 - 120), behavior: this.app.fast ? "auto" : "smooth" });
    }
  }

  // ------------------------------------------------------------------------------------------------- phases
  /** Step 1: the state and the big box show up. */
  open(k) {
    const G = this.G;
    for (let i = 0; i < G.E; i++) {
      this.stateNode(i, k, { appear: "rise", delay: i * 30 });
      const b = this.pos("box", i, k);
      if (this.scene.has(`box${i}`)) this.scene.node(`box${i}`, { ...b });
      else this.scene.node(`box${i}`, { ...b, cls: "bigbox", z: 0, from: { ...b, w: G.bw + 22, opacity: 0 }, delay: 80 });
    }
    this.setTick(k);
    const b0 = this.pos("box", 0, k);
    this.scrollTo(b0.x, b0.x + b0.w);
  }

  /** Step 2: query the network with all states, the greedy actions show up. */
  query(k) {
    const G = this.G, D = this.D, S = this.scene;
    for (let i = 0; i < G.E; i++) {
      S.node(`g${i}`, { ...this.pos("g", i, k), cls: "box k-greedy", html: word("Greedy"), appear: "rise", delay: 260 + i * 30,
        tip: () => greedyTip(`Greedy action of Env ${i + 1}, step ${k + 1}`, D.q[k][i], D.greedy[k][i]) });
      S.link(`o_sg${i}`, `s${i}_${k}`, "r", `g${i}`, "l", { route: "hcurve", delay: 260 });
      S.elOf(`s${i}_${k}`).classList.add("hl");
    }
    const net = this.app.net;
    const sub = `·,${k + 1}`;
    net.set("s", lab("s", sub), () => tableTip(`Batch of states ${tex(`s_{\\cdot,${k + 1}}`)} (all environments)`, D.states[k], [{ h: "Env", f: (r, i) => `Env ${i + 1}` }, ...STATE_COLS]));
    net.set("q", lab("Q", sub), () => tableTip(`Q-values ${tex(`Q(s_{\\cdot,${k + 1}}, \\cdot)`)}`, D.q[k], [
      { h: "Env", f: (r, i) => `Env ${i + 1}` }, { h: "Q(·, a=0)", num: true, f: (r) => r[0].toFixed(4) }, { h: "Q(·, a=1)", num: true, f: (r) => r[1].toFixed(4) },
      { h: "greedy", f: (r, i) => `a = ${D.greedy[k][i]}` }]));
    net.highlight(["s", "q"]);
    const ov = this.app.overlay;
    ov.set("xs", (rel) => {
      const src = rel(net.el("s")); const tgt = [];
      for (let i = 0; i < G.E; i++) { const r = rel(S.elOf(`s${i}_${k}`)); tgt.push([r.x, r.y + r.h / 2]); }
      const busX = tgt[0][0] - 12;
      return busConnector([src.x + src.w / 2, src.b], this.app.laneY(0), busX, tgt, rel(this.viewport));
    });
    ov.set("xq", (rel) => {
      const src = rel(net.el("q")); const tgt = [];
      for (let i = 0; i < G.E; i++) { const r = rel(S.elOf(`g${i}`)); tgt.push([r.r, r.y + r.h / 2]); }
      const busX = tgt[0][0] + 11;
      return busConnector([src.x + src.w / 2, src.b], this.app.laneY(1), busX, tgt, rel(this.viewport));
    }, { delay: 180 });
  }

  clearQuery(k) {
    this.app.overlay.remove("xs"); this.app.overlay.remove("xq");
    this.app.net.highlight([]);
    for (let i = 0; i < this.G.E; i++) { const e = this.scene.elOf(`s${i}_${k}`); if (e) e.classList.remove("hl"); }
  }

  /** Step 3: the random actions show up. */
  random(k) {
    const G = this.G, D = this.D, S = this.scene;
    this.clearQuery(k);
    for (let i = 0; i < G.E; i++) {
      S.node(`rd${i}`, { ...this.pos("rd", i, k), cls: "box k-random", html: word("Random"), appear: "rise", delay: i * 30,
        tip: () => randomTip(`Random action of Env ${i + 1}, step ${k + 1}`, D.random[k][i]) });
      S.link(`o_sr${i}`, `s${i}_${k}`, "r", `rd${i}`, "l", { route: "hcurve" });
    }
  }

  /** Step 4: epsilon-greedy selection, the action shows up connected only to its source. */
  action(k) {
    const G = this.G, D = this.D, S = this.scene;
    for (let i = 0; i < G.E; i++) {
      const src = D.source[k][i] === 1 ? "rd" : "g";
      const other = src === "rd" ? "g" : "rd";
      S.node(`${src}${i}`, { cls: `box ${src === "rd" ? "k-random" : "k-greedy"} chosen` });
      S.node(`${other}${i}`, { cls: `box ${other === "rd" ? "k-random" : "k-greedy"} faded` });
      S.linkClass(`o_s${src === "rd" ? "r" : "g"}${i}`, "chosen");
      S.linkClass(`o_s${other === "rd" ? "r" : "g"}${i}`, "soft");
      const ignored = D.done[k][i] === 1;
      S.node(`a${i}_${k}`, { ...this.pos("a", i, k, true), cls: `box k-a${ignored ? " ignored" : ""}`, html: lab("a", `${i + 1},${k + 1}`), appear: "rise", delay: 120 + i * 30,
        tip: () => actionTip(`Action ${tex(`a_{${i + 1},${k + 1}}`)}`, D.actions[k][i], D.source[k][i], D.eps[k], ignored) });
      S.link(`o_xa${i}`, `${src}${i}`, "r", `a${i}_${k}`, "l", { route: "hcurve", cls: "chosen", delay: 120 });
    }
  }

  /** Step 5: the action is executed, reward and next state show up. */
  result(k) {
    const G = this.G, D = this.D, S = this.scene;
    for (let i = 0; i < G.E; i++) {
      const ignored = D.done[k][i] === 1;
      S.node(`r${i}_${k}`, { ...this.pos("r", i, k, true), cls: `box k-r${ignored ? " ignored" : ""}`, html: lab("r", `${i + 1},${k + 1}`), appear: "rise", delay: i * 30,
        tip: () => rewardTip(`Reward ${tex(`r_{${i + 1},${k + 1}}`)}`, D.rewards[k][i], ignored) });
      S.link(`c_ar${i}_${k}`, `a${i}_${k}`, "r", `r${i}_${k}`, "l", {});
      this.stateNode(i, k + 1, { ...this.pos("s2", i, k, true), appear: "rise", delay: 200 + i * 30 });
      S.link(`c_rs${i}_${k}`, `r${i}_${k}`, "r", `s${i}_${k + 1}`, "l", { delay: 200 });
    }
    this.setTick(k + 1);
  }

  /** Step 6: collapse the opened box into the chain. last = true -> the box disappears. */
  collapse(k, last) {
    const G = this.G, S = this.scene;
    for (let i = 0; i < G.E; i++) {
      S.remove(`g${i}`, { dur: 260 }); S.remove(`rd${i}`, { dur: 260 });
      S.removeLink(`o_sg${i}`); S.removeLink(`o_sr${i}`); S.removeLink(`o_xa${i}`);
      S.node(`a${i}_${k}`, { ...this.pos("a", i, k, false) });
      S.node(`r${i}_${k}`, { ...this.pos("r", i, k, false) });
      S.node(`s${i}_${k + 1}`, { ...this.pos("s2", i, k, false) });
      S.link(`c_sa${i}_${k}`, `s${i}_${k}`, "r", `a${i}_${k}`, "l", { delay: 150 });
      if (last) S.remove(`box${i}`, { dur: 380 });
    }
    if (last) { this.setTick(null); this.viewport.scrollTo({ left: 0, behavior: this.app.fast ? "auto" : "smooth" }); }
  }
}
