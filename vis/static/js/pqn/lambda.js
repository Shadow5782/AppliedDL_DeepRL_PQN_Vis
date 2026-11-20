// Stage 2: recursive lambda-return calculation, from the last step back to the first one.
import { Scene, busConnector } from "../scene.js";
import { tex } from "../common.js";
import { chainGeometry, imgUrl } from "./explore.js";
import { lab, stateTip, rewardTip, returnTip, valueTip, tableTip, STATE_COLS, actionTip } from "./tips.js";

export class LambdaStage {
  constructor(app, column) {
    this.app = app;
    this.col = column;
    this.body = column.querySelector(".stage-body");
    this.body.innerHTML = `<div class="viewport"><div class="canvas"></div></div>
      <div class="footer"><div class="stage-name leftname">λ-Return<span class="sub">computed backwards in time</span></div><div class="formula"></div></div>`;
    this.viewport = this.body.querySelector(".viewport");
    this.canvas = this.body.querySelector(".canvas");
    this.body.querySelector(".formula").innerHTML = tex(app.cfg.lambda_formula, true);
    this.scene = new Scene(this.canvas);
    this.openK = null;
  }

  get D() { return this.app.D; }

  layout(width, height) {
    this.body.style.width = `${width}px`;
    this.G = chainGeometry(this.app.cfg, this.app.meta, width, height - 100);
    this.canvas.style.width = `${this.G.width}px`;
    this.canvas.style.height = `${this.G.height}px`;
  }

  // ------------------------------------------------------------------------------------------- positions
  sxL(k) { return this.G.sx(k) + (this.openK !== null && k > this.openK ? this.G.F : 0); }

  pos(kind, i, k) {
    const G = this.G, cy = G.cy(i), y = cy - G.bh / 2, s = this.sxL(k);
    const fx = G.sx(k) + 2 * G.u + G.bw + 10;          // start of the formula behind r_k
    const bx = fx + G.plusW;                            // bracket
    const y1 = cy - G.bh - 3, y2 = cy + 3;
    switch (kind) {
      case "s": return { x: s, y, w: G.bw, h: G.bh };
      case "a": return { x: s + G.u, y, w: G.bw, h: G.bh };
      case "r": return { x: s + 2 * G.u, y, w: G.bw, h: G.bh };
      case "plus": return { x: fx, y: cy - 14, w: G.plusW, h: 28 };
      case "br": return { x: bx, y: y1 - 6, w: G.bracketW, h: 2 * G.bh + 18 };
      case "c1": return { x: bx + 8, y: y1, w: G.coefW, h: G.bh };
      case "c2": return { x: bx + 8, y: y2, w: G.coefW, h: G.bh };
      case "qm": return { x: bx + 12 + G.coefW, y: y1, w: G.slotW, h: G.bh };
      case "rn": return { x: bx + 12 + G.coefW, y: y2, w: G.slotW, h: G.bh };
      case "box": {
        const x0 = G.sx(k) - 11;
        return { x: x0, y: y1 - 6 - 11, w: bx + G.bracketW + 11 - x0, h: 2 * G.bh + 18 + 22 };
      }
      case "badge": {
        const b = this.pos("box", i, k);
        return { x: b.x + b.w - 196, y: b.y - 10, w: 184, h: 19 };
      }
      default: return null;
    }
  }

  relayout() {
    const G = this.G, S = this.scene;
    for (let i = 0; i < G.E; i++) {
      for (let k = 0; k <= G.T; k++) {
        S.node(`s${i}_${k}`, this.pos("s", i, k));
        if (k < G.T) { S.node(`a${i}_${k}`, this.pos("a", i, k)); S.node(`r${i}_${k}`, this.pos("r", i, k)); }
      }
    }
  }

  // ------------------------------------------------------------------------------------------------ build
  /** Build the full chain of the exploration (first visit of the stage). */
  init() {
    const G = this.G, D = this.D, S = this.scene;
    S.clear();
    this.openK = null;
    this.viewport.scrollLeft = 0;
    for (let i = 0; i < G.E; i++) {
      S.node(`lbl${i}`, { x: G.offX + 14, y: G.cy(i) - 13, w: G.labelW, h: 26, cls: "envlabel", html: `Env ${i + 1}`, appear: "none" });
      for (let k = 0; k <= G.T; k++) {
        const ends = D.done[k] && D.done[k][i];
        S.node(`s${i}_${k}`, { ...this.pos("s", i, k), cls: `box k-s${ends ? " ends" : ""}`, html: lab("s", `${i + 1},${k + 1}`), appear: "none",
          tip: () => stateTip(`State ${tex(`s_{${i + 1},${k + 1}}`)}`, D.states[k][i], imgUrl(D.ep, k, i),
            ends ? ['<span class="tag warn">episode end</span> Last observation of an episode.'] : []) });
        if (k === G.T) continue;
        const ignored = D.done[k][i] === 1;
        S.node(`a${i}_${k}`, { ...this.pos("a", i, k), cls: `box k-a${ignored ? " ignored" : ""}`, html: lab("a", `${i + 1},${k + 1}`), appear: "none",
          tip: () => actionTip(`Action ${tex(`a_{${i + 1},${k + 1}}`)}`, D.actions[k][i], D.source[k][i], D.eps[k], ignored) });
        S.node(`r${i}_${k}`, { ...this.pos("r", i, k), cls: `box k-r${ignored ? " ignored" : ""}`, html: lab("r", `${i + 1},${k + 1}`), appear: "none",
          tip: () => rewardTip(`Reward ${tex(`r_{${i + 1},${k + 1}}`)}`, D.rewards[k][i], ignored) });
        S.link(`c_sa${i}_${k}`, `s${i}_${k}`, "r", `a${i}_${k}`, "l", { draw: false });
        S.link(`c_ar${i}_${k}`, `a${i}_${k}`, "r", `r${i}_${k}`, "l", { draw: false });
        S.link(`c_rs${i}_${k}`, `r${i}_${k}`, "r", `s${i}_${k + 1}`, "l", { draw: false });
      }
    }
  }

  // ---------------------------------------------------------------------------------------------- phases
  /** Step 1 / 5: open the box on step k (s, a, r, gamma, lambda, 1-lambda visible). */
  open(k) {
    const G = this.G, S = this.scene, D = this.D;
    this.openK = k;
    this.relayout();
    const lam = D.lam[k];
    for (let i = 0; i < G.E; i++) {
      const b = this.pos("box", i, k);
      S.node(`box${i}`, { ...b, cls: "bigbox", z: 0, from: { ...b, w: 3 * G.u + 22, opacity: 0 } });
      S.removeLink(`c_rs${i}_${k}`, { dur: 150 });
      const term = lam.terminated[i] === 1, cont = lam.episode_continues[i] === 1;
      const dimAll = term ? " dim" : "";
      S.node(`plus${i}`, { ...this.pos("plus", i, k), cls: `ftext${dimAll}`, html: `+&thinsp;<i>γ</i>&thinsp;·`, delay: 150 });
      S.node(`br${i}`, { ...this.pos("br", i, k), cls: `bracket${dimAll}`, delay: 180 });
      S.node(`c1${i}`, { ...this.pos("c1", i, k), cls: `ftext small coef${dimAll}`, html: `(1&minus;<i>λ</i>)&thinsp;·`, delay: 220 });
      S.node(`c2${i}`, { ...this.pos("c2", i, k), cls: `ftext small coef${dimAll || (!cont ? " dim" : "")}`, html: `+&ensp;<i>λ</i>&thinsp;·`, delay: 240 });
      S.node(`qm${i}`, { ...this.pos("qm", i, k), cls: `box k-q empty${dimAll}`, html: lab("Q", "max"), delay: 260, tip: () => null });
      const rnLabel = lam.is_last ? lab("Q", "max") : lab("R", `${i + 1},${k + 2}`);
      S.node(`rn${i}`, { ...this.pos("rn", i, k), cls: `box ${lam.is_last ? "k-q" : "k-R"} empty${dimAll || (!cont ? " dim" : "")}`, html: rnLabel, delay: 280, tip: () => null });
      S.link(`f_rp${i}`, `r${i}_${k}`, "r", `plus${i}`, "l", { cls: "soft", delay: 150 });
      S.link(`f_bs${i}`, `br${i}`, "r", `s${i}_${k + 1}`, "l", { cls: "soft", delay: 300 });
      const badge = term ? "terminal → no bootstrap (×0)" : !cont ? "next state ends episode: λ = 0" : null;
      if (badge) S.node(`bd${i}`, { ...this.pos("badge", i, k), cls: `badge${term ? "" : " info"}`, html: badge, delay: 300 });
    }
    const b0 = this.pos("box", 0, k);
    const v = this.viewport;
    if (b0.x < v.scrollLeft + 10 || b0.x + b0.w + G.F > v.scrollLeft + v.clientWidth) {
      v.scrollTo({ left: Math.max(0, b0.x - 140), behavior: this.app.fast ? "auto" : "smooth" });
    }
  }

  /** Step 2: query the network with s_{k+1}, the max Q-values go into the formula. */
  query(k) {
    const G = this.G, S = this.scene, D = this.D, lam = D.lam[k];
    const net = this.app.net;
    const sub = `·,${k + 2}`;
    net.set("s", lab("s", sub), () => tableTip(`Batch of next states ${tex(`s_{\\cdot,${k + 2}}`)}`, D.states[k + 1], [{ h: "Env", f: (r, i) => `Env ${i + 1}` }, ...STATE_COLS]));
    net.set("q", lab("Q", sub), () => tableTip(`Q-values ${tex(`Q(s_{\\cdot,${k + 2}}, \\cdot)`)}`, lam.q_values, [
      { h: "Env", f: (r, i) => `Env ${i + 1}` }, { h: "Q(·, a=0)", num: true, f: (r) => r[0].toFixed(4) },
      { h: "Q(·, a=1)", num: true, f: (r) => r[1].toFixed(4) }, { h: "max", num: true, f: (r, i) => lam.max_q_values[i].toFixed(4) }]));
    net.highlight(["s", "q"]);
    const slots = lam.is_last ? ["qm", "rn"] : ["qm"];
    for (let i = 0; i < G.E; i++) {
      S.elOf(`s${i}_${k + 1}`).classList.add("hl");
      const dim = lam.terminated[i] === 1 ? " dim" : "";
      for (const id of slots) {
        S.node(`${id}${i}`, { cls: `box k-q hl${dim}`, delay: 380,
          tip: () => valueTip(`${tex(`\\max_{a'} Q(s_{${i + 1},${k + 2}}, a')`)}`, "Max Q-value", lam.max_q_values[i],
            lam.terminated[i] === 1 ? "Multiplied by 0: the episode terminated in this step." : null) });
        setTimeout(() => S.flash(`${id}${i}`), this.app.fast ? 0 : 420);
      }
    }
    const ov = this.app.overlay;
    ov.set("xs", (rel) => {
      const src = rel(net.el("s")); const tgt = [];
      for (let i = 0; i < G.E; i++) { const r = rel(S.elOf(`s${i}_${k + 1}`)); tgt.push([r.x, r.y + r.h / 2]); }
      return busConnector([src.x + src.w / 2, src.b], this.app.laneY(0), tgt[0][0] - 12, tgt, rel(this.viewport));
    });
    ov.set("xq", (rel) => {
      const src = rel(net.el("q")); const tgt = [];
      let busX = 0;
      for (let i = 0; i < G.E; i++) {
        for (const id of slots) { const r = rel(S.elOf(`${id}${i}`)); tgt.push([r.r, r.y + r.h / 2]); busX = r.r + 12; }
      }
      return busConnector([src.x + src.w / 2, src.b], this.app.laneY(1), busX, tgt, rel(this.viewport));
    }, { delay: 150 });
  }

  clearQuery(k) {
    this.app.overlay.remove("xs"); this.app.overlay.remove("xq");
    this.app.net.highlight([]);
    for (let i = 0; i < this.G.E; i++) {
      const e = this.scene.elOf(`s${i}_${k + 1}`); if (e) e.classList.remove("hl");
      for (const id of ["qm", "rn"]) { const s = this.scene.elOf(`${id}${i}`); if (s) s.classList.remove("hl"); }
    }
  }

  /** Step 3: R_{t+1} of the next step goes into the lower part of the formula. */
  rnext(k) {
    const G = this.G, S = this.scene, D = this.D, lam = D.lam[k];
    this.clearQuery(k);
    for (let i = 0; i < G.E; i++) {
      if (lam.episode_continues[i] !== 1 || lam.terminated[i] === 1) continue;
      S.link(`f_rl${i}`, `r${i}_${k + 1}`, "b", `rn${i}`, "b", { route: "under", cls: "orange", depth: 9 });
      S.node(`rn${i}`, { cls: "box k-R hl", delay: 300,
        tip: () => returnTip(`${tex(`R_{${i + 1},${k + 2}}`)} (return of the next step)`, D.returns[k + 1][i]) });
      setTimeout(() => S.flash(`rn${i}`), this.app.fast ? 0 : 340);
    }
  }

  /** Step 4: close the box, the computed return R_t replaces the reward r_t. */
  close(k) {
    const G = this.G, S = this.scene, D = this.D;
    this.clearQuery(k);
    for (let i = 0; i < G.E; i++) {
      for (const id of ["plus", "br", "c1", "c2", "qm", "rn", "bd", "box"]) S.remove(`${id}${i}`, { dur: 260 });
      const ignored = D.done[k][i] === 1;
      S.node(`r${i}_${k}`, { cls: `box k-R${ignored ? " ignored" : ""}`, html: lab("R", `${i + 1},${k + 1}`), delay: 120,
        tip: () => returnTip(`Return ${tex(`R_{${i + 1},${k + 1}}`)}`, D.returns[k][i], D.rewards[k][i])
          + (ignored ? `<div class="tt-sub"><span class="tag warn">not trained</span> Reset step, excluded from the minibatches.</div>` : "") });
      setTimeout(() => S.flash(`r${i}_${k}`), this.app.fast ? 0 : 200);
      S.link(`c_rs${i}_${k}`, `r${i}_${k}`, "r", `s${i}_${k + 1}`, "l", { delay: 200 });
    }
    this.openK = null;
    this.relayout();
  }
}
