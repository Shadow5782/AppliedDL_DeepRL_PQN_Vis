// Stage 3: training on the flattened samples (s, a, R) in shuffled minibatches.
import { el, svg, tex, fmtFixed, Clock } from "../common.js";
import { imgUrl } from "./explore.js";
import { lab, stateTip, returnTip, actionTip, tableTip, STATE_COLS, ACTION_NAMES } from "./tips.js";

const HEAD_H = 33;

export class TrainStage {
  constructor(app, column) {
    this.app = app;
    this.col = column;
    this.body = column.querySelector(".stage-body");
    this.body.innerHTML = `<div class="train-wrap">
        <div class="samples"><div class="col-head">Samples (s, a, R)</div><div class="inner"></div></div>
        <svg class="blue-lines"></svg>
        <div class="batches"><div class="col-head">Minibatches</div><div class="inner"></div></div>
        <div class="details"></div>
      </div>
      <div class="footer"><div class="stage-name leftname"><span class="tname">Training</span><span class="sub"></span></div><div class="formula"></div></div>`;
    this.wrap = this.body.querySelector(".train-wrap");
    this.samplesEl = this.body.querySelector(".samples");
    this.samplesInner = this.samplesEl.querySelector(".inner");
    this.batchesEl = this.body.querySelector(".batches");
    this.batchesInner = this.batchesEl.querySelector(".inner");
    this.lines = this.body.querySelector("svg.blue-lines");
    this.details = this.body.querySelector(".details");
    this.body.querySelector(".formula").innerHTML = tex(app.cfg.training_formula, true);
    this.nameEl = this.body.querySelector(".tname");
    this.subEl = this.body.querySelector(".stage-name .sub");
    this.paths = [];
    this.mbEls = [];
    const redraw = () => this.drawLines();
    this.samplesEl.addEventListener("scroll", redraw);
    this.batchesEl.addEventListener("scroll", redraw);
  }

  get D() { return this.app.D; }
  get L() { return this.app.cfg.layout; }

  layout(width) {
    this.body.style.width = `${width}px`;
    const sw = 292, mw = 220, lanes = 64;
    const mid = Math.max(100, Math.min(250, width - 24 - sw - mw - lanes - 390));
    this.geo = { sl: 20, sw, ml: 20 + sw + mid, mw };
    this.geo.dl = this.geo.ml + mw + lanes;
    Object.assign(this.samplesEl.style, { left: `${this.geo.sl}px`, width: `${sw}px` });
    Object.assign(this.batchesEl.style, { left: `${this.geo.ml}px`, width: `${mw}px` });
    Object.assign(this.details.style, { left: `${this.geo.dl}px`, right: "18px" });
    this.drawLines();
  }

  setTitle() {
    const S = this.app.S, M = this.app.meta;
    this.nameEl.textContent = `Training (Epoch ${S.epoch + 1} of ${M.num_epochs})`;
    this.subEl.textContent = S.mb >= 0 && this.batches ? `minibatch ${S.mb + 1} of ${M.num_minibatches} · b = ${M.minibatch_size}` : `${M.num_minibatches} minibatches of size b = ${M.minibatch_size}`;
  }

  // ---------------------------------------------------------------------------------------------- samples
  /** First visit: flattened list of all samples. */
  init(ep) {
    const D = this.D, E = this.app.meta.num_envs, rh = this.L.sample_row_height;
    this.samplesInner.innerHTML = ""; this.batchesInner.innerHTML = ""; this.lines.innerHTML = "";
    this.paths = []; this.mbEls = []; this.batches = null; this.sampleEls = [];
    this.samplesEl.scrollTop = 0; this.batchesEl.scrollTop = 0;
    const N = ep.observations.length;
    this.samplesInner.style.height = `${N * rh + 12}px`;
    for (let n = 0; n < N; n++) {
      const t = Math.floor(n / E), i = n % E, sub = `${i + 1},${t + 1}`;
      const skipped = ep.dones[n] === 1;
      const sBox = el("div", { class: "box k-s", html: lab("s", sub) });
      const aBox = el("div", { class: "box k-a", html: lab("a", sub) });
      const rBox = el("div", { class: "box k-R", html: lab("R", sub) });
      sBox._tip = () => stateTip(`State ${tex(`s_{${sub}}`)} (sample #${n})`, ep.observations[n], imgUrl(D.ep, t, i));
      aBox._tip = () => actionTip(`Action ${tex(`a_{${sub}}`)}`, ep.actions[n], D.source[t] ? D.source[t][i] : 0, D.eps[t] ?? 0, skipped);
      rBox._tip = () => returnTip(`Return ${tex(`R_{${sub}}`)}`, ep.returns[n], D.rewards[t] ? D.rewards[t][i] : undefined);
      for (const b of [sBox, aBox, rBox]) b.setAttribute("data-tip", "");
      const row = el("div", { class: `sample${skipped ? " skipped" : ""}`, style: { top: `${n * rh}px`, height: `${rh}px`, opacity: 0 } },
        el("span", { class: "idx", text: `#${n}` }), "(", sBox, ",", aBox, ",", rBox, ")");
      this.samplesInner.append(row);
      this.sampleEls.push(row);
      setTimeout(() => { row.style.opacity = ""; }, this.app.fast ? 0 : Math.min(600, 25 * n));
    }
    this.renderDetails(null);
    this.setTitle();
  }

  newEpoch() {
    for (const r of this.sampleEls) r.classList.remove("dim", "unused", "cur");
    this.renderDetails(null);
    this.setTitle();
  }

  // -------------------------------------------------------------------------------------------- minibatches
  /** Step 1: create the minibatches from the shuffled indices and connect the samples. */
  showBatches(ep) {
    const M = this.app.meta.num_minibatches, b = this.app.meta.minibatch_size;
    const L = this.L;
    const idx = ep.batch_indices;
    this.batches = [];
    for (let k = 0; k < M; k++) this.batches.push(idx.slice(k * b, (k + 1) * b));
    const used = new Set(idx.slice(0, M * b));
    this.sampleEls.forEach((r, n) => r.classList.toggle("unused", ep.dones[n] !== 1 && !used.has(n)));
    this.batchesInner.innerHTML = "";
    this.batchesInner.style.height = `${M * (L.minibatch_height + L.minibatch_gap) + 10}px`;
    this.mbEls = this.batches.map((members, k) => {
      const e = el("div", { class: "mb hidden", style: { top: `${10 + k * (L.minibatch_height + L.minibatch_gap)}px`, height: `${L.minibatch_height}px` } },
        `Mini Batch ${k + 1}`, el("small", { text: members.length ? `b = ${members.length} samples` : "empty (skipped)" }));
      e._tip = () => tableTip(`Mini Batch ${k + 1} · ${members.length} samples`, members, [
        { h: "#", f: (n) => `#${n}` },
        { h: "sample", f: (n) => `${tex(`s_{${(n % this.app.meta.num_envs) + 1},${Math.floor(n / this.app.meta.num_envs) + 1}}`)}` },
        ...STATE_COLS.map((c) => ({ ...c, f: (n) => c.f(ep.observations[n]) })),
        { h: "a", num: true, f: (n) => ep.actions[n] }, { h: "R", num: true, f: (n) => fmtFixed(ep.returns[n], 3) },
      ], { note: "Samples drawn from the shuffled list of valid samples" });
      e.setAttribute("data-tip", "");
      if (!members.length) e.style.opacity = 0.45;
      this.batchesInner.append(e);
      setTimeout(() => e.classList.remove("hidden"), this.app.fast ? 0 : 80 + 90 * k);
      return e;
    });
    // Blue connection lines
    this.lines.innerHTML = "";
    this.paths = [];
    let order = 0;
    this.batches.forEach((members, k) => members.forEach((n) => {
      const p = svg("path", { pathLength: "1" }, this.lines);
      p.style.strokeDasharray = "1 1"; p.style.strokeDashoffset = "1";
      p.style.transition = `stroke-dashoffset ${Clock.dur(520)}ms ease ${Clock.dur(Math.min(900, 160 + order * 18))}ms`;
      this.paths.push({ p, n, k });
      order++;
    }));
    this.drawLines();
    requestAnimationFrame(() => requestAnimationFrame(() => {
      for (const { p } of this.paths) p.style.strokeDashoffset = "0";
    }));
    this.setTitle();
  }

  drawLines() {
    if (!this.paths.length) return;
    const rh = this.L.sample_row_height, L = this.L, g = this.geo;
    const sTop = this.samplesEl.scrollTop - this.samplesInner.offsetTop, bTop = this.batchesEl.scrollTop - this.batchesInner.offsetTop;
    let x1 = g.sl + 300;
    const rBox = this.sampleEls[0] && this.sampleEls[0].children[3];
    if (rBox) x1 = rBox.getBoundingClientRect().right - this.wrap.getBoundingClientRect().left + 14;
    const x2 = g.ml;
    for (const { p, n, k } of this.paths) {
      const y1 = n * rh + rh / 2 - sTop;
      const y2 = 10 + k * (L.minibatch_height + L.minibatch_gap) + L.minibatch_height / 2 - bTop;
      const dx = (x2 - x1) * 0.5;
      p.setAttribute("d", `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`);
    }
  }

  /** Step 7: remove all minibatches. */
  clearBatches() {
    this.mbEls.forEach((e, k) => setTimeout(() => e.classList.add("out"), this.app.fast ? 0 : 40 * k));
    for (const { p } of this.paths) { p.style.transition = `opacity ${Clock.dur(300)}ms`; p.style.opacity = "0"; }
    const els = this.mbEls, paths = this.paths;
    setTimeout(() => { els.forEach((e) => e.remove()); paths.forEach(({ p }) => p.remove()); }, Clock.dur(450));
    this.mbEls = []; this.paths = []; this.batches = null;
    for (const r of this.sampleEls) r.classList.remove("dim", "cur", "unused");
    this.renderDetails(null);
  }

  focus(k) {
    this.mbEls.forEach((e, j) => e.classList.toggle("cur", j === k));
    const members = new Set(this.batches[k]);
    for (const { p, k: kk } of this.paths) { p.classList.toggle("cur", kk === k); p.classList.toggle("dim", kk !== k); }
    this.sampleEls.forEach((r, n) => { r.classList.toggle("dim", !members.has(n)); r.classList.toggle("cur", members.has(n)); });
    this.mbEls[k].scrollIntoView({ block: "nearest", behavior: this.app.fast ? "auto" : "smooth" });
    const first = Math.min(...this.batches[k]);
    const rh = this.L.sample_row_height;
    const s = this.samplesEl;
    if (first * rh < s.scrollTop || first * rh > s.scrollTop + s.clientHeight - 2 * rh) s.scrollTo({ top: Math.max(0, first * rh - 40), behavior: this.app.fast ? "auto" : "smooth" });
  }

  // ------------------------------------------------------------------------------------------------ steps
  /** Orange connector from the current minibatch box up to a box of the network diagram. */
  connect(id, target, lane, dy) {
    const app = this.app, k = app.S.mb;
    app.overlay.set(id, (rel) => {
      const mb = this.mbEls[k]; const t = app.net.el(target);
      if (!mb || !t) return null;
      const a = rel(mb), b = rel(t), wrap = rel(this.batchesEl);
      const y = Math.min(Math.max(a.y + a.h / 2 + dy, wrap.y + HEAD_H + 4), wrap.b - 4);
      const lx = a.r + 14 + lane * 15;
      const ly = app.laneY(2 - lane);
      return { paths: [[[a.r, y], [lx, y], [lx, ly], [b.x + b.w / 2, ly], [b.x + b.w / 2, b.b]]], dots: [[a.r, y]] };
    });
  }

  forward(it) {
    const net = this.app.net, k = it.minibatch;
    this.focus(k);
    this.connect("ts", "s", 0, -14);
    net.set("s", lab("s", "B"), () => tableTip(`States of Mini Batch ${k + 1}`, it.states, [{ h: "#", f: (r, j) => `#${it.indices[j]}` }, ...STATE_COLS]));
    net.set("q", lab("Q", "B"), () => tableTip(`Q-values of Mini Batch ${k + 1}`, it.q_values, [
      { h: "#", f: (r, j) => `#${it.indices[j]}` }, { h: "Q(s, a=0)", num: true, f: (r) => r[0].toFixed(4) }, { h: "Q(s, a=1)", num: true, f: (r) => r[1].toFixed(4) }]));
    net.set("qa", null); net.set("L", null);
    net.linkStyle("q-qa", ""); net.linkStyle("qa-mse", ""); net.linkStyle("mse-L", "");
    net.highlight(["s", "q"]);
    this.renderDetails(it, 1);
  }

  select(it) {
    const net = this.app.net, k = it.minibatch;
    this.app.overlay.remove("ts");
    this.connect("tqa", "qa", 1, 0);
    net.set("qa", lab("Q", "a"), () => tableTip(`Selected Q-values ${tex("Q(s, a)")} of Mini Batch ${k + 1}`, it.selected_q_values, [
      { h: "#", f: (r, j) => `#${it.indices[j]}` }, { h: "a", f: (r, j) => `${it.actions[j]} ${ACTION_NAMES[it.actions[j]]}` }, { h: "Q(s, a)", num: true, f: (r) => r.toFixed(4) }]));
    net.linkStyle("q-qa", "orange"); net.linkStyle("qa-mse", "orange");
    net.highlight(["q", "qa"]);
    this.renderDetails(it, 2);
  }

  loss(it) {
    const net = this.app.net, k = it.minibatch;
    this.app.overlay.remove("tqa");
    this.connect("tR", "mse", 2, 14);
    net.set("L", lab("L"), () => tableTip(`MSE loss of Mini Batch ${k + 1}`, [it.loss], [{ h: "L", num: true, f: (r) => r.toFixed(6) }],
      { note: `${tex("\\mathcal{L} = \\frac{1}{b}\\sum (R - Q(s,a))^2")}` }));
    net.linkStyle("q-qa", ""); net.linkStyle("qa-mse", "orange"); net.linkStyle("mse-L", "orange");
    net.highlight(["qa", "mse", "L"]);
    this.renderDetails(it, 3);
  }

  update(it, updates) {
    const net = this.app.net, k = it.minibatch;
    this.app.overlay.remove("tR");
    net.highlight(["L"]);
    net.linkStyle("qa-mse", ""); net.linkStyle("mse-L", "");
    net.pulse(`∇φ update #${updates}`);
    this.mbEls[k].classList.add("done");
    this.renderDetails(it, 4);
  }

  // ---------------------------------------------------------------------------------------------- details
  renderDetails(it, level = 0) {
    const M = this.app.meta;
    if (!it) {
      this.details.innerHTML = `<h3>Minibatch details</h3>
        <div class="meta">Samples: <b>${M.num_envs} envs × ${M.timesteps} steps = ${M.num_envs * M.timesteps}</b><br>
        Minibatches per epoch: <b>${M.num_minibatches}</b> · size <b>b = ${M.minibatch_size}</b><br>
        Optimizer: <b>RAdam</b>, lr <b>${M.learning_rate}</b>, gradient clipping at norm <b>10</b></div>`;
      return;
    }
    const q = (v) => (level >= 1 ? fmtFixed(v, 3) : "·");
    const cls = (l) => (level === l ? "new" : level < l ? "pending" : "");
    const rows = it.indices.map((n, j) => {
      const qa = it.selected_q_values[j], err = (it.returns[j] - qa) ** 2;
      return `<tr><td>#${n}</td><td>${it.actions[j]}</td><td>${fmtFixed(it.returns[j], 3)}</td>
        <td class="${cls(1)}">${q(it.q_values[j][0])}</td><td class="${cls(1)}">${q(it.q_values[j][1])}</td>
        <td class="${cls(2)}">${level >= 2 ? fmtFixed(qa, 3) : "·"}</td><td class="${cls(3)}">${level >= 3 ? fmtFixed(err, 4) : "·"}</td></tr>`;
    }).join("");
    const lossRow = `<tr class="loss-row"><td colspan="6">MSE loss ${tex("\\mathcal{L}")} (mean)</td><td class="${cls(3)}">${level >= 3 ? fmtFixed(it.loss, 4) : "·"}</td></tr>`;
    this.details.innerHTML = `<h3>Mini Batch ${it.minibatch + 1} · details</h3>
      <table><tr><th>#</th><th>a</th><th>R</th><th>Q(s,0)</th><th>Q(s,1)</th><th>Q(s,a)</th><th>(R−Q)²</th></tr>${rows}${lossRow}</table>
      <div class="meta">${level >= 4 ? `<b>Parameters updated</b> (backprop → clip grad-norm 10 → RAdam step).` : "Targets R are constants (no gradient flows into them)."}</div>`;
  }
}
