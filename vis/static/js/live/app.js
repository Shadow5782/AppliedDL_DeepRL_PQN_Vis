// Page "Live Training & Results": hyperparameter sliders, run list, live charts.
import { $, el, api, toast, storage, escapeHtml, sleep } from "../common.js";
import { LineChart, BarChart } from "./charts.js";

const LINE_CHARTS = [
  ["test_mean_episode_length", "Test Mean Episode Length", ""],
  ["test_mean_episode_return", "Test Mean Episode Return", ""],
  ["mean_loss", "Mean Loss", ""],
  ["mean_q_values", "Mean Q Values", ""],
  ["epsilons", "Epsilon", "ε-greedy exploration rate"],
  ["states_per_second", "States per Second", ""],
];
const BAR_CHARTS = [
  ["max_memory_consumption", "Max Memory Consumption", "MB"],
  ["total_runtime", "Total Runtime", "s"],
  ["number_of_updates", "Number of Updates", ""],
];
const SERIES_KEYS = new Set(LINE_CHARTS.map((c) => c[0]));
const PREFS_KEY = "pqnvis.runs";
const CHECK = `<svg viewBox="0 0 16 16"><path d="M3 8.5 L6.5 12 L13 4.5" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

// ============================================================================================ vertical slider
class VSlider {
  constructor(parent, key, spec, onChange) {
    this.spec = spec; this.key = key; this.onChange = onChange;
    this.decimals = (String(spec.step).split(".")[1] || "").length;
    this.value = spec.default;
    this.fill = el("div", { class: "fill" });
    this.bubble = el("span", { class: "bubble" });
    this.thumb = el("div", { class: "thumb", tabindex: 0, role: "slider", "aria-label": spec.label }, this.bubble);
    this.track = el("div", { class: "track" }, this.fill, this.thumb);
    this.root = el("div", { class: "vslider" },
      el("div", { class: "lim", text: this.format(spec.max) }), this.track, el("div", { class: "lim", text: this.format(spec.min) }),
      el("div", { class: "name", text: spec.label }));
    parent.append(this.root);
    const move = (e) => this.fromY(e.clientY);
    this.track.addEventListener("pointerdown", (e) => {
      this.track.setPointerCapture(e.pointerId); this.root.classList.add("drag"); move(e); this.thumb.focus();
      const up = () => { this.root.classList.remove("drag"); this.track.removeEventListener("pointermove", move); this.track.removeEventListener("pointerup", up); };
      this.track.addEventListener("pointermove", move); this.track.addEventListener("pointerup", up);
    });
    this.thumb.addEventListener("keydown", (e) => {
      const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 5, PageDown: -5 }[e.key];
      if (d) { e.preventDefault(); this.set(this.value + d * spec.step); }
      if (e.key === "Home") this.set(spec.min);
      if (e.key === "End") this.set(spec.max);
    });
    new ResizeObserver(() => this.render()).observe(this.track);
    this.render();
  }
  format(v) { return Number(v).toFixed(this.decimals); }
  fromY(y) {
    const r = this.track.getBoundingClientRect();
    const f = 1 - (y - r.top - 13) / Math.max(1, r.height - 26);
    this.set(this.spec.min + f * (this.spec.max - this.spec.min));
  }
  set(v) {
    const s = this.spec;
    v = Math.min(s.max, Math.max(s.min, Math.round((v - s.min) / s.step) * s.step + s.min));
    v = Number(v.toFixed(this.decimals));
    if (v === this.value) return;
    this.value = v; this.render(); this.onChange(this.key, v);
  }
  render() {
    const s = this.spec, h = this.track.clientHeight;
    const f = (this.value - s.min) / (s.max - s.min || 1);
    this.thumb.style.top = `${13 + (1 - f) * (h - 26)}px`;
    this.fill.style.height = `${Math.max(0, f * (h - 26) + 9)}px`;
    this.bubble.textContent = this.format(this.value);
    this.thumb.setAttribute("aria-valuenow", this.value);
  }
}

// ======================================================================================================= app
class LiveApp {
  async init() {
    const conf = await api("/api/config");
    this.cfg = conf.live;
    this.prefs = storage(PREFS_KEY) || {};
    this.runs = new Map();
    this.params = {};
    this.buildSliders();
    this.buildSwitches();
    this.buildCharts();
    $("#btn-run").addEventListener("click", () => this.start());
    document.addEventListener("click", (e) => { if (this.palette && !e.target.closest(".palette, .color-dot")) this.closePalette(); });
    await this.loadRuns();
    $("#veil").classList.add("hidden");
  }

  // ---------------------------------------------------------------------------------------------- sliders
  buildSliders() {
    const host = $("#sliders");
    for (const [key, spec] of Object.entries(this.cfg.sliders)) {
      const saved = (storage("pqnvis.sliders") || {})[key];
      const s = new VSlider(host, key, spec, (k, v) => { this.params[k] = v; storage("pqnvis.sliders", this.params); });
      if (saved !== undefined) s.set(saved);
      this.params[key] = s.value;
    }
  }

  buildSwitches() {
    const host = $("#switches");
    const saved = storage("pqnvis.switches") || {};
    for (const [key, spec] of Object.entries(this.cfg.switches || {})) {
      this.params[key] = saved[key] !== undefined ? !!saved[key] : !!spec.default;
      const sw = el("button", { class: `switch${this.params[key] ? " on" : ""}`, role: "switch", "aria-checked": String(this.params[key]) },
        el("span", { class: "knob" }));
      const state = el("span", { class: "switch-state", text: this.params[key] ? "on" : "off" });
      sw.addEventListener("click", () => {
        this.params[key] = !this.params[key];
        sw.classList.toggle("on", this.params[key]);
        sw.setAttribute("aria-checked", String(this.params[key]));
        state.textContent = this.params[key] ? "on" : "off";
        const all = storage("pqnvis.switches") || {}; all[key] = this.params[key]; storage("pqnvis.switches", all);
      });
      host.append(el("label", { class: "switch-row" }, el("span", { class: "switch-label", text: spec.label }), state, sw));
    }
  }

  buildCharts() {
    const host = $("#charts");
    const stdOpacity = this.cfg.std_opacity ?? 0.2;
    this.lineCharts = LINE_CHARTS.map(([key, title, unit]) => ({ key, chart: new LineChart(host, { title, unit, stdOpacity }) }));
    this.barCharts = BAR_CHARTS.map(([key, title, unit]) => ({ key, chart: new BarChart(host, { title, unit, stdOpacity }) }));
  }

  // ------------------------------------------------------------------------------------------------- runs
  async loadRuns() {
    const data = await api("/api/live/runs");
    for (const r of data.saved) this.addRun({ ...r });
    for (const r of data.live) {
      const run = this.addRun({ id: r.id, name: r.name, kind: "live", status: r.status, params: r.params, series: {}, scalars: {}, cursor: 0, total: r.total_timesteps, error: r.error });
      this.applyEvents(run, r.events);
      run.cursor = r.cursor;
    }
    this.renderRuns();
    this.refreshCharts();
    if (data.active) this.follow(this.runs.get(data.active));
    this.updateRunButton();
  }

  async rescan() {
    const data = await api("/api/live/runs");
    const ids = new Set(data.saved.map((r) => r.id));
    for (const [id, r] of this.runs) if (r.kind === "saved" && !ids.has(id)) this.runs.delete(id);
    for (const r of data.saved) {
      const old = this.runs.get(r.id);
      if (old) {
        Object.assign(old, { series: r.series, scalars: r.scalars, series_std: r.series_std, scalars_std: r.scalars_std, error: r.error, status: r.status });
        for (const [k] of LINE_CHARTS) if (!old.series[k]) old.series[k] = [];
      } else this.addRun({ ...r });
    }
    this.renderRuns(); this.refreshCharts();
    toast(`Found ${data.saved.length} saved run${data.saved.length === 1 ? "" : "s"} in vis_data`, "info", 2500);
  }

  addRun(r) {
    const p = this.prefs[r.name] || {};
    const used = new Set([...this.runs.values()].map((x) => x.color));
    const free = this.cfg.palette.find((c) => !used.has(c)) || this.cfg.palette[this.runs.size % this.cfg.palette.length];
    const run = {
      series: {}, scalars: {}, series_std: {}, scalars_std: {}, cursor: 0, ...r,
      color: p.color || free,
      selected: p.selected !== undefined ? p.selected : true,
    };
    for (const [k] of LINE_CHARTS) if (!run.series[k]) run.series[k] = [];
    this.runs.set(run.id, run);
    this.savePrefs(run);
    return run;
  }

  savePrefs(run) {
    this.prefs[run.name] = { color: run.color, selected: run.selected };
    storage(PREFS_KEY, this.prefs);
  }

  applyEvents(run, events) {
    for (const ev of events) {
      for (const [k, v] of Object.entries(ev.results)) {
        if (SERIES_KEYS.has(k)) run.series[k].push([ev.step, v]);
        else run.scalars[k] = v;
      }
      run.step = ev.step;
    }
  }

  renderRuns() {
    const list = $("#run-list");
    list.innerHTML = "";
    const saved = [...this.runs.values()].filter((r) => r.kind === "saved");
    const live = [...this.runs.values()].filter((r) => r.kind === "live");
    const rescan = el("button", { text: "↻ rescan", title: "Read the vis_data folder again", onclick: () => this.rescan() });
    list.append(el("div", { class: "group-title" }, "Live runs"));
    if (!live.length) list.append(el("div", { class: "empty-runs", text: "Runs started with “Run Training” appear here." }));
    for (const r of live) list.append(this.runItem(r));
    list.append(el("div", { class: "group-title" }, "Saved runs (vis_data)", rescan));
    if (!saved.length) list.append(el("div", { class: "empty-runs", html: "No <code>vis_data/&lt;run_name&gt;/logging.pkl</code> files found." }));
    for (const r of saved) list.append(this.runItem(r));
  }

  runItem(r) {
    const meta = [];
    if (r.kind === "live" && r.params) {
      const ln = r.params.use_layernorm === undefined ? "" : ` · LN ${r.params.use_layernorm ? "on" : "off"}`;
      meta.push(`Steps ${r.params.timesteps} · λ ${r.params.lambda_return} · ${r.params.num_epochs} ep.${ln}`);
    }
    if (r.kind === "saved") meta.push(Object.keys(r.series_std || {}).length || Object.keys(r.scalars_std || {}).length ? "precomputed · mean ± std" : "precomputed");
    const item = el("div", { class: `run${r.selected ? " on" : ""}`, "data-id": r.id },
      el("div", { class: "check", html: CHECK, title: "Show in the charts" }),
      el("div", { class: "run-main" },
        el("div", { class: "run-name", text: r.name, title: r.name }),
        el("div", { class: "run-meta" })),
      el("button", { class: "color-dot", style: { "--c": r.color }, title: "Change color" }));
    const toggle = () => { r.selected = !r.selected; item.classList.toggle("on", r.selected); this.savePrefs(r); this.refreshCharts(); };
    item.querySelector(".check").addEventListener("click", toggle);
    item.querySelector(".run-name").addEventListener("click", toggle);
    item.querySelector(".color-dot").addEventListener("click", (e) => { e.stopPropagation(); this.openPalette(r, e.currentTarget); });
    r.el = item;
    this.updateRunMeta(r, meta.join(""));
    return item;
  }

  updateRunMeta(r, base) {
    if (!r.el) return;
    if (base !== undefined) r.metaBase = base;
    const m = r.el.querySelector(".run-meta");
    let extra = "";
    if (r.status === "running" || r.status === "starting") {
      const pct = r.total ? Math.min(100, (100 * (r.step || 0)) / r.total) : 0;
      extra = `<span class="live"><span class="spin-dot"></span>${r.status === "starting" ? "starting …" : `${pct.toFixed(0)}%`}</span> · `;
      let bar = r.el.querySelector(".progress");
      if (!bar) { bar = el("div", { class: "progress" }, el("div")); r.el.querySelector(".run-main").append(bar); }
      bar.firstChild.style.width = `${pct}%`;
    } else {
      const bar = r.el.querySelector(".progress"); if (bar) bar.remove();
    }
    if (r.status === "error") extra = `<span class="err" title="${escapeHtml(r.error || "")}">error</span> · `;
    m.innerHTML = extra + escapeHtml(r.metaBase || "");
    if (r.status === "error") m.querySelector(".err")._tip = () => `<div class="tt-title">Run failed</div><pre style="max-width:520px;white-space:pre-wrap;font-size:11px;margin:0">${escapeHtml(r.error || "")}</pre>`;
    if (r.status === "error") m.querySelector(".err").setAttribute("data-tip", "");
  }

  openPalette(run, anchor) {
    this.closePalette();
    const pal = el("div", { class: "palette" });
    for (const c of this.cfg.palette) {
      pal.append(el("button", { class: c === run.color ? "cur" : "", style: { "--c": c }, title: c, onclick: () => {
        run.color = c; anchor.style.setProperty("--c", c); this.savePrefs(run); this.refreshCharts(); this.closePalette();
      } }));
    }
    document.body.append(pal);
    const r = anchor.getBoundingClientRect();
    pal.style.left = `${Math.min(window.innerWidth - 200, r.right - 190)}px`;
    pal.style.top = `${r.bottom + 8}px`;
    this.palette = pal;
  }

  closePalette() { if (this.palette) { this.palette.remove(); this.palette = null; } }

  // ----------------------------------------------------------------------------------------------- charts
  refreshCharts() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = null;
      const sel = [...this.runs.values()].filter((r) => r.selected);
      for (const { key, chart } of this.lineCharts) {
        chart.setData(sel.map((r) => ({ id: r.id, name: r.name, color: r.color, points: r.series[key] || [], std: (r.series_std || {})[key] || null })));
      }
      for (const { key, chart } of this.barCharts) {
        chart.setData(sel.map((r) => ({ id: r.id, name: r.name, color: r.color, value: r.scalars ? r.scalars[key] : null, std: (r.scalars_std || {})[key] ?? null })));
      }
    });
  }

  // --------------------------------------------------------------------------------------------- training
  activeRun() { return [...this.runs.values()].find((r) => r.kind === "live" && (r.status === "running" || r.status === "starting")); }

  updateRunButton() {
    const run = this.activeRun();
    $("#btn-run").disabled = !!run;
    const st = $("#train-status");
    if (run) {
      const pct = run.total ? Math.min(100, (100 * (run.step || 0)) / run.total) : 0;
      st.innerHTML = `Training <b>${escapeHtml(run.name)}</b> ${run.status === "starting" ? "– starting process …" : `– step ${(run.step || 0).toLocaleString("en-US")} / ${(run.total || 0).toLocaleString("en-US")}`}<div class="bar"><div style="width:${pct}%"></div></div>`;
    } else {
      st.innerHTML = "Start the training in a separate process.";
    }
  }

  async start() {
    if (this.activeRun()) return;
    $("#btn-run").disabled = true;
    try {
      const r = await api("/api/live/start", this.params);
      const run = this.addRun({ id: r.id, name: r.name, kind: "live", status: r.status, params: r.params, cursor: 0, total: r.total_timesteps });
      run.selected = true; this.savePrefs(run);
      this.renderRuns();
      this.refreshCharts();
      this.follow(run);
    } catch (e) {
      toast(e.message, "error");
    }
    this.updateRunButton();
  }

  async follow(run) {
    if (!run || run.following) return;
    run.following = true;
    this.updateRunButton();
    while (true) {
      try {
        const res = await api(`/api/live/poll?id=${encodeURIComponent(run.id)}&since=${run.cursor}`);
        this.applyEvents(run, res.events);
        run.cursor = res.cursor; run.status = res.status; run.total = res.total_timesteps; run.error = res.error;
        if (res.events.length) this.refreshCharts();
        this.updateRunMeta(run);
        this.updateRunButton();
        if (res.status === "done") { toast(`${run.name} finished`, "ok"); break; }
        if (res.status === "error") { toast(`${run.name} failed – hover “error” in the run list for details`, "error", 7000); console.error(res.error); break; }
      } catch (e) {
        console.warn("poll failed", e);
        await sleep(1500);
      }
      await sleep(this.cfg.poll_interval_ms);
    }
    run.following = false;
    this.refreshCharts();
    this.updateRunMeta(run);
    this.updateRunButton();
  }
}

new LiveApp().init().catch((e) => {
  $("#veil-text").innerHTML = `Could not load the page.<pre>${escapeHtml(e.trace || e.message || String(e))}</pre>`;
});
