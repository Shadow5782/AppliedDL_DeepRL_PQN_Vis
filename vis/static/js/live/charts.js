// Small dependency-free SVG charts: line chart (with hover + drag-to-zoom) and vertical bar chart.
import { el, svg, Tween, onFrame, Tip, escapeHtml, fmt } from "../common.js";

const M = { l: 64, r: 22, t: 14, b: 44 };

function niceStep(range, count) {
  if (!(range > 0)) return 1;
  const raw = range / count;
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function ticks(a, b, count) {
  const s = niceStep(b - a, count);
  const out = [];
  for (let v = Math.ceil(a / s - 1e-9) * s; v <= b + s * 1e-9; v += s) out.push(Math.abs(v) < s * 1e-9 ? 0 : v);
  return out;
}
export function compact(v) {
  const a = Math.abs(v);
  if (a >= 1e9) return `${+(v / 1e9).toFixed(2)}G`;
  if (a >= 1e6) return `${+(v / 1e6).toFixed(2)}M`;
  if (a >= 1e4) return `${+(v / 1e3).toFixed(1)}k`;
  if (a >= 100 || a === 0) return `${+v.toFixed(0)}`;
  if (a >= 1) return `${+v.toFixed(2)}`;
  return `${+v.toPrecision(2)}`;
}
function niceDomain(lo, hi) {
  if (lo === hi) { const d = Math.abs(lo) * 0.1 || 1; lo -= d; hi += d; }
  const s = niceStep(hi - lo, 5);
  return [Math.floor(lo / s) * s, Math.ceil(hi / s) * s];
}
function bisect(points, x) {
  let lo = 0, hi = points.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (points[mid][0] < x) lo = mid; else hi = mid; }
  return Math.abs(points[lo][0] - x) <= Math.abs(points[hi][0] - x) ? lo : hi;
}

function card(parent, title, unit) {
  const c = el("div", { class: "chart-card" },
    el("div", { class: "chart-head" }, el("h3", { text: title }), unit ? el("span", { class: "unit", text: unit }) : null),
    el("div", { class: "chart-body" }));
  parent.append(c);
  return c;
}

// =================================================================================================== LineChart
export class LineChart {
  constructor(parent, { title, unit, xLabel = "Global step", stdOpacity = 0.2 }) {
    this.card = card(parent, title, unit);
    this.stdOpacity = stdOpacity;
    this.head = this.card.querySelector(".chart-head");
    this.hint = el("span", { class: "zoom-hint", text: "drag to zoom" });
    this.head.append(this.hint);
    this.body = this.card.querySelector(".chart-body");
    this.svg = svg("svg", {}, this.body);
    const id = `clip${Math.random().toString(36).slice(2, 8)}`;
    this.clipRect = svg("rect", {}, svg("clipPath", { id }, svg("defs", {}, this.svg)));
    this.gGrid = svg("g", { class: "grid" }, this.svg);
    this.gAxes = svg("g", { class: "axis" }, this.svg);
    this.gBands = svg("g", { class: "bands", "clip-path": `url(#${id})` }, this.svg);
    this.gSeries = svg("g", { class: "series", "clip-path": `url(#${id})` }, this.svg);
    this.gHover = svg("g", { "clip-path": `url(#${id})` }, this.svg);
    this.brush = svg("rect", { class: "brush", visibility: "hidden" }, this.svg);
    this.hit = svg("rect", { fill: "transparent", style: "cursor: crosshair" }, this.svg);
    this.empty = el("div", { class: "empty", text: "No data for the selected runs" });
    this.body.append(this.empty);
    this.xLabel = xLabel;
    this.series = [];
    this.paths = new Map();
    this.bands = new Map();
    this.zoom = null;
    this.dom = { x0: new Tween(0), x1: new Tween(1), y0: new Tween(0), y1: new Tween(1) };
    this.dirty = true;
    this.hover = null;
    new ResizeObserver(() => { this.dirty = true; }).observe(this.body);
    onFrame((now) => this.frame(now));
    this.bindMouse();
  }

  setData(series) {
    this.series = series.filter((s) => s.points && s.points.length);
    this.updateDomain();
    this.dirty = true;
  }

  updateDomain(instant = false) {
    const pts = [];
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of this.series) {
      s.points.forEach(([x, y], i) => {
        if (this.zoom && (x < this.zoom[0] || x > this.zoom[1])) return;
        const d = s.std ? s.std[i] || 0 : 0;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y - d < y0) y0 = y - d; if (y + d > y1) y1 = y + d;
        pts.push(1);
      });
    }
    this.empty.style.display = this.series.length ? "none" : "flex";
    if (!pts.length) return;
    if (this.zoom) { x0 = this.zoom[0]; x1 = this.zoom[1]; }
    if (x0 === x1) { x0 -= 1; x1 += 1; }
    [y0, y1] = niceDomain(y0, y1);
    const now = performance.now();
    const first = this.dom.x0.to === 0 && this.dom.x1.to === 1;
    const d = instant || first ? 0 : 420;
    this.dom.x0.set(x0, d, now); this.dom.x1.set(x1, d, now); this.dom.y0.set(y0, d, now); this.dom.y1.set(y1, d, now);
  }

  geom(now) {
    const W = this.body.clientWidth, H = this.body.clientHeight;
    const x0 = this.dom.x0.value(now), x1 = this.dom.x1.value(now), y0 = this.dom.y0.value(now), y1 = this.dom.y1.value(now);
    const pw = W - M.l - M.r, ph = H - M.t - M.b;
    return {
      W, H, pw, ph, x0, x1, y0, y1,
      sx: (x) => M.l + ((x - x0) / (x1 - x0 || 1)) * pw,
      sy: (y) => M.t + ph - ((y - y0) / (y1 - y0 || 1)) * ph,
      ix: (px) => x0 + ((px - M.l) / pw) * (x1 - x0),
    };
  }

  frame(now) {
    const active = Object.values(this.dom).some((t) => t.active(now));
    if (!active && !this.dirty) return;
    this.dirty = false;
    this.render(now);
  }

  render(now = performance.now()) {
    const g = this.geom(now);
    if (g.pw <= 10 || g.ph <= 10) return;
    this.clipRect.setAttribute("x", M.l); this.clipRect.setAttribute("y", M.t - 2);
    this.clipRect.setAttribute("width", g.pw + 1); this.clipRect.setAttribute("height", g.ph + 4);
    this.hit.setAttribute("x", M.l); this.hit.setAttribute("y", M.t); this.hit.setAttribute("width", g.pw); this.hit.setAttribute("height", g.ph);

    // Grid + axes
    const yt = this.series.length ? ticks(g.y0, g.y1, 6) : [];
    const xt = this.series.length ? ticks(g.x0, g.x1, Math.max(3, Math.round(g.pw / 110))) : [];
    this.gGrid.innerHTML = yt.map((v) => `<line x1="${M.l}" x2="${M.l + g.pw}" y1="${g.sy(v)}" y2="${g.sy(v)}"/>`).join("");
    const ax = [];
    ax.push(`<line class="domain" x1="${M.l}" x2="${M.l}" y1="${M.t - 4}" y2="${M.t + g.ph}"/>`);
    ax.push(`<line class="domain" x1="${M.l}" x2="${M.l + g.pw + 6}" y1="${M.t + g.ph}" y2="${M.t + g.ph}"/>`);
    ax.push(`<path class="domain" d="M${M.l + g.pw + 10},${M.t + g.ph} l-7,-4 v8 z" fill="#1c2333"/>`);
    ax.push(`<path class="domain" d="M${M.l},${M.t - 8} l-4,7 h8 z" fill="#1c2333"/>`);
    for (const v of yt) ax.push(`<text x="${M.l - 8}" y="${g.sy(v) + 4}" text-anchor="end">${compact(v)}</text>`);
    for (const v of xt) {
      const x = g.sx(v);
      if (x < M.l - 1 || x > M.l + g.pw + 1) continue;
      ax.push(`<line class="domain" x1="${x}" x2="${x}" y1="${M.t + g.ph}" y2="${M.t + g.ph + 5}"/>`);
      ax.push(`<text x="${x}" y="${M.t + g.ph + 19}" text-anchor="middle">${compact(v)}</text>`);
    }
    if (this.series.length) ax.push(`<text class="axis-title" x="${M.l + g.pw}" y="${M.t + g.ph + 36}" text-anchor="end">${this.xLabel}</text>`);
    this.gAxes.innerHTML = ax.join("");

    // Series
    const seen = new Set();
    for (const s of this.series) {
      seen.add(s.id);
      let p = this.paths.get(s.id);
      if (!p) { p = svg("path", { opacity: 0 }, this.gSeries); this.paths.set(s.id, p); requestAnimationFrame(() => p.setAttribute("opacity", 1)); }
      p.setAttribute("stroke", s.color);
      p.style.opacity = "";
      let d = "";
      const pts = s.points;
      for (let i = 0; i < pts.length; i++) d += `${i ? "L" : "M"}${g.sx(pts[i][0]).toFixed(1)},${g.sy(pts[i][1]).toFixed(1)}`;
      p.setAttribute("d", d);
    }
    for (const [id, p] of this.paths) if (!seen.has(id)) { p.remove(); this.paths.delete(id); }

    // Standard deviation bands (only averaged precomputed runs carry `std`)
    const seenB = new Set();
    for (const s of this.series) {
      if (!s.std || s.std.length !== s.points.length) continue;
      seenB.add(s.id);
      let b = this.bands.get(s.id);
      if (!b) { b = svg("path", {}, this.gBands); this.bands.set(s.id, b); }
      b.setAttribute("fill", s.color);
      b.setAttribute("fill-opacity", this.stdOpacity);
      const pts = s.points;
      let d = "";
      for (let i = 0; i < pts.length; i++) d += `${i ? "L" : "M"}${g.sx(pts[i][0]).toFixed(1)},${g.sy(pts[i][1] + s.std[i]).toFixed(1)}`;
      for (let i = pts.length - 1; i >= 0; i--) d += `L${g.sx(pts[i][0]).toFixed(1)},${g.sy(pts[i][1] - s.std[i]).toFixed(1)}`;
      b.setAttribute("d", `${d}Z`);
    }
    for (const [id, b] of this.bands) if (!seenB.has(id)) { b.remove(); this.bands.delete(id); }
    if (this.hover) this.drawHover(this.hover, g);
  }

  drawHover(h, g) {
    this.gHover.innerHTML = "";
    if (!this.series.length) return;
    const xv = g.ix(h.px);
    const rows = [];
    let snapX = null;
    for (const s of this.series) {
      const i = bisect(s.points, xv);
      const [x, y] = s.points[i];
      if (snapX === null || Math.abs(x - xv) < Math.abs(snapX - xv)) snapX = x;
      rows.push({ s, x, y, sd: s.std ? s.std[i] : null });
      svg("circle", { class: "hover-dot", cx: g.sx(x), cy: g.sy(y), r: 4.5, fill: s.color }, this.gHover);
    }
    const lx = g.sx(snapX);
    const line = svg("line", { class: "hover-line", x1: lx, x2: lx, y1: M.t, y2: M.t + g.ph }, this.gHover);
    this.gHover.insertBefore(line, this.gHover.firstChild);
    rows.sort((a, b) => b.y - a.y);
    const html = `<div class="tt-title">Step ${fmt(snapX)}</div><table>${rows.map((r) => `<tr><td><span class="swatch" style="background:${r.s.color}"></span>${escapeHtml(r.s.name)}</td><td class="num">${fmt(r.y, 5)}${r.sd !== null && r.sd !== undefined ? ` <span style="color:var(--muted)">± ${fmt(r.sd, 3)}</span>` : ""}</td>${r.x !== snapX ? `<td style="color:var(--faint);font-size:11px">@ ${fmt(r.x)}</td>` : ""}</tr>`).join("")}</table>`;
    Tip.showAt(html, h.cx, h.cy);
  }

  bindMouse() {
    let start = null;
    const local = (e) => { const r = this.svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    this.hit.addEventListener("mousemove", (e) => {
      const [px] = local(e);
      this.hover = { px, cx: e.clientX, cy: e.clientY };
      const g = this.geom(performance.now());
      if (start !== null) {
        const a = Math.min(start, px), b = Math.max(start, px);
        Object.entries({ x: a, y: M.t, width: b - a, height: g.ph, visibility: "visible" }).forEach(([k, v]) => this.brush.setAttribute(k, v));
      }
      this.drawHover(this.hover, g);
    });
    this.hit.addEventListener("mouseleave", () => { this.hover = null; this.gHover.innerHTML = ""; Tip.hide(); });
    this.hit.addEventListener("mousedown", (e) => { start = local(e)[0]; e.preventDefault(); });
    window.addEventListener("mouseup", (e) => {
      if (start === null) return;
      const px = local(e)[0];
      const g = this.geom(performance.now());
      this.brush.setAttribute("visibility", "hidden");
      if (Math.abs(px - start) > 8 && this.series.length) {
        const a = g.ix(Math.max(M.l, Math.min(start, px))), b = g.ix(Math.min(M.l + g.pw, Math.max(start, px)));
        if (b > a) this.setZoom([a, b]);
      }
      start = null;
    });
    this.hit.addEventListener("dblclick", () => this.setZoom(null));
  }

  setZoom(z) {
    this.zoom = z;
    const old = this.head.querySelector(".reset-zoom");
    if (old) old.remove();
    this.hint.style.display = z ? "none" : "";
    if (z) this.head.append(el("button", { class: "reset-zoom", text: "reset zoom", onclick: () => this.setZoom(null) }));
    this.updateDomain();
    this.dirty = true;
  }
}

// ==================================================================================================== BarChart
export class BarChart {
  constructor(parent, { title, unit, digits = 4, stdOpacity = 0.2 }) {
    this.card = card(parent, title, unit);
    this.stdOpacity = stdOpacity;
    this.body = this.card.querySelector(".chart-body");
    this.svg = svg("svg", {}, this.body);
    this.gGrid = svg("g", { class: "grid" }, this.svg);
    this.gAxes = svg("g", { class: "axis" }, this.svg);
    this.gBars = svg("g", {}, this.svg);
    this.empty = el("div", { class: "empty", text: "No data for the selected runs" });
    this.body.append(this.empty);
    this.unit = unit; this.digits = digits;
    this.items = [];
    this.bars = new Map();
    this.ymax = new Tween(1);
    this.dirty = true;
    new ResizeObserver(() => { this.dirty = true; }).observe(this.body);
    onFrame((now) => this.frame(now));
  }

  setData(items) {
    this.items = items.filter((it) => it.value !== null && it.value !== undefined && Number.isFinite(it.value));
    this.empty.style.display = this.items.length ? "none" : "flex";
    const max = Math.max(0, ...this.items.map((i) => i.value + (i.std || 0)));
    const [, hi] = niceDomain(0, max || 1);
    const now = performance.now();
    this.ymax.set(hi, this.ymax.to === 1 && !this.bars.size ? 0 : 420, now);
    const ids = new Set(this.items.map((i) => i.id));
    for (const [id, b] of this.bars) if (!ids.has(id)) { b.h.set(0, 300, now); b.removeAt = now + 300; }
    this.items.forEach((it) => {
      let b = this.bars.get(it.id);
      if (!b || b.removeAt) {
        if (b) b.g.remove();
        const g = svg("g", { class: "bar" }, this.gBars);
        const band = svg("rect", { rx: 4 }, g);
        b = { g, band, rect: svg("rect", { rx: 5 }, g), val: svg("text", { class: "val" }, g), name: svg("text", { class: "name" }, g), h: new Tween(0), s: new Tween(0), x: null, removeAt: null };
        Tip.attach(g, () => `<div class="tt-title"><span class="swatch" style="background:${b.item.color}"></span>${escapeHtml(b.item.name)}</div><div class="kv"><span class="k">${escapeHtml(this.card.querySelector("h3").textContent)}</span><span class="v">${fmt(b.item.value, 6)}${this.unit ? ` ${this.unit}` : ""}</span>`
          + (b.item.std !== null && b.item.std !== undefined ? `<span class="k">Standard deviation</span><span class="v">± ${fmt(b.item.std, 4)}${this.unit ? ` ${this.unit}` : ""}</span>` : "") + `</div>`);
        this.bars.set(it.id, b);
      }
      b.item = it;
      b.h.set(it.value, 520, now);
      b.s.set(it.std || 0, 520, now);
    });
    this.dirty = true;
  }

  frame(now) {
    let active = this.ymax.active(now);
    for (const b of this.bars.values()) {
      if (b.h.active(now) || b.s.active(now)) active = true;
      if (b.removeAt && now > b.removeAt) { b.g.remove(); this.bars.delete(b.item.id); }
    }
    if (!active && !this.dirty) return;
    this.dirty = false;
    this.render(now);
  }

  render(now) {
    const W = this.body.clientWidth, H = this.body.clientHeight;
    const pw = W - M.l - M.r, ph = H - M.t - M.b - 10;
    if (pw <= 10 || ph <= 10) return;
    const ymax = this.ymax.value(now) || 1;
    const sy = (v) => M.t + 10 + ph - (v / ymax) * ph;
    const yt = this.items.length ? ticks(0, ymax, 5) : [];
    this.gGrid.innerHTML = yt.map((v) => `<line x1="${M.l}" x2="${M.l + pw}" y1="${sy(v)}" y2="${sy(v)}"/>`).join("");
    const ax = [`<line class="domain" x1="${M.l}" x2="${M.l}" y1="${M.t}" y2="${M.t + 10 + ph}"/>`, `<line class="domain" x1="${M.l}" x2="${M.l + pw}" y1="${M.t + 10 + ph}" y2="${M.t + 10 + ph}"/>`];
    for (const v of yt) ax.push(`<text x="${M.l - 8}" y="${sy(v) + 4}" text-anchor="end">${compact(v)}</text>`);
    this.gAxes.innerHTML = ax.join("");
    const n = this.items.length;
    const slot = pw / Math.max(n, 1);
    const bw = Math.min(90, slot * 0.62);
    const rotate = slot < 92;
    this.items.forEach((it, i) => {
      const b = this.bars.get(it.id);
      if (!b) return;
      const cx = M.l + slot * (i + 0.5);
      b.x = b.x === null ? cx : b.x + (cx - b.x) * 0.25;
      if (Math.abs(b.x - cx) > 0.5) this.dirty = true; else b.x = cx;
      const h = Math.max(0, b.h.value(now));
      const y = sy(h);
      Object.entries({ x: b.x - bw / 2, y, width: bw, height: Math.max(0, M.t + 10 + ph - y), fill: it.color }).forEach(([k, v]) => b.rect.setAttribute(k, v));
      // Standard deviation: translucent, slightly wider bar from mean - std to mean + std behind the bar
      const sd = Math.max(0, b.s.value(now));
      const top = sy(h + sd), bot = Math.min(M.t + 10 + ph, sy(Math.max(0, h - sd)));
      Object.entries({ x: b.x - bw / 2 - 8, y: top, width: bw + 16, height: Math.max(0, sd > 0 ? bot - top : 0), fill: it.color, "fill-opacity": this.stdOpacity })
        .forEach(([k, v]) => b.band.setAttribute(k, v));
      b.val.setAttribute("x", b.x); b.val.setAttribute("y", Math.min(y, top) - 7); b.val.textContent = compact(h);
      b.name.textContent = it.name;
      if (rotate) { b.name.setAttribute("transform", `translate(${b.x},${M.t + ph + 26}) rotate(-18)`); b.name.setAttribute("x", 0); b.name.setAttribute("y", 0); b.name.style.textAnchor = "end"; }
      else { b.name.removeAttribute("transform"); b.name.setAttribute("x", b.x); b.name.setAttribute("y", M.t + ph + 30); b.name.style.textAnchor = "middle"; }
    });
  }
}
