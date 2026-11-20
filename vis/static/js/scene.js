// Tiny animated scene graph used by the PQN page.
//  - Scene:   absolutely positioned HTML nodes (tweened position / size / opacity) + SVG links between nodes,
//             all in the coordinate system of one container (scrolls with it).
//  - Overlay: connectors between arbitrary DOM elements (e.g. from the Q-network down into a stage), recomputed
//             every frame from the elements' bounding boxes, with draw-in animation and clipping.
import { Clock, Tween, Tip, el, svg, onFrame } from "./common.js";

export function roundPath(pts, r = 8) {
  if (!pts || pts.length < 2) return "";
  let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const [x0, y0] = pts[i - 1]; const [x1, y1] = pts[i]; const [x2, y2] = pts[i + 1];
    const d1 = Math.hypot(x1 - x0, y1 - y0); const d2 = Math.hypot(x2 - x1, y2 - y1);
    const rr = Math.min(r, d1 / 2, d2 / 2);
    if (rr < 0.5) { d += ` L${x1.toFixed(1)},${y1.toFixed(1)}`; continue; }
    const ax = x1 + ((x0 - x1) * rr) / d1; const ay = y1 + ((y0 - y1) * rr) / d1;
    const bx = x1 + ((x2 - x1) * rr) / d2; const by = y1 + ((y2 - y1) * rr) / d2;
    d += ` L${ax.toFixed(1)},${ay.toFixed(1)} Q${x1.toFixed(1)},${y1.toFixed(1)} ${bx.toFixed(1)},${by.toFixed(1)}`;
  }
  const l = pts[pts.length - 1];
  return d + ` L${l[0].toFixed(1)},${l[1].toFixed(1)}`;
}

function anchorOf(c, a) {
  if (typeof a === "function") return a(c);
  if (Array.isArray(a)) return [c.x + c.w * a[0], c.y + c.h * a[1]];
  switch (a) {
    case "l": return [c.x, c.y + c.h / 2];
    case "r": return [c.x + c.w, c.y + c.h / 2];
    case "t": return [c.x + c.w / 2, c.y];
    case "b": return [c.x + c.w / 2, c.y + c.h];
    default: return [c.x + c.w / 2, c.y + c.h / 2];
  }
}

// ======================================================================================================== Scene
export class Scene {
  constructor(root) {
    this.root = root;
    root.classList.add("scene");
    this.svg = svg("svg", { class: "scene-links" });
    root.appendChild(this.svg);
    this.defs = svg("defs", {}, this.svg);
    this.layer = el("div", { class: "scene-nodes" });
    root.appendChild(this.layer);
    this.nodes = new Map();
    this.links = new Map();
    this.dirty = true;
    this.unsub = onFrame((now) => this.tick(now));
  }

  destroy() { this.unsub(); this.root.innerHTML = ""; }

  /** Create or update a node. Options: x, y, w, h, opacity, cls, html, tip, z, dur, delay, appear('fade'|'rise'|'none'), from{} */
  node(id, o = {}) {
    const now = performance.now();
    const dur = Clock.dur(o.dur);
    const delay = (o.delay || 0) * Clock.speed;
    let n = this.nodes.get(id);
    let opacity = o.opacity;
    if (!n) {
      const e = el("div", { class: "snode" });
      this.layer.appendChild(e);
      const f = o.from || {};
      const appear = o.appear || "fade";
      n = {
        id, el: e, html: null, cls: null, removeAt: null, last: {}, cur: { x: 0, y: 0, w: 0, h: 0, o: 0 },
        x: new Tween(f.x ?? o.x ?? 0),
        y: new Tween(f.y ?? (o.y ?? 0) + (appear === "rise" ? 10 : 0)),
        w: new Tween(f.w ?? o.w ?? 0),
        h: new Tween(f.h ?? o.h ?? 0),
        o: new Tween(f.opacity ?? (appear === "none" ? (o.opacity ?? 1) : 0)),
      };
      n.cur = { x: n.x.to, y: n.y.to, w: n.w.to, h: n.h.to, o: n.o.to };
      this.nodes.set(id, n);
      if (opacity === undefined) opacity = 1;
    } else if (n.removeAt !== null) {
      n.removeAt = null;
      if (opacity === undefined) opacity = 1;
    }
    for (const p of ["x", "y", "w", "h"]) if (o[p] !== undefined) n[p].set(o[p], dur, now, delay);
    if (opacity !== undefined) n.o.set(opacity, dur * 0.85, now, delay);
    if (o.cls !== undefined && o.cls !== n.cls) { n.el.className = `snode ${o.cls}`; n.cls = o.cls; }
    if (o.html !== undefined && o.html !== n.html) { n.el.innerHTML = o.html; n.html = o.html; }
    if (o.tip !== undefined) Tip.attach(n.el, o.tip);
    if (o.z !== undefined) n.el.style.zIndex = o.z;
    this.dirty = true;
    return n;
  }

  has(id) { const n = this.nodes.get(id); return !!n && n.removeAt === null; }
  /** Target geometry of a node (where it is going to be). */
  geom(id) { const n = this.nodes.get(id); return n ? { x: n.x.to, y: n.y.to, w: n.w.to, h: n.h.to } : null; }
  elOf(id) { const n = this.nodes.get(id); return n ? n.el : null; }

  flash(id, cls = "flash") {
    const n = this.nodes.get(id);
    if (!n) return;
    n.el.classList.remove(cls);
    void n.el.offsetWidth; // restart the CSS animation
    n.el.classList.add(cls);
    setTimeout(() => n.el.classList.remove(cls), Math.max(200, Clock.dur(900)));
  }

  remove(id, o = {}) {
    const n = this.nodes.get(id);
    if (!n || n.removeAt !== null) return;
    const now = performance.now();
    const dur = Clock.dur(o.dur ?? 300);
    const delay = (o.delay || 0) * Clock.speed;
    n.o.set(0, dur, now, delay);
    if (o.y !== undefined) n.y.set(o.y, dur, now, delay);
    n.removeAt = now + dur + delay;
    for (const [lid, l] of this.links) if (l.a === id || l.b === id) this.removeLink(lid, o);
  }

  removeWhere(pred, o) { for (const id of [...this.nodes.keys()]) if (pred(id)) this.remove(id, o); }

  clear() {
    for (const n of this.nodes.values()) n.el.remove();
    for (const l of this.links.values()) l.path.remove();
    this.nodes.clear(); this.links.clear();
  }

  /** Link between two nodes. Options: route('straight'|'hcurve'|'under'|fn), cls, draw(bool), depth, delay, dur */
  link(id, a, aa, b, ba, o = {}) {
    const now = performance.now();
    let l = this.links.get(id);
    if (l) {
      Object.assign(l, { a, aa, b, ba, route: o.route || l.route, depth: o.depth ?? l.depth, removeAt: null });
      if (o.cls !== undefined) l.path.setAttribute("class", `slink ${o.cls}`);
      l.o.set(1, Clock.dur(250), now);
      this.dirty = true;
      return l;
    }
    const path = svg("path", { class: `slink ${o.cls || ""}`, pathLength: "1" }, this.svg);
    const draw = o.draw !== false;
    l = {
      id, a, aa, b, ba, path, route: o.route || "straight", depth: o.depth ?? 12, removeAt: null,
      t0: now + (o.delay || 0) * Clock.speed, dd: draw ? Clock.dur(o.dur ?? 420) : 0, o: new Tween(1),
    };
    if (draw) { path.style.strokeDasharray = "1 1"; path.style.strokeDashoffset = "1"; }
    this.links.set(id, l);
    this.dirty = true;
    return l;
  }

  hasLink(id) { const l = this.links.get(id); return !!l && l.removeAt === null; }
  linkClass(id, cls) { const l = this.links.get(id); if (l) l.path.setAttribute("class", `slink ${cls}`); }

  removeLink(id, o = {}) {
    const l = this.links.get(id);
    if (!l || l.removeAt !== null) return;
    const now = performance.now(); const dur = Clock.dur(o.dur ?? 250);
    l.o.set(0, dur, now, (o.delay || 0) * Clock.speed);
    l.removeAt = now + dur + (o.delay || 0) * Clock.speed;
  }

  removeLinksWhere(pred, o) { for (const id of [...this.links.keys()]) if (pred(id)) this.removeLink(id, o); }

  _linkPath(l) {
    const na = this.nodes.get(l.a); const nb = this.nodes.get(l.b);
    if (!na || !nb) return null;
    const p = anchorOf(na.cur, l.aa); const q = anchorOf(nb.cur, l.ba);
    if (typeof l.route === "function") return roundPath(l.route(p, q, na.cur, nb.cur), 7);
    if (l.route === "hcurve") {
      const dx = (q[0] - p[0]) * 0.5;
      return `M${p[0]},${p[1]} C${p[0] + dx},${p[1]} ${q[0] - dx},${q[1]} ${q[0]},${q[1]}`;
    }
    if (l.route === "under") {
      const y = Math.max(p[1], q[1]) + l.depth;
      return roundPath([p, [p[0], y], [q[0], y], q], 7);
    }
    return `M${p[0]},${p[1]} L${q[0]},${q[1]}`;
  }

  tick(now) {
    let moving = false;
    for (const n of this.nodes.values()) {
      const c = n.cur;
      c.x = n.x.value(now); c.y = n.y.value(now); c.w = n.w.value(now); c.h = n.h.value(now); c.o = n.o.value(now);
      const L = n.last;
      if (L.x !== c.x || L.y !== c.y) { n.el.style.transform = `translate(${c.x}px, ${c.y}px)`; L.x = c.x; L.y = c.y; moving = true; }
      if (L.w !== c.w) { n.el.style.width = `${c.w}px`; L.w = c.w; moving = true; }
      if (L.h !== c.h) { n.el.style.height = `${c.h}px`; L.h = c.h; moving = true; }
      if (L.o !== c.o) {
        n.el.style.opacity = c.o; L.o = c.o;
        n.el.style.visibility = c.o < 0.01 ? "hidden" : "visible";
      }
      if (n.removeAt !== null && now >= n.removeAt) { n.el.remove(); this.nodes.delete(n.id); this.dirty = true; }
    }
    let animating = false;
    for (const l of this.links.values()) {
      if (l.dd > 0) {
        const p = Math.min(1, Math.max(0, (now - l.t0) / l.dd));
        l.path.style.strokeDashoffset = String(1 - p);
        if (p >= 1) { l.path.style.strokeDasharray = ""; l.path.style.strokeDashoffset = ""; l.dd = 0; }
        animating = true;
      }
      if (l.o.active(now) || l.removeAt !== null) { l.path.style.opacity = l.o.value(now); animating = true; }
      if (l.removeAt !== null && now >= l.removeAt) { l.path.remove(); this.links.delete(l.id); }
    }
    if (moving || animating || this.dirty) {
      for (const l of this.links.values()) {
        const d = this._linkPath(l);
        if (d === null) { l.path.remove(); this.links.delete(l.id); continue; }
        if (d !== l.d) { l.path.setAttribute("d", d); l.d = d; }
      }
      this.dirty = false;
    }
  }
}

// ====================================================================================================== Overlay
export class Overlay {
  constructor(container) {
    this.container = container;
    this.svg = svg("svg", { class: "overlay" });
    container.appendChild(this.svg);
    const defs = svg("defs", {}, this.svg);
    this.clip = svg("clipPath", { id: `ovclip${Math.random().toString(36).slice(2, 7)}` }, defs);
    this.clipRects = [];
    this.root = svg("g", { "clip-path": `url(#${this.clip.id})` }, this.svg);
    this.free = svg("g", {}, this.svg);
    this.items = new Map();
    this.clipFn = null;
    onFrame((now) => this.tick(now));
  }

  rel(elem) {
    const r = elem.getBoundingClientRect(); const c = this._crect;
    return { x: r.left - c.left, y: r.top - c.top, w: r.width, h: r.height, r: r.right - c.left, b: r.bottom - c.top };
  }

  /** compute(rel) -> {paths: [[[x,y],...], ...], dots: [[x,y], ...]} ; opts: cls, clip(bool), dur, delay */
  set(id, compute, o = {}) {
    const now = performance.now();
    let it = this.items.get(id);
    if (!it) {
      const g = svg("g", { class: `conn ${o.cls || ""}` }, o.clip === false ? this.free : this.root);
      it = { id, g, paths: [], dots: [], t0: now + (o.delay || 0) * Clock.speed, dd: Clock.dur(o.dur ?? 520), op: new Tween(1), removeAt: null };
      this.items.set(id, it);
    } else {
      it.removeAt = null; it.op.set(1, Clock.dur(200), now);
      if (o.cls !== undefined) it.g.setAttribute("class", `conn ${o.cls}`);
    }
    it.compute = compute;
    return it;
  }

  has(id) { const it = this.items.get(id); return !!it && it.removeAt === null; }

  remove(id, o = {}) {
    const it = this.items.get(id);
    if (!it || it.removeAt !== null) return;
    const now = performance.now(); const dur = Clock.dur(o.dur ?? 280);
    it.op.set(0, dur, now); it.removeAt = now + dur;
  }

  removeWhere(pred, o) { for (const id of [...this.items.keys()]) if (pred(id)) this.remove(id, o); }
  clear() { for (const id of [...this.items.keys()]) this.remove(id, { dur: 120 }); }

  tick(now) {
    if (!this.items.size) return;
    this._crect = this.container.getBoundingClientRect();
    if (this.clipFn) {
      const rects = this.clipFn((e) => this.rel(e));
      while (this.clipRects.length < rects.length) this.clipRects.push(svg("rect", {}, this.clip));
      this.clipRects.forEach((r, i) => {
        const q = rects[i] || { x: 0, y: 0, w: 0, h: 0 };
        r.setAttribute("x", q.x); r.setAttribute("y", q.y);
        r.setAttribute("width", Math.max(0, q.w)); r.setAttribute("height", Math.max(0, q.h));
      });
    }
    for (const it of this.items.values()) {
      if (it.removeAt !== null && now >= it.removeAt) { it.g.remove(); this.items.delete(it.id); continue; }
      let res;
      try { res = it.compute((e) => this.rel(e)); } catch { res = null; }
      if (!res) { it.g.style.opacity = 0; continue; }
      const prog = it.dd > 0 ? Math.min(1, Math.max(0, (now - it.t0) / it.dd)) : 1;
      const paths = res.paths || []; const dots = res.dots || [];
      while (it.paths.length < paths.length) it.paths.push(svg("path", { pathLength: "1" }, it.g));
      while (it.paths.length > paths.length) it.paths.pop().remove();
      paths.forEach((pts, i) => {
        const p = it.paths[i];
        p.setAttribute("d", roundPath(pts, 9));
        if (prog < 1) { p.style.strokeDasharray = "1 1"; p.style.strokeDashoffset = String(1 - prog); }
        else if (p.style.strokeDasharray) { p.style.strokeDasharray = ""; p.style.strokeDashoffset = ""; }
      });
      while (it.dots.length < dots.length) it.dots.push(svg("circle", { r: 3.2, class: "dot" }, it.g));
      while (it.dots.length > dots.length) it.dots.pop().remove();
      dots.forEach((d, i) => {
        it.dots[i].setAttribute("cx", d[0]); it.dots[i].setAttribute("cy", d[1]);
        it.dots[i].style.opacity = prog > 0.85 ? 1 : 0;
      });
      it.g.style.opacity = it.op.value(now);
    }
  }
}

/**
 * Standard "bus" connector: from a source point go to a horizontal lane, along the lane to busX, then down a
 * vertical bus with short horizontal taps into each target.
 *  src: [x, y]  laneY: y of the horizontal lane  busX: x of the vertical bus  targets: [[x, y], ...] (tap ends)
 */
export function busConnector(src, laneY, busX, targets, bounds = null) {
  if (!targets.length) return null;
  if (bounds) {
    // Only tap into targets that are visible in the (scrolled) viewport
    const vis = targets.filter((t) => t[1] >= bounds.y - 2 && t[1] <= bounds.b + 2);
    if (!vis.length) {
      const below = targets.every((t) => t[1] > bounds.b);
      return { paths: [[src, [src[0], laneY], [busX, laneY], [busX, below ? bounds.b : bounds.y]]], dots: [] };
    }
    targets = vis;
  }
  const maxY = Math.max(...targets.map((t) => t[1]));
  const main = [src, [src[0], laneY], [busX, laneY], [busX, maxY]];
  const paths = [main];
  for (const t of targets) if (Math.abs(t[0] - busX) > 1) paths.push([[busX, t[1]], t]);
  return { paths, dots: targets };
}
