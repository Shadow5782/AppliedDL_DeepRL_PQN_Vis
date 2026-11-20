// Shared helpers of both pages: DOM, API, animation clock, tweens, tooltip, LaTeX rendering, number formatting.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const SVG_NS = "http://www.w3.org/2000/svg";

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else if (k === "text") e.textContent = v;
    else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) {
        if (sk.startsWith("--")) e.style.setProperty(sk, sv); else e.style[sk] = sv;
      }
    }
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) e.append(c);
  return e;
}

export function svg(tag, attrs = {}, parent = null) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

export async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch { /* not json */ }
  if (!res.ok) {
    const err = new Error((data && data.error) || `${res.status} ${res.statusText}`);
    err.status = res.status; err.trace = data && data.trace;
    throw err;
  }
  return data;
}

// ------------------------------------------------------------------------------------------------ animation clock
// One requestAnimationFrame loop drives every animation of the page. `Clock.speed` scales all durations
// (used by the timelapse of the skip buttons).
export const Clock = {
  speed: 1,
  base: 520,
  fns: new Set(),
  dur(ms = this.base) { return ms * this.speed; },
  setSpeed(s) {
    this.speed = s;
    document.documentElement.style.setProperty("--speed", String(s));
  },
};
export function onFrame(fn) { Clock.fns.add(fn); return () => Clock.fns.delete(fn); }
(function loop() {
  const now = performance.now();
  for (const fn of Clock.fns) {
    try { fn(now); } catch (e) { console.error(e); }
  }
  requestAnimationFrame(loop);
})();

export const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export class Tween {
  constructor(v) { this.from = v; this.to = v; this.t0 = 0; this.d = 0; }
  set(v, dur, now = performance.now(), delay = 0) {
    if (v === this.to && !this.active(now)) return;
    this.from = this.value(now); this.to = v; this.t0 = now + delay; this.d = Math.max(0, dur);
  }
  jump(v) { this.from = v; this.to = v; this.d = 0; }
  value(now) {
    if (this.d <= 0 || now >= this.t0 + this.d) return this.to;
    if (now <= this.t0) return this.from;
    return this.from + (this.to - this.from) * ease((now - this.t0) / this.d);
  }
  active(now) { return this.d > 0 && now < this.t0 + this.d; }
}

// ------------------------------------------------------------------------------------------------------- tooltip
// Elements get a function `el._tip` returning HTML; the tooltip follows the mouse.
export const Tip = (() => {
  const box = el("div", { class: "tooltip" });
  document.body.appendChild(box);
  let current = null; let lastX = 0; let lastY = 0;

  function place(x, y) {
    const pad = 16; const r = box.getBoundingClientRect();
    let left = x + pad; let top = y + pad;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - pad;
    if (top + r.height > window.innerHeight - 8) top = Math.max(8, window.innerHeight - r.height - 8);
    if (left < 8) left = 8;
    box.style.transform = `translate(${left}px, ${top}px)`;
  }
  function show(html, x, y) {
    if (box._html !== html) { box.innerHTML = html; box._html = html; }
    box.classList.add("visible");
    place(x, y);
  }
  function hide() { box.classList.remove("visible"); current = null; }

  document.addEventListener("mousemove", (e) => {
    lastX = e.clientX; lastY = e.clientY;
    const target = e.target.closest ? e.target.closest("[data-tip]") : null;
    if (target && typeof target._tip === "function") {
      const html = target._tip();
      if (html) { current = target; show(html, e.clientX, e.clientY); return; }
    }
    if (current) hide();
  });
  document.addEventListener("mouseleave", hide);
  // Images inside the tooltip change its size once loaded
  box.addEventListener("load", () => place(lastX, lastY), true);
  return {
    attach(elem, fn) { elem._tip = fn; elem.setAttribute("data-tip", ""); },
    showAt: show, hide,
    refresh() { if (current && current._tip) show(current._tip(), lastX, lastY); },
  };
})();

// ------------------------------------------------------------------------------------------------------ LaTeX
export function tex(str, display = false) {
  if (!window.katex) return `<code>${escapeHtml(str)}</code>`;
  return window.katex.renderToString(str, { displayMode: display, throwOnError: false, strict: "ignore" });
}

// Text-mode LaTeX: $..$ inline math, \textbf{}, \textit{}, \emph{}, \\{ \\} escapes.
export function texText(str) {
  const parts = str.split(/(\$[^$]*\$)/g);
  return parts.map((p) => {
    if (p.startsWith("$") && p.endsWith("$") && p.length > 1) return tex(p.slice(1, -1));
    let s = escapeHtml(p);
    for (let i = 0; i < 4; i++) {
      s = s.replace(/\\textbf\{([^{}]*)\}/g, "<b>$1</b>")
        .replace(/\\(?:textit|emph)\{([^{}]*)\}/g, "<i>$1</i>");
    }
    return s.replace(/\\([{}%&_#])/g, "$1").replace(/~/g, "&nbsp;");
  }).join("");
}

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ----------------------------------------------------------------------------------------------------- numbers
export function fmt(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v) && Math.abs(v) < 1e7) return v.toLocaleString("en-US");
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toLocaleString("en-US", { maximumFractionDigits: 6 });
}

export function fmtFixed(v, d = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return (v >= 0 ? " " : "") + v.toFixed(d);
}

export function toast(message, kind = "info", ms = 4200) {
  let host = $(".toasts");
  if (!host) { host = el("div", { class: "toasts" }); document.body.appendChild(host); }
  const t = el("div", { class: `toast ${kind}` }, message);
  host.appendChild(t);
  requestAnimationFrame(() => t.classList.add("in"));
  setTimeout(() => { t.classList.remove("in"); setTimeout(() => t.remove(), 400); }, ms);
}

export function storage(key, value) {
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem(key) || "null");
    localStorage.setItem(key, JSON.stringify(value));
  } catch { /* storage unavailable */ }
  return null;
}
