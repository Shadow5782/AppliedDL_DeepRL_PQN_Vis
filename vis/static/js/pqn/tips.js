// Labels of the small blocks and the HTML of their hover windows.
import { fmt, fmtFixed, tex } from "../common.js";

export const STATE_NAMES = ["Cart position", "Cart velocity", "Pole angle", "Pole angular velocity"];
export const ACTION_NAMES = ["← push left", "push right →"];

/** HTML label like  s_{1,2}  (italic variable + upright subscript) */
export const lab = (v, sub = "", sup = "") =>
  `<span class="v">${v}</span>${sup ? `<sup>${sup}</sup>` : ""}${sub !== "" ? `<sub>${sub}</sub>` : ""}`;
export const word = (t) => `<span class="t">${t}</span>`;

const title = (html, extra = "") => `<div class="tt-title">${html}${extra}</div>`;
const n = (v, d = 4) => `<td class="num">${fmtFixed(v, d)}</td>`;

export function stateTip(name, values, imgUrl, notes = []) {
  const rows = values.map((v, i) => `<tr><td>${STATE_NAMES[i] || `dim ${i}`}</td>${n(v, 4)}</tr>`).join("");
  const deg = values.length > 2 ? ` <span style="color:var(--muted)">(${(values[2] * 180 / Math.PI).toFixed(2)}°)</span>` : "";
  return title(name)
    + (imgUrl ? `<img class="tt-img" src="${imgUrl}" alt="rendered state">` : "")
    + `<table><tr><th>Observation</th><th style="text-align:right">value</th></tr>${rows}</table>`
    + (values.length > 2 ? `<div class="tt-sub">Pole angle${deg}</div>` : "")
    + notes.map((x) => `<div class="tt-sub">${x}</div>`).join("");
}

export function qTip(name, q, chosen = null) {
  const rows = q.map((v, a) => `<tr class="${a === chosen ? "hl" : ""}"><td>${tex(`Q(s, a{=}${a})`)}</td><td>${ACTION_NAMES[a] || ""}</td>${n(v, 4)}</tr>`).join("");
  return title(name) + `<table>${rows}</table>`;
}

export function greedyTip(name, q, greedy) {
  return title(name, ` <span class="tag ok">greedy</span>`)
    + `<div class="kv"><span class="k">Greedy action ${tex("\\arg\\max_a Q")}</span><span class="v">${greedy} (${ACTION_NAMES[greedy]})</span>`
    + `<span class="k">Max Q-value ${tex("\\max_a Q")}</span><span class="v">${fmtFixed(Math.max(...q), 4)}</span></div>`
    + `<div class="tt-sub">Q-values: ${q.map((v, a) => `a=${a}: ${fmtFixed(v, 4)}`).join(" · ")}</div>`;
}

export function randomTip(name, a) {
  return title(name, ` <span class="tag info">uniform</span>`)
    + `<div class="kv"><span class="k">Random action</span><span class="v">${a} (${ACTION_NAMES[a]})</span></div>`
    + `<div class="tt-sub">Sampled uniformly from all actions.</div>`;
}

export function actionTip(name, a, source, eps, ignored) {
  const src = source === 1 ? "Random (explore)" : "Greedy (exploit)";
  return title(name)
    + `<div class="kv"><span class="k">Action</span><span class="v">${a} (${ACTION_NAMES[a]})</span>`
    + `<span class="k">Source</span><span class="v">${src}</span>`
    + `<span class="k">${tex("\\epsilon")}</span><span class="v">${fmtFixed(eps, 4)}</span></div>`
    + `<div class="tt-sub">With probability ${tex("\\epsilon")} the random action is taken, otherwise the greedy one.</div>`
    + (ignored ? `<div class="tt-sub"><span class="tag warn">ignored</span> The state ended an episode; the environment auto-resets and ignores this action.</div>` : "");
}

export function rewardTip(name, r, ignored) {
  return title(name) + `<div class="kv"><span class="k">Reward</span><span class="v">${fmt(r)}</span></div>`
    + (ignored ? `<div class="tt-sub"><span class="tag warn">reset step</span> Reward of the automatic environment reset.</div>` : "");
}

export function returnTip(name, R, r) {
  return title(name, ` <span class="tag" style="background:var(--R-bg);color:var(--R)">${tex("\\lambda")}-return</span>`)
    + `<div class="kv"><span class="k">Return ${tex("R^{\\lambda}")}</span><span class="v">${fmtFixed(R, 4)}</span>`
    + (r !== undefined ? `<span class="k">Reward ${tex("r")}</span><span class="v">${fmt(r)}</span>` : "") + `</div>`;
}

export function valueTip(name, label, v, note) {
  return title(name) + `<div class="kv"><span class="k">${label}</span><span class="v">${fmtFixed(v, 4)}</span></div>`
    + (note ? `<div class="tt-sub">${note}</div>` : "");
}

/** Table with one row per element of a batch. cols: [{h, f(row, i) -> html, num}] */
export function tableTip(name, rows, cols, opts = {}) {
  const max = opts.max ?? 48;
  const shown = rows.slice(0, max);
  const head = `<tr>${cols.map((c) => `<th${c.num ? ' style="text-align:right"' : ""}>${c.h}</th>`).join("")}</tr>`;
  const body = shown.map((r, i) => `<tr>${cols.map((c) => (c.num ? `<td class="num">${c.f(r, i)}</td>` : `<td>${c.f(r, i)}</td>`)).join("")}</tr>`).join("");
  const more = rows.length > max ? `<div class="tt-sub">… and ${rows.length - max} more</div>` : "";
  return title(name) + (opts.note ? `<div class="tt-sub" style="margin:0 0 6px">${opts.note}</div>` : "") + `<table>${head}${body}</table>${more}`;
}

export const STATE_COLS = [
  { h: "x", num: true, f: (r) => fmtFixed(r[0], 3) },
  { h: "ẋ", num: true, f: (r) => fmtFixed(r[1], 3) },
  { h: "θ", num: true, f: (r) => fmtFixed(r[2], 3) },
  { h: "θ̇", num: true, f: (r) => fmtFixed(r[3], 3) },
];
