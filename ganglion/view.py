"""ganglion view: any rule program (.gn) or system (.gns) as one self-contained, interactive HTML page.

    ganglion view examples/bms/bms.gns --world examples/bms/pack_world.js -o bms.html
    ganglion view examples/thermostat.gn

The page runs the PROVED weights themselves (integer forward pass with BigInt: exact, no floats), and next to
them the rules (a port of the reference interpreter), and shows every tick whether the two agree.

Generated from the declarations alone:
    input  int[lo..hi] / bool / {a, b}   -> slider / toggle (+ one-tick pulse) / buttons
    use + wire                           -> wiring diagram, every module's inputs, states and outputs live
    output, input                        -> time-series lanes
    assert                               -> a lamp per assert, its proof scope, violations counted
    open module                          -> load another weights JSON in the browser (clamped like in C)

An optional world model (--world FILE.js, plain JS defining `const world = {...}`) closes the loop:
    controls: [{id, label, type: "range"|"toggle"|"pulse", min, max, step, value}]
    init() -> w                         the world's own state
    sense(w, c) -> {input: value}       system inputs it provides (the rest stay manual)
    step(w, out, c)                     advance the world one tick, given the system outputs
    panel(w, out, c) -> html            its own picture (optional)
"""
from __future__ import annotations

import json
import os

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Ref, is_div

SAFE = 2 ** 53 - 1


# -- data -----------------------------------------------------------------------------------------------------------

def _type(t) -> dict:
    if isinstance(t, BoolT):
        return {"k": "bool"}
    if isinstance(t, IntT):
        return {"k": "int", "lo": t.lo, "hi": t.hi}
    return {"k": "enum", "values": list(t.values)}


def _int(x):
    x = int(x)
    return x if abs(x) <= SAFE else str(x)  # beyond 2^53: a string, read with BigInt in the page


def _term(key):
    if isinstance(key, str):
        return key
    if is_div(key):
        return {"div": [[[_term(k), int(c)] for k, c in key[1]], int(key[2]), int(key[3])]}
    return {"prod": list(key)}


def _cond(e):
    if e is None:
        return None
    if isinstance(e, Ref):
        return {"t": "ref", "n": e.name}
    if isinstance(e, Cmp):
        return {"t": "cmp", "n": e.name, "op": e.op, "v": e.value}
    if isinstance(e, LinCmp):
        return {"t": "lin", "terms": [[_term(k), int(c)] for k, c in e.terms], "op": e.op, "c": int(e.const)}
    if isinstance(e, Not):
        return {"t": "not", "e": _cond(e.expr)}
    if isinstance(e, (And, Or)):
        return {"t": "and" if isinstance(e, And) else "or", "items": [_cond(x) for x in e.items]}
    raise AssertionError(e)


def _assign(v):
    if isinstance(v, LinExpr):
        return {"lin": [[_term(k), int(c)] for k, c in v.terms], "c": int(v.const)}
    return {"v": v}


def _var(v) -> dict:
    return {"name": v.name, "type": _type(v.type), "default": v.default}


def _net(net) -> dict:
    return {"inputs": net.input_labels, "outputs": net.output_labels,
            "layers": [{"W": [[_int(x) for x in row] for row in L.W.tolist()], "b": [_int(x) for x in L.b.tolist()],
                        "relu": bool(L.relu)} for L in net.layers]}


def _module(name, mod_path, prog, net, raw_net, is_open, proof=None) -> dict:
    with open(mod_path, encoding="utf-8") as f:
        src = f.read()
    return {"name": name, "open": is_open, "file": os.path.basename(mod_path), "source": src,
            "inputs": [_var(v) for v in prog.inputs], "states": [_var(v) for v in prog.states],
            "outputs": [_var(v) for v in prog.outputs],
            "rules": [{"cond": _cond(r.cond), "assigns": {k: _assign(x) for k, x in r.assigns.items()}}
                      for r in prog.rules],
            "net": _net(net), "raw": _net(raw_net) if raw_net is not None else None,
            "neurons": net.neuron_count(), "proof": proof}


def system_data(s, nets, proofs=None, asserts=None) -> dict:
    """Everything the page needs, from a parsed system and its module networks."""
    proofs = proofs or {}
    mods = [_module(m, s.modules[m].path, s.modules[m].prog, nets[m], s.modules[m].raw_net, s.modules[m].open,
                    proofs.get(m)) for m in s.order]
    with open(s.path, encoding="utf-8") as f:
        src = f.read()
    return {"name": s.name, "kind": "system", "file": os.path.basename(s.path), "source": src,
            "inputs": [_var(v) for v in s.inputs],
            "outputs": [{"name": o, "src": list(src_), "type": _type(s.output_type(src_))} for o, src_, _ in s.outputs],
            "wires": [{"src": [w.src[0], w.src[1]], "dst": [w.dst[0], w.dst[1]]} for w in s.wires],
            "modules": mods,
            "asserts": [{"name": a.name, "text": a.text, "cond": _cond(a.cond),
                         **((asserts or {}).get(a.name) or {})} for a in s.asserts]}


def program_data(path, prog, net, proof=None) -> dict:
    """A single .gn as a one-module system: its inputs and outputs are the system's."""
    m = prog.name
    return {"name": prog.name, "kind": "program", "file": os.path.basename(path), "source": "",
            "inputs": [_var(v) for v in prog.inputs],
            "outputs": [{"name": v.name, "src": [m, v.name], "type": _type(v.type)} for v in prog.outputs],
            "wires": [{"src": [None, v.name], "dst": [m, v.name]} for v in prog.inputs],
            "modules": [_module(m, path, prog, net, None, False, proof)], "asserts": []}


# -- engine (pure JS, no DOM: the test runs it in node) ----------------------------------------------------------

ENGINE = r"""
const GN = (() => {
  const big = x => (typeof x === "bigint" ? x : BigInt(x));
  function forward(net, x) {           // exact integer ReLU network
    let h = x.map(big);
    for (const L of net.layers) {
      const W = L._W || (L._W = L.W.map(r => r.map(big)));
      const b = L._b || (L._b = L.b.map(big));
      const y = new Array(b.length);
      for (let i = 0; i < b.length; i++) {
        let acc = b[i];
        const row = W[i];
        for (let j = 0; j < row.length; j++) if (row[j] !== 0n) acc += row[j] * h[j];
        y[i] = L.relu && acc < 0n ? 0n : acc;
      }
      h = y;
    }
    return h;
  }
  function encode(t, v) {
    if (t.k === "bool") return [v ? 1 : 0];
    if (t.k === "int") return [v];
    return t.values.map(x => (x === v ? 1 : 0));
  }
  function width(t) { return t.k === "enum" ? t.values.length : 1; }
  function decode(t, units, name) {   // throws on a vector that is no value (an unproved net can do that)
    if (t.k === "bool") {
      if (units[0] !== 0n && units[0] !== 1n) throw new Error(`${name}: ${units[0]} is not 0/1`);
      return units[0] === 1n;
    }
    if (t.k === "int") {
      if (units[0] < BigInt(t.lo) || units[0] > BigInt(t.hi)) throw new Error(`${name}: ${units[0]} outside ${t.lo}..${t.hi}`);
      return Number(units[0]);
    }
    const ones = units.filter(u => u === 1n).length;
    if (ones !== 1 || units.some(u => u !== 0n && u !== 1n)) throw new Error(`${name}: not one-hot [${units.join(", ")}]`);
    return t.values[units.indexOf(1n)];
  }
  function netStep(m, net, ins, st) {
    const x = [];
    for (const v of m.inputs) x.push(...encode(v.type, ins[v.name]));
    for (const v of m.states) x.push(...encode(v.type, st[v.name]));
    const y = forward(net, x);
    let i = 0;
    const outs = {}, nxt = {};
    for (const [vars, dest] of [[m.outputs, outs], [m.states, nxt]])
      for (const v of vars) { const w = width(v.type); dest[v.name] = decode(v.type, y.slice(i, i + w), v.name); i += w; }
    return [outs, nxt];
  }
  function floorDiv(a, d) { const q = a / d; return (a % d !== 0n && ((a < 0n) !== (d < 0n))) ? q - 1n : q; }
  function term(k, env) {
    if (typeof k === "string") return big(typeof env[k] === "boolean" ? (env[k] ? 1 : 0) : env[k]);
    if (k.div) return floorDiv(lin(k.div[0], k.div[1], env), big(k.div[2]));
    return k.prod.reduce((p, n) => p * big(env[n]), 1n);
  }
  function lin(terms, c, env) { return terms.reduce((s, [k, co]) => s + big(co) * term(k, env), big(c)); }
  const CMP = { "==": (a, b) => a === b, "!=": (a, b) => a !== b, "<": (a, b) => a < b,
                "<=": (a, b) => a <= b, ">": (a, b) => a > b, ">=": (a, b) => a >= b };
  function cond(e, env) {
    switch (e.t) {
      case "ref": return !!env[e.n];
      case "cmp": return CMP[e.op](env[e.n], e.v);
      case "lin": return CMP[e.op](lin(e.terms, 0, env), big(e.c));
      case "not": return !cond(e.e, env);
      case "and": return e.items.every(x => cond(x, env));
      case "or": return e.items.some(x => cond(x, env));
    }
    throw new Error("bad condition " + e.t);
  }
  function rulesStep(m, ins, st) {    // the reference interpreter: first true rule fires
    const env = { ...ins, ...st };
    let as = {};
    for (const r of m.rules) if (r.cond === null || cond(r.cond, env)) { as = r.assigns; break; }
    const val = (v, fb) => {
      const a = as[v.name];
      if (a === undefined) return fb;
      if (a.lin) { const x = Number(lin(a.lin, a.c, env)); return Math.max(v.type.lo, Math.min(v.type.hi, x)); }
      return a.v;
    };
    const outs = {}, nxt = {};
    for (const v of m.outputs) outs[v.name] = val(v, v.default);
    for (const v of m.states) nxt[v.name] = val(v, st[v.name]);
    return [outs, nxt];
  }
  function clampNet(m, raw) {         // an open module's weights + the exact clamp of every output (as in C)
    return { inputs: raw.inputs, outputs: raw.outputs, layers: raw.layers, clamp: m.outputs.map(v =>
      v.type.k === "bool" ? [0n, 1n] : [BigInt(v.type.lo), BigInt(v.type.hi)]) };
  }
  function forwardClamped(net, x) {
    const y = forward(net, x);
    return net.clamp ? y.map((u, i) => (u < net.clamp[i][0] ? net.clamp[i][0] : u > net.clamp[i][1] ? net.clamp[i][1] : u)) : y;
  }
  function moduleStep(m, ins, st, mode) {
    if (mode === "rules" && !m.open) return rulesStep(m, ins, st);
    const net = m._live || m.net;
    if (net.clamp) {   // swapped open-module weights
      const x = [];
      for (const v of m.inputs) x.push(...encode(v.type, ins[v.name]));
      const y = forwardClamped(net, x);
      const outs = {};
      let i = 0;
      for (const v of m.outputs) { outs[v.name] = decode(v.type, y.slice(i, i + 1), v.name); i += 1; }
      return [outs, {}];
    }
    return netStep(m, net, ins, st);
  }
  function initial(D) {
    const st = {};
    for (const m of D.modules) { st[m.name] = {}; for (const v of m.states) st[m.name][v.name] = v.default; }
    return st;
  }
  function tick(D, ext, states, mode) {   // one tick of the system: modules in run order
    const outs = {}, ins = {}, nxt = {};
    const into = {};
    for (const w of D.wires) into[w.dst[0] + "." + w.dst[1]] = w.src;
    for (const m of D.modules) {
      const x = {};
      for (const v of m.inputs) {
        const src = into[m.name + "." + v.name];
        x[v.name] = src[0] === null ? ext[src[1]] : outs[src[0]][src[1]];
      }
      ins[m.name] = x;
      [outs[m.name], nxt[m.name]] = moduleStep(m, x, states[m.name], mode);
    }
    const sys = {};
    for (const o of D.outputs) sys[o.name] = outs[o.src[0]][o.src[1]];
    return { outputs: sys, modIns: ins, modOuts: outs, next: nxt };
  }
  return { forward, tick, initial, cond, clampNet, rulesStep, netStep };
})();
if (typeof module !== "undefined") module.exports = GN;
"""


# -- page ----------------------------------------------------------------------------------------------------------

PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#f6f7f9; --panel:#ffffff; --ink:#1d232b; --muted:#66707c; --line:#d9dee4; --accent:#2a6fdb;
  --good:#1e9e5a; --bad:#d8433a; --warn:#c98a10; --open:#8a4fd6; --chip:#eef1f5; --wire:#9aa6b3; --hot:#ff8a3d; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#12161b; --panel:#1a2027; --ink:#e3e8ee;
  --muted:#93a0ad; --line:#2c3540; --accent:#5b9cff; --good:#3cc47c; --bad:#ff6b5f; --warn:#e6b04a; --open:#b48cff;
  --chip:#232b34; --wire:#5d6a78; --hot:#ff9d5c; } }
:root[data-theme="dark"] { --bg:#12161b; --panel:#1a2027; --ink:#e3e8ee; --muted:#93a0ad; --line:#2c3540;
  --accent:#5b9cff; --good:#3cc47c; --bad:#ff6b5f; --warn:#e6b04a; --open:#b48cff; --chip:#232b34; --wire:#5d6a78; --hot:#ff9d5c; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { padding:14px 16px 6px; display:flex; flex-wrap:wrap; gap:10px 18px; align-items:baseline; }
header h1 { font-size:19px; margin:0; }
.sub { color:var(--muted); font-size:13px; }
main { display:grid; grid-template-columns: minmax(260px, 320px) 1fr; gap:12px; padding:8px 16px 24px; }
@media (max-width: 900px) { main { grid-template-columns: 1fr; } }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; min-width:0; }
.card h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin:0 0 8px; }
.col { display:flex; flex-direction:column; gap:12px; min-width:0; }
.row { display:flex; align-items:center; gap:8px; margin:6px 0; flex-wrap:wrap; }
.row label { min-width:84px; font-weight:600; font-size:13px; }
.row .val { font-variant-numeric: tabular-nums; min-width:44px; text-align:right; }
input[type=range] { flex:1; min-width:100px; accent-color:var(--accent); }
button { background:var(--chip); color:var(--ink); border:1px solid var(--line); border-radius:7px; padding:5px 10px;
  font:inherit; cursor:pointer; }
button:hover { border-color:var(--accent); }
button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
.seg { display:inline-flex; flex-wrap:wrap; gap:4px; }
.from { color:var(--muted); font-size:12px; }
.lamp { display:inline-block; width:10px; height:10px; border-radius:50%; background:var(--good); margin-right:6px; flex:none; }
.lamp.bad { background:var(--bad); box-shadow:0 0 0 3px color-mix(in srgb, var(--bad) 25%, transparent); }
.asrt { display:flex; align-items:flex-start; gap:4px; padding:5px 0; border-bottom:1px solid var(--line); font-size:13px; }
.asrt code { font-size:12px; color:var(--muted); display:block; word-break:break-word; }
.badge { display:inline-block; font-size:11px; padding:1px 6px; border-radius:9px; background:var(--chip); color:var(--muted);
  margin-left:4px; white-space:nowrap; }
.badge.any { color:var(--good); } .badge.this { color:var(--warn); } .badge.no { color:var(--bad); }
.badge.open { color:var(--open); }
#diagram { overflow:auto; max-width:100%; }
#diagram svg { display:block; }
svg text { font: 12px ui-monospace, SFMono-Regular, Consolas, monospace; fill:var(--ink); }
svg .mname { font: 700 13px system-ui, sans-serif; }
svg .muted { fill:var(--muted); }
svg .box { fill:var(--panel); stroke:var(--line); }
svg .box.open { stroke:var(--open); stroke-width:2; }
svg .box.err { stroke:var(--bad); stroke-width:2; }
svg .wire { fill:none; stroke:var(--wire); stroke-width:1.3; }
svg .changed { fill:var(--accent); font-weight:700; }
svg .true { fill:var(--good); } svg .false { fill:var(--muted); }
#lanes { width:100%; display:block; }
.status { display:flex; gap:14px; flex-wrap:wrap; font-size:13px; }
.status b { font-variant-numeric: tabular-nums; }
.agree { color:var(--good); font-weight:700; } .disagree { color:var(--bad); font-weight:700; }
pre.src { max-height:320px; overflow:auto; background:var(--chip); padding:8px; border-radius:8px; font-size:12px; margin:6px 0 0; }
details summary { cursor:pointer; color:var(--muted); font-size:13px; }
#world-panel { overflow-x:auto; }
.err { color:var(--bad); font-size:13px; }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <span class="sub" id="summary"></span>
  <span style="flex:1"></span>
  <button id="theme" title="theme">◐</button>
</header>
<main>
  <div class="col">
    <section class="card">
      <h2>실행</h2>
      <div class="row">
        <button class="primary" id="run">▶ 실행</button>
        <button id="step">한 틱</button>
        <button id="restart">처음부터</button>
      </div>
      <div class="row"><label>속도</label><input type="range" id="speed" min="1" max="60" value="8"><span class="val" id="speedv"></span></div>
      <div class="status"><span>틱 <b id="tick">0</b></span><span id="agree"></span></div>
      <div class="err" id="error"></div>
    </section>
    <section class="card" id="world-card" hidden><h2 id="world-title">세계</h2><div id="world-controls"></div></section>
    <section class="card"><h2>시스템 입력</h2><div id="inputs"></div></section>
    <section class="card" id="assert-card"><h2>증명된 조건 (assert)</h2><div id="asserts"></div></section>
    <section class="card" id="open-card" hidden><h2>열린 모듈: 가중치 바꿔 끼우기</h2><div id="opens"></div></section>
  </div>
  <div class="col">
    <section class="card" id="world-view" hidden><div id="world-panel"></div></section>
    <section class="card"><h2>배선도 <button id="fit" style="float:right">화면에 맞춤</button></h2><div id="diagram"></div></section>
    <section class="card"><h2>시간 그래프</h2><canvas id="lanes"></canvas></section>
    <section class="card"><h2>소스</h2><div id="sources"></div></section>
  </div>
</main>
<script>
const DATA = __DATA__;
__ENGINE__
__WORLD__
__UI__
</script>
</body>
</html>
"""

UI = r"""
(() => {
const D = DATA, $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = v => (v === true ? "true" : v === false ? "false" : String(v));
const HIST = 300;
let states, statesR, tickNo, hist, ctrl = {}, pulses = new Set(), wctrl = {}, wpulses = new Set(), W = null;
let running = false, timer = null, last = null, prevVals = {}, agreeCount = 0, disagreeCount = 0, violations = {};

// ---------- theme
$("theme").onclick = () => {
  const r = document.documentElement, dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const cur = r.dataset.theme || (dark ? "dark" : "light");
  r.dataset.theme = cur === "dark" ? "light" : "dark";
  drawLanes();
};

// ---------- header
$("title").textContent = D.name;
const nOpen = D.modules.filter(m => m.open).length;
const proved = D.modules.filter(m => m.proof && m.proof.ok).length;
$("summary").textContent = `${D.kind === "system" ? "시스템" : "규칙 프로그램"} · 모듈 ${D.modules.length}개` +
  ` (열린 모듈 ${nOpen}) · 뉴런 ${D.modules.reduce((s, m) => s + m.neurons, 0)}개` +
  (D.modules.some(m => m.proof) ? ` · 증명된 모듈 ${proved}/${D.modules.length}` : "") +
  (D.asserts.length ? ` · assert ${D.asserts.length}개` : "");
document.title = D.name;

// ---------- world
const world = typeof WORLD !== "undefined" ? WORLD : null;
const fromWorld = new Set();
if (world) {
  $("world-card").hidden = false;
  $("world-title").textContent = world.title || "세계";
  for (const c of world.controls || []) {
    wctrl[c.id] = c.type === "pulse" ? false : c.value;
    $("world-controls").appendChild(widget(c.label || c.id, c.type === "range" ? { k: "int", lo: c.min, hi: c.max, step: c.step } :
      c.type === "toggle" ? { k: "bool" } : { k: "pulse" }, c.value, v => (wctrl[c.id] = v), () => wpulses.add(c.id), c.unit));
  }
}

// ---------- system input widgets
function widget(name, t, value, set, pulse, unit) {
  const row = document.createElement("div");
  row.className = "row";
  const lab = document.createElement("label");
  lab.textContent = name;
  row.appendChild(lab);
  if (t.k === "int") {
    const r = document.createElement("input");
    r.type = "range"; r.min = t.lo; r.max = t.hi; r.step = t.step || 1; r.value = value;
    const out = document.createElement("span");
    out.className = "val"; out.textContent = value + (unit || "");
    r.oninput = () => { out.textContent = r.value + (unit || ""); set(Number(r.value)); };
    row.append(r, out);
  } else if (t.k === "bool") {
    const b = document.createElement("button");
    const show = v => { b.textContent = v ? "켜짐" : "꺼짐"; b.classList.toggle("on", v); };
    let v = !!value; show(v);
    b.onclick = () => { v = !v; show(v); set(v); };
    row.appendChild(b);
    if (pulse) { const p = document.createElement("button"); p.textContent = "한 틱만"; p.onclick = pulse; row.appendChild(p); }
  } else if (t.k === "pulse") {
    const p = document.createElement("button"); p.textContent = "누르기"; p.onclick = pulse; row.appendChild(p);
  } else {
    const seg = document.createElement("span"); seg.className = "seg";
    const bs = t.values.map(x => { const b = document.createElement("button"); b.textContent = x;
      b.onclick = () => { bs.forEach(y => y.classList.toggle("on", y === b)); set(x); }; return b; });
    bs.forEach(b => b.classList.toggle("on", b.textContent === value)); seg.append(...bs); row.appendChild(seg);
  }
  return row;
}
function defaultOf(t) { return t.k === "bool" ? false : t.k === "int" ? Math.max(t.lo, Math.min(t.hi, 0)) : t.values[0]; }
function buildInputs() {
  $("inputs").innerHTML = "";
  const sensed = world ? world.sense(W, wctrl) : {};
  for (const v of D.inputs) {
    if (v.name in sensed) {
      fromWorld.add(v.name);
      const row = document.createElement("div"); row.className = "row";
      row.innerHTML = `<label>${esc(v.name)}</label><span class="val" id="in-${esc(v.name)}"></span><span class="from">세계 모델에서</span>`;
      $("inputs").appendChild(row);
      continue;
    }
    ctrl[v.name] = defaultOf(v.type);
    $("inputs").appendChild(widget(v.name, v.type, ctrl[v.name], x => (ctrl[v.name] = x), () => pulses.add(v.name)));
  }
}

// ---------- asserts
function scopeBadge(a) {
  if (a.ok === undefined) return `<span class="badge">증명 안 함</span>`;
  if (!a.ok) return `<span class="badge no">증명 안 됨</span>`;
  return a.scope && a.scope.startsWith("for any") ? `<span class="badge any">어떤 가중치에도 증명</span>` :
    a.scope && a.scope.startsWith("for these") ? `<span class="badge this">이 가중치에 대해 증명</span>` : `<span class="badge any">증명</span>`;
}
function buildAsserts() {
  if (!D.asserts.length) { $("assert-card").hidden = true; return; }
  $("asserts").innerHTML = D.asserts.map(a => `<div class="asrt"><span class="lamp" id="lamp-${esc(a.name)}"></span>
    <div><b>${esc(a.name)}</b>${scopeBadge(a)} <span class="badge" id="viol-${esc(a.name)}">위반 0</span><code>${esc(a.text)}</code></div></div>`).join("");
}

// ---------- open modules: swap weights
function buildOpens() {
  const opens = D.modules.filter(m => m.open);
  if (!opens.length) return;
  $("open-card").hidden = false;
  for (const m of opens) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<label>${esc(m.name)}</label><input type="file" accept=".json"><span class="from" id="w-${esc(m.name)}">증명된 원래 가중치</span>`;
    row.querySelector("input").onchange = async e => {
      const f = e.target.files[0]; if (!f) return;
      try {
        const txt = (await f.text()).replace(/(-?\d{16,})/g, '"$1"');   // keep big integers exact
        const raw = JSON.parse(txt);
        const ins = m.raw.inputs, outs = m.raw.outputs;
        if (JSON.stringify(raw.inputs) !== JSON.stringify(ins) || JSON.stringify(raw.outputs) !== JSON.stringify(outs))
          throw new Error(`입출력이 다르다: [${raw.inputs}] -> [${raw.outputs}] (필요: [${ins}] -> [${outs}])`);
        let prev = raw.inputs.length;
        for (const L of raw.layers) { if (L.W.some(r => r.length !== prev) || L.W.length !== L.b.length) throw new Error("층 모양이 맞지 않는다"); prev = L.b.length; }
        if (prev !== outs.length) throw new Error("마지막 층 크기가 출력 수와 다르다");
        m._live = GN.clampNet(m, raw);
        $("w-" + m.name).innerHTML = `<b>${esc(f.name)}</b> (증명 안 된 가중치, 출력은 클램프됨)`;
        for (const a of D.asserts) if (a.scope && a.scope.startsWith("for these")) {
          const el = $("lamp-" + a.name).parentElement.querySelector(".badge");
          el.className = "badge no"; el.textContent = "원래 가중치에 대한 증명 (지금은 아님)";
        }
      } catch (err) { $("w-" + m.name).innerHTML = `<span class="err">${esc(err.message)}</span>`; }
      e.target.value = "";
    };
    $("opens").appendChild(row);
  }
}

// ---------- sources
function buildSources() {
  const parts = [];
  if (D.source) parts.push([D.file, D.source]);
  const seen = new Set();
  for (const m of D.modules) if (!seen.has(m.file)) { seen.add(m.file); parts.push([m.file, m.source]); }
  $("sources").innerHTML = parts.map(([f, s]) => `<details><summary>${esc(f)}</summary><pre class="src">${esc(s)}</pre></details>`).join("");
}

// ---------- diagram layout: columns by depth (system inputs left, outputs right)
const PAD = 14, COLW = 262, LINE = 16, HEAD = 22, GAP = 16;
let layout = null, fit = false;
function buildLayout() {
  const into = {}, depth = {};
  for (const w of D.wires) (into[w.dst[0]] = into[w.dst[0]] || []).push(w.src);
  for (const m of D.modules) depth[m.name] = 1 + Math.max(0, ...(into[m.name] || []).map(s => (s[0] === null ? 0 : depth[s[0]])));
  const maxd = Math.max(1, ...Object.values(depth));
  const cols = Array.from({ length: maxd + 2 }, () => []);
  cols[0].push({ kind: "in" });
  for (const m of D.modules) cols[depth[m.name]].push({ kind: "mod", m });
  cols[maxd + 1].push({ kind: "out" });
  const boxes = {}, port = {};
  let H = 0;
  cols.forEach((col, ci) => {
    let y = PAD;
    for (const it of col) {
      let lines;
      if (it.kind === "in") lines = D.inputs.map(v => ({ side: "out", key: "in." + v.name, label: v.name }));
      else if (it.kind === "out") lines = D.outputs.map(o => ({ side: "in", key: "out." + o.name, label: o.name }));
      else lines = [...it.m.inputs.map(v => ({ side: "in", key: it.m.name + ".i." + v.name, label: v.name })),
                    ...it.m.states.map(v => ({ side: "state", key: it.m.name + ".s." + v.name, label: v.name })),
                    ...it.m.outputs.map(v => ({ side: "out", key: it.m.name + ".o." + v.name, label: v.name }))];
      const h = HEAD + lines.length * LINE + 8, x = PAD + ci * COLW, w = COLW - 40;
      const id = it.kind === "mod" ? it.m.name : it.kind;
      boxes[id] = { x, y, w, h, lines, it };
      lines.forEach((l, k) => { port[l.key] = { x: l.side === "in" ? x : x + w, y: y + HEAD + k * LINE + 11 }; });
      y += h + GAP;
    }
    H = Math.max(H, y);
  });
  layout = { boxes, port, W: PAD * 2 + cols.length * COLW - 40, H };
}
function drawDiagram(t) {
  const { boxes, port, W: Wd, H } = layout;
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${Wd} ${H}" ${fit ? 'width="100%"' : `width="${Wd}" height="${H}"`}>`;
  for (const w of D.wires) {
    const a = port[w.src[0] === null ? "in." + w.src[1] : w.src[0] + ".o." + w.src[1]], b = port[w.dst[0] + ".i." + w.dst[1]];
    if (a && b) { const mx = (a.x + b.x) / 2; s += `<path class="wire" d="M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}"/>`; }
  }
  for (const o of D.outputs) {
    const a = port[o.src[0] + ".o." + o.src[1]], b = port["out." + o.name];
    if (a && b) { const mx = (a.x + b.x) / 2; s += `<path class="wire" d="M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}"/>`; }
  }
  const valOf = l => {
    if (!t) return "";
    const [a, kind, n] = l.key.split(".");
    if (a === "in") return t.ext[kind];
    if (a === "out") return t.outputs[kind];
    if (kind === "i") return t.modIns[a][n];
    if (kind === "s") return t.state[a][n];
    return t.modOuts[a][n];
  };
  for (const [id, b] of Object.entries(boxes)) {
    const m = b.it.kind === "mod" ? b.it.m : null;
    const cls = "box" + (m && m.open ? " open" : "") + (t && t.err && t.err.module === id ? " err" : "");
    s += `<rect class="${cls}" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="8"/>`;
    const title = m ? m.name : b.it.kind === "in" ? "입력" : "출력";
    const tag = m ? (m.open ? "열린 · " : "") + `${m.neurons}뉴런` + (m.proof ? (m.proof.ok ? " ✓" : " ✗") : "") : "";
    s += `<text class="mname" x="${b.x + 8}" y="${b.y + 15}">${esc(title)}</text><text class="muted" x="${b.x + b.w - 8}" y="${b.y + 15}" text-anchor="end">${esc(tag)}</text>`;
    b.lines.forEach((l, k) => {
      const y = b.y + HEAD + k * LINE + 12, v = valOf(l), key = l.key;
      const changed = t && prevVals[key] !== undefined && prevVals[key] !== v;
      const vc = changed ? "changed" : v === true ? "true" : v === false ? "false" : "";
      const pre = l.side === "in" ? "→ " : l.side === "state" ? "◦ " : "";
      s += `<text x="${b.x + 8}" y="${y}"><tspan class="muted">${pre}${esc(l.label)}</tspan></text>` +
           `<text x="${b.x + b.w - 8}" y="${y}" text-anchor="end" class="${vc}">${esc(fmt(v))}</text>`;
      if (t) prevVals[key] = v;
    });
  }
  $("diagram").innerHTML = s + "</svg>";
}
$("fit").onclick = () => { fit = !fit; $("fit").textContent = fit ? "실제 크기" : "화면에 맞춤"; drawDiagram(last); };

// ---------- lanes (time series)
const laneVars = () => [...D.outputs.map(o => ({ name: o.name, type: o.type, get: h => h.outputs[o.name] })),
                        ...D.inputs.map(v => ({ name: v.name, type: v.type, get: h => h.ext[v.name], input: true }))];
function drawLanes() {
  const cv = $("lanes"), vars = laneVars(), LH = 34, W0 = cv.parentElement.clientWidth - 24;
  const dpr = window.devicePixelRatio || 1, H0 = vars.length * LH + 4;
  cv.width = W0 * dpr; cv.height = H0 * dpr; cv.style.height = H0 + "px";
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  const css = getComputedStyle(document.documentElement), c = n => css.getPropertyValue(n).trim();
  g.clearRect(0, 0, W0, H0);
  const L = 110, X = i => L + (W0 - L - 6) * i / (HIST - 1);
  vars.forEach((v, k) => {
    const y0 = k * LH + 4, y1 = y0 + LH - 8;
    g.fillStyle = c("--muted"); g.font = "12px system-ui"; g.fillText((v.input ? "↳ " : "") + v.name, 4, y0 + 16);
    g.strokeStyle = c("--line"); g.beginPath(); g.moveTo(L, y1 + 0.5); g.lineTo(W0 - 6, y1 + 0.5); g.stroke();
    if (!hist.length) return;
    const off = HIST - hist.length;
    const yv = x => {
      if (v.type.k === "bool") return x ? y0 + 4 : y1;
      if (v.type.k === "int") return y1 - (y1 - y0 - 4) * (x - v.type.lo) / Math.max(1, v.type.hi - v.type.lo);
      return y1 - (y1 - y0 - 4) * v.type.values.indexOf(x) / Math.max(1, v.type.values.length - 1);
    };
    g.strokeStyle = v.input ? c("--muted") : c("--accent"); g.lineWidth = 1.6; g.beginPath();
    hist.forEach((h, i) => { const y = yv(v.get(h)); if (i) g.lineTo(X(off + i), y); else g.moveTo(X(off + i), y); });
    g.stroke();
    const cur = v.get(hist[hist.length - 1]);
    g.fillStyle = c("--ink"); g.textAlign = "right"; g.fillText(fmt(cur), L - 6, y0 + 16); g.textAlign = "left";
    hist.forEach((h, i) => { if (h.bad && h.bad.length) { g.fillStyle = c("--bad"); g.fillRect(X(off + i) - 1, y0, 2, LH - 8); } });
  });
}

// ---------- run
function restart() {
  states = GN.initial(D); statesR = GN.initial(D); tickNo = 0; hist = []; prevVals = {};
  agreeCount = disagreeCount = 0; violations = {}; D.asserts.forEach(a => (violations[a.name] = 0));
  W = world ? world.init() : null;
  $("error").textContent = "";
  last = null; drawDiagram(null); drawLanes(); updateStatus();
  D.asserts.forEach(a => { $("lamp-" + a.name).className = "lamp"; $("viol-" + a.name).textContent = "위반 0"; });
  if (world && world.panel) { $("world-view").hidden = false; $("world-panel").innerHTML = world.panel(W, null, wctrl); }
}
function step() {
  const ext = {};
  const sensed = world ? world.sense(W, { ...wctrl, ...Object.fromEntries([...wpulses].map(p => [p, true])) }) : {};
  for (const v of D.inputs) ext[v.name] = v.name in sensed ? sensed[v.name] : pulses.has(v.name) ? true : ctrl[v.name];
  for (const v of D.inputs) if (fromWorld.has(v.name)) $("in-" + v.name).textContent = fmt(ext[v.name]);
  let t, tr;
  try {
    t = GN.tick(D, ext, states, "net");
  } catch (e) { $("error").textContent = "망 출력이 값이 아니다: " + e.message; stop(); return; }
  tr = GN.tick(D, ext, statesR, "rules");
  const same = JSON.stringify([t.modOuts, t.next]) === JSON.stringify([tr.modOuts, tr.next]);
  same ? agreeCount++ : disagreeCount++;
  const env = { ...ext, ...t.outputs }, bad = [];
  for (const a of D.asserts) {
    const ok = GN.cond(a.cond, env);
    if (!ok) { violations[a.name]++; bad.push(a.name); }
    $("lamp-" + a.name).className = "lamp" + (ok ? "" : " bad");
    $("viol-" + a.name).textContent = "위반 " + violations[a.name];
  }
  const rec = { ext, outputs: t.outputs, modIns: t.modIns, modOuts: t.modOuts, state: states, bad };
  hist.push(rec); if (hist.length > HIST) hist.shift();
  last = rec;
  states = t.next; statesR = tr.next; tickNo++;
  const wc = { ...wctrl, ...Object.fromEntries([...wpulses].map(p => [p, true])) };
  if (world) { world.step(W, t.outputs, wc); if (world.panel) $("world-panel").innerHTML = world.panel(W, t.outputs, wc); }
  pulses.clear(); wpulses.clear();
  drawDiagram(rec); drawLanes(); updateStatus();
}
function updateStatus() {
  $("tick").textContent = tickNo;
  const hasRules = D.modules.some(m => !m.open);
  $("agree").innerHTML = !hasRules ? "" : disagreeCount ? `<span class="disagree">규칙 ≠ 망: ${disagreeCount}틱</span>` :
    `<span class="agree">규칙 = 망</span> (${agreeCount}틱 모두)`;
}
function stop() { running = false; clearInterval(timer); $("run").textContent = "▶ 실행"; }
function start() { running = true; $("run").textContent = "❚❚ 멈춤"; timer = setInterval(step, 1000 / Number($("speed").value)); }
$("run").onclick = () => (running ? stop() : start());
$("step").onclick = () => { stop(); step(); };
$("restart").onclick = () => { stop(); restart(); };
$("speed").oninput = () => { $("speedv").textContent = $("speed").value + "/s"; if (running) { stop(); start(); } };
$("speedv").textContent = $("speed").value + "/s";
addEventListener("resize", () => drawLanes());

W = world ? world.init() : null;
buildInputs(); buildAsserts(); buildOpens(); buildSources(); buildLayout(); restart();
const pre = /ticks=(\d+)/.exec(location.hash);   // e.g. page.html#ticks=200: start already that far
if (pre) { const n = Math.min(100000, Number(pre[1])); for (let k = 0; k < n; k++) step(); }
})();
"""


def page(data: dict, world_js: str = None) -> str:
    title = f"{data['name']} 보기"
    world = f"const WORLD = (() => {{\n{world_js}\nreturn world;\n}})();" if world_js else ""
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (PAGE.replace("__TITLE__", title).replace("__DATA__", blob).replace("__ENGINE__", ENGINE)
            .replace("__WORLD__", world).replace("__UI__", UI))


def build_view(path: str, world: str = None, nets: dict = None, prove: bool = True, log=print) -> str:
    """The HTML page for a .gn or .gns file (weights: given/compiled; proofs summarized when prove=True)."""
    from .optimize import compile_best
    from .parser import parse_file
    world_js = None
    if world:
        with open(world, encoding="utf-8") as f:
            world_js = f.read()
    if path.endswith(".gns"):
        from . import system as S
        s = S.parse_system(path, nets=nets or {})
        mod_nets = S.compile_modules(s)
        proofs, asserts = {}, {}
        if prove:
            from .build import _system_proofs
            mods, alist = _system_proofs(s, mod_nets, 1_000_000, 300.0, S.ASSERT_LIMIT, log)
            proofs = mods
            asserts = {a["name"]: {"ok": a["ok"], "scope": a["scope"]} for a in alist}
        data = system_data(s, mod_nets, proofs, asserts)
    else:
        from .network import Network
        prog = parse_file(path)
        net = Network.load(nets["net"]) if nets and nets.get("net") else compile_best(prog)
        proof = None
        if prove:
            from .build import prove_rules
            proof = prove_rules(prog, net, 1_000_000, 300.0)
            log(f"  {proof['method']}: {proof['detail']}")
        data = program_data(path, prog, net, proof)
    return page(data, world_js)
